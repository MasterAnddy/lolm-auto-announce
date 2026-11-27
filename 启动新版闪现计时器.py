from __future__ import annotations

import base64
import ctypes
import functools
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from difflib import SequenceMatcher
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image, ImageGrab
from PySide6.QtCore import QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtTextToSpeech import QTextToSpeech
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from app import MainWindow, PADDLE_CLIENT, save_last_roster, spell_event_needs_manual_review
from cooldown_panel import spell_icon_path
from discord_stream import (
    SCREEN_LABELS,
    DiscordChannelProfile,
    DiscordChannelStore,
    DiscordStreamWorker,
    draft_selection_visual_score,
    find_discord_window,
    is_definite_loading_observation,
    is_uncertain_loading_observation,
    list_discord_windows,
    open_discord_channel,
    print_window,
)
from discord_voice import DiscordVoiceBot, DiscordVoiceConfig
from hero_data import champions, hero_by_id, hero_display_name
from hybrid_recognition import automatic_loading_result_is_safe
from match_lifecycle import DraftResetGate, MatchSequenceGate
from stage_classifier import LearnedStageClassifier, StageSampleCollector
from summoner_data import SPELL_DATA


ROOT = Path(__file__).resolve().parent
LOCAL_UI = ROOT / "local_ui"
SINGLE_INSTANCE_NAME = "wild-rift-enemy-skill-monitor-local"
SINGLE_INSTANCE_MUTEX = r"Local\wild-rift-enemy-skill-monitor-local"
SPELL_REVIEW_GRACE_SECONDS = 7.0
SPELL_NOTIFICATION_MERGE_SECONDS = 9.0
RESOLVED_EVENT_MEMORY_SECONDS = 11.0


def automatic_scoreboard_result_is_safe(recognized: int, current_known: int) -> bool:
    """Do not let an incomplete scoreboard downgrade a complete lineup.

    Three reliable rows are still useful when the program joined mid-game with
    no lineup.  Once five heroes are already present, however, a 3/5 or 4/5
    pass must be treated as evidence for a retry rather than a replacement.
    """
    return recognized >= 3 and (current_known < 5 or recognized >= 5)


class LocalStaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path.startswith("/assets/"):
            relative = Path(path.removeprefix("/assets/"))
            root = (ROOT / "assets").resolve()
            target = (root / relative).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                self.send_error(403)
                return
            if not target.is_file():
                self.send_error(404)
                return
            payload = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


class HeadlessRecognitionWindow(MainWindow):
    """复用稳定识别代码，但绝不显示旧主窗口或旧 CD 面板。"""

    spell_event = Signal(object)
    frame_event = Signal(bytes)
    ocr_event = Signal(object)
    monitor_finished_event = Signal()
    monitor_error_event = Signal(str)
    roster_event = Signal(object)
    scoreboard_event = Signal(object)
    recognition_error_event = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.automatic_loading_request = False
        self.forced_stream_loading_request = False
        self.automatic_scoreboard_request = False
        self.automatic_loading_state_provider = None
        self.discord_session_generation = 0
        self._discord_result_workers: set[Any] = set()
        self.cooldown_panel.show_panel = self.cooldown_panel.hide
        self.cooldown_panel.hide()
        super().hide()

    def show(self) -> None:
        super().hide()

    def showNormal(self) -> None:  # noqa: N802
        super().hide()

    def raise_(self) -> None:
        return

    def activateWindow(self) -> None:  # noqa: N802
        return

    def _restore_after_roster_selector(self) -> None:
        super().hide()

    def _restore_cooldown_panel_after_capture(self) -> None:
        self.cooldown_panel.hide()

    def open_cooldown_panel(self) -> None:
        self.cooldown_panel.hide()

    def on_monitor_region_selected(self, box) -> None:
        self.monitor_box = tuple(box)
        x, y, width, height = self.monitor_box
        self.monitor_status.setText(f"监控范围：({x}, {y})  {width}×{height}")
        self.start_monitor_button.setEnabled(True)
        super().hide()

    def on_monitor_region_cancelled(self) -> None:
        super().hide()

    def on_live_spell_event(self, event: dict) -> None:
        if self._discard_stale_discord_result():
            return
        local_event = dict(event)
        evidence_jpeg = local_event.pop("evidence_jpeg", b"")
        bridged_event = dict(local_event)
        if evidence_jpeg:
            bridged_event["evidence_jpeg"] = evidence_jpeg
        bridged_event["timer_started"] = bool(super().on_live_spell_event(local_event))
        self.spell_event.emit(bridged_event)
        self.cooldown_panel.hide()

    def on_live_frame_observed(self, image_data: bytes) -> None:
        if self._discard_stale_discord_result():
            return
        self.frame_event.emit(bytes(image_data))
        super().on_live_frame_observed(image_data)

    def on_live_ocr_observed(self, observation: dict) -> None:
        if self._discard_stale_discord_result():
            return
        self.ocr_event.emit(dict(observation))
        super().on_live_ocr_observed(observation)

    def on_live_monitor_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is not self.live_worker:
            return
        super().on_live_monitor_finished()
        self.monitor_finished_event.emit()

    def on_live_monitor_error(self, message: str) -> None:
        if self._discard_stale_discord_result():
            return
        # The restored local UI reports automatic failures in its status card.
        # Never surface the legacy blocking QMessageBox for Discord monitoring.
        self.monitor_status.setText(f"实时监控暂时中断：{message}")
        self.ocr_output.appendPlainText(f"[监控暂时中断] {message}")
        self.monitor_error_event.emit(str(message))

    def _prepare_recognition_worker(self, worker, kind: str) -> None:
        generation = None
        if (
            (kind == "loading" and self.automatic_loading_request) or
            (kind == "scoreboard" and self.automatic_scoreboard_request) or
            (kind == "live" and callable(self.monitor_capture_provider))
        ):
            generation = self.discord_session_generation
        elif kind == "chat_ai":
            generation = getattr(self.sender(), "_discord_session_generation", None)
        if generation is None:
            return
        worker._discord_session_generation = generation
        # Register before start(), including immediate failures. Qt can deliver
        # queued results with sender() == None after their worker is destroyed.
        # Its queued finished cleanup must be the last strong-reference release.
        self._discord_result_workers.add(worker)
        worker.finished.connect(self._on_discord_result_worker_finished)

    @Slot()
    def _on_discord_result_worker_finished(self) -> None:
        self._discord_result_workers.discard(self.sender())

    def on_chat_ai_fallback_requested(self, request: dict) -> None:
        if self._discard_stale_discord_result() or self.chat_ai_worker is not None:
            return
        # Wait for the previous AI worker's queued finished cleanup, even when
        # isRunning() is already false, before replacing that worker reference.
        super().on_chat_ai_fallback_requested(request)

    def on_chat_ai_candidate(self, payload: dict) -> None:
        if not self._discard_stale_discord_result():
            super().on_chat_ai_candidate(payload)

    def on_chat_ai_unavailable(self, payload: dict) -> None:
        if not self._discard_stale_discord_result():
            super().on_chat_ai_unavailable(payload)

    def _discard_stale_discord_result(self) -> bool:
        # Stamp the actual worker, not shared request flags: a queued result
        # from an older worker can arrive after the next request has started.
        sender = self.sender()
        generation = getattr(sender, "_discord_session_generation", None)
        if generation is None or generation == self.discord_session_generation:
            return False
        if sender is self.worker:
            self.automatic_loading_request = False
            self.forced_stream_loading_request = False
            self.automatic_scoreboard_request = False
        return True

    def on_loading_hybrid_results(self, payload: dict) -> None:
        if self._discard_stale_discord_result():
            return
        forwarded = dict(payload)
        recognized = len({
            result.english for result in payload.get("recognitions", [])
            if getattr(result, "english", "")
        })
        automatic = self.automatic_loading_request
        forced_stream_frame = self.forced_stream_loading_request
        self.automatic_loading_request = False
        self.forced_stream_loading_request = False
        # A card-layout false positive can produce one weak template match.
        # Do not replace the current roster unless an automatic loading frame
        # confirms a useful majority; later attempts can still improve 3/5 or
        # 4/5 to the complete enemy team.
        state_is_current = True
        if automatic and not forced_stream_frame and callable(self.automatic_loading_state_provider):
            state_is_current = bool(self.automatic_loading_state_provider())
        safe_automatic_result = automatic_loading_result_is_safe(payload, recognized)
        # The operator explicitly confirmed both the current frame and the
        # enemy row. Preserve every individually reliable hero from that pass,
        # even when fewer than three were found, then let the restored UI ask
        # for the remaining slots. The three-hero safety threshold still
        # protects fully automatic background recognition.
        applied = (
            not automatic
            or forced_stream_frame
            or (state_is_current and safe_automatic_result)
        )
        if applied:
            super().on_loading_hybrid_results(payload)
        else:
            self.status.setText(
                f"自动加载画面仅确认 {recognized}/5，已保留原阵容并等待下一张清晰画面。"
            )
        forwarded["automatic_applied"] = applied
        forwarded["recognized_count"] = recognized
        forwarded["forced_stream_frame"] = forced_stream_frame
        if automatic and not applied:
            if not state_is_current:
                forwarded["automatic_rejection"] = "screen_changed"
            elif recognized < 3:
                forwarded["automatic_rejection"] = "too_few_heroes"
            else:
                forwarded["automatic_rejection"] = "unsafe_enemy_side"
        self.roster_event.emit(forwarded)

    def on_scoreboard_results(self, payload: dict) -> None:
        if self._discard_stale_discord_result():
            return
        forwarded = dict(payload)
        recognized = len({
            result.english for result in payload.get("results", [])
            if getattr(result, "english", "")
        })
        automatic = self.automatic_scoreboard_request
        self.automatic_scoreboard_request = False
        current_known = len({
            str(hero.get("english") or "")
            for hero in self.cooldown_panel.enemy_roster
            if hero.get("english")
        })
        # A partial scoreboard is useful when joining in the middle of a game,
        # but it must never erase a complete loading-screen/manual lineup.
        applied = not automatic or automatic_scoreboard_result_is_safe(recognized, current_known)
        if applied:
            super().on_scoreboard_results(payload)
        else:
            self.status.setText(
                f"自动计分板识别仅确认 {recognized}/5，已保留原阵容并等待更清晰画面。"
            )
        forwarded["automatic_applied"] = applied
        forwarded["recognized_count"] = recognized
        forwarded["previous_known_count"] = current_known
        if automatic and not applied:
            forwarded["automatic_rejection"] = (
                "incomplete_would_downgrade" if current_known >= 5 and recognized < 5
                else "too_few_heroes"
            )
        self.scoreboard_event.emit(forwarded)

    def on_error(self, message: str) -> None:
        if self._discard_stale_discord_result():
            return
        if self.forced_stream_loading_request:
            self.forced_stream_loading_request = False
            self.automatic_loading_request = False
            self.status.setText(f"当前直播加载画面识别失败：{message}")
            self.recognition_error_event.emit(str(message))
            return
        if self.automatic_loading_request:
            self.automatic_loading_request = False
            self.status.setText(f"自动加载画面识别失败：{message}")
            self.recognition_error_event.emit(str(message))
            return
        if self.automatic_scoreboard_request:
            self.automatic_scoreboard_request = False
            self.status.setText(f"自动计分板识别失败：{message}")
            self.recognition_error_event.emit(str(message))
            return
        # The legacy recognition window is intentionally hidden in this UI,
        # so its QMessageBox would be detached from the visible workflow.
        # Report an explicit manual-screenshot error in the status card instead.
        self.status.setText(f"手动截图未识别：{message}")
        self.set_capture_actions_enabled(True)
        self.recognition_error_event.emit(f"手动截图未识别：{message}")


class LocalBridge(QObject):
    stateChanged = Signal(str)

    def __init__(self, owner: "LocalTimerWindow") -> None:
        super().__init__(owner)
        self.owner = owner

    @Slot(result=str)
    def getState(self) -> str:
        return json.dumps(self.owner.snapshot(), ensure_ascii=False)

    @Slot(str, str)
    def command(self, name: str, value: str) -> None:
        self.owner.run_command(name, value)


class LocalTimerWindow(QMainWindow):
    discord_review_event = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._screen_positioned = False
        self.setWindowTitle("Wild Rift 敌方技能监控")
        self.setMinimumSize(760, 560)
        self._resize_within_screen(1480, 900)

        self._server: ThreadingHTTPServer | None = None
        self._last_state = ""
        self._last_frame = b""
        self._last_event: dict[str, Any] = {}
        self._last_ocr: dict[str, Any] = {}
        self._pending: list[dict[str, Any]] = []
        self._recent_resolved_events: list[dict[str, Any]] = []
        self._previous_remaining: dict[tuple[str, str], int] = {}
        self._voice_marks: set[tuple[str, str, int, str]] = set()
        self._roster_confirmation: dict[str, Any] | None = None
        self._discord_worker: DiscordStreamWorker | None = None
        self._retired_discord_workers: set[DiscordStreamWorker] = set()
        self._discord_observation: dict[str, Any] = {}
        # Keep the latest materially different live OCR region.  Tiny locator
        # jitter is ignored, while Discord chat/focus/layout changes must move
        # the region even when the outer window size is unchanged.
        self._auto_monitor_window_box: tuple[int, int, int, int] | None = None
        self._discord_status = "尚未连接 Discord 直播"
        self._screen_type = "unknown"
        self._screen_confidence = 0.0
        self._screen_candidate = "unknown"
        self._screen_candidate_count = 0
        self._match_sequence = MatchSequenceGate()
        self._draft_reset_gate = DraftResetGate()
        self._manual_region_override = False
        self._auto_monitor_owned = False
        self._auto_monitor_paused = False
        self._pending_auto_monitor = False
        self._auto_monitor_failure_count = 0
        self._auto_monitor_retry_after = 0.0
        self._pending_loading_frame = b""
        self._loading_attempts = 0
        self._last_loading_attempt = 0.0
        self._loading_succeeded_episode = False
        self._loading_prompted_episode = False
        self._loading_rejected_until = 0.0
        self._uncertain_loading_count = 0
        self._screen_confirmation: dict[str, Any] | None = None
        self._confirmation_frame_jpeg = b""
        self._pending_scoreboard_frame = b""
        self._scoreboard_attempts = 0
        self._last_scoreboard_attempt = 0.0
        self._scoreboard_succeeded_episode = False
        self._manual_roster_lock = False
        self._roster_recognition: dict[str, Any] = {
            "status": "idle",
            "source": "",
            "recognized": 0,
            "attempt": 0,
            "message": "尚未开始本局阵容识别。",
            "can_retry": False,
        }
        self._forced_loading_frame = b""
        self._forced_loading_deadline = 0.0
        self._forced_loading_allow_local_ai = False
        self._forced_loading_enemy_side = ""
        self._manual_screen_assertion_until = 0.0
        self._loading_transition_armed = False
        self._loading_transition_evidence_count = 0
        self._loading_transition_asserted_until = 0.0
        self._stage_sample_collector = StageSampleCollector()
        self._stage_training_process: subprocess.Popen[str] | None = None

        self.engine = HeadlessRecognitionWindow()
        self._stage_ocr_dir = Path(self.engine.capture_temp_dir.name) / "discord_stage_ocr"
        self._stage_ocr_dir.mkdir(parents=True, exist_ok=True)
        self.engine.automatic_loading_state_provider = lambda: self._screen_type == "loading"
        self.engine.spell_event.connect(self._on_spell_event)
        self.engine.frame_event.connect(self._on_frame)
        self.engine.ocr_event.connect(self._on_ocr)
        self.engine.monitor_finished_event.connect(self._on_live_monitor_finished)
        self.engine.monitor_error_event.connect(self._on_auto_monitor_error)
        self.engine.roster_event.connect(self._on_auto_roster_result)
        self.engine.scoreboard_event.connect(self._on_auto_scoreboard_result)
        self.engine.recognition_error_event.connect(self._on_auto_recognition_error)
        self.voice = DiscordVoiceBot()
        self.discord_channels = DiscordChannelStore()
        self.discord_channels.migrate_voice_channel(self.voice.config.voice_channel_id)
        self.discord_review_event.connect(self._on_discord_review_event)
        self.voice.set_confirmation_callback(
            lambda payload: self.discord_review_event.emit(dict(payload))
        )
        self._apply_selected_voice_channel()
        self._voice_retry_after = 0.0
        self.local_tts: QTextToSpeech | None = None

        self._start_server()
        self._build_window()

        self.publisher = QTimer(self)
        self.publisher.setInterval(250)
        self.publisher.timeout.connect(self._tick)
        self.publisher.start()
        self._tick()

    def _start_server(self) -> None:
        if not (LOCAL_UI / "index.html").is_file():
            raise RuntimeError(f"找不到本地界面：{LOCAL_UI}")
        handler = functools.partial(LocalStaticHandler, directory=str(LOCAL_UI))
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self._server.server_address[1]}"
        self.local_url = QUrl(f"{self.origin}/")

    def _build_window(self) -> None:
        self.web = QWebEngineView(self)
        self.channel = QWebChannel(self.web.page())
        self.bridge = LocalBridge(self)
        self.channel.registerObject("bridge", self.bridge)
        self.web.page().setWebChannel(self.channel)
        if os.environ.get("WR_LOCAL_SMOKE_TEST") == "1":
            self.web.loadFinished.connect(lambda ok: print(f"LOCAL_UI_LOADED={int(ok)}", flush=True))
        self.web.setUrl(self.local_url)
        self.setCentralWidget(self.web)

    def _resize_within_screen(self, preferred_width: int, preferred_height: int) -> None:
        """Keep the native window inside the current Windows work area."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.resize(preferred_width, preferred_height)
            return
        available = screen.availableGeometry()
        horizontal_margin = 32
        # Windows adds a small DWM resize border outside Qt's frameGeometry().
        # Leave enough room for that border as well as the native title bar.
        vertical_margin = 48
        width = min(preferred_width, max(self.minimumWidth(), available.width() - horizontal_margin))
        height = min(preferred_height, max(self.minimumHeight(), available.height() - vertical_margin))
        self.resize(width, height)

    def _place_window_on_screen(self, *, center: bool = True) -> None:
        """Move the complete native frame, including its title bar, on screen."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        frame = self.frameGeometry()
        if center:
            x = available.left() + max(0, (available.width() - frame.width()) // 2)
            y = available.top() + max(0, (available.height() - frame.height()) // 2)
        else:
            max_x = max(available.left(), available.right() - frame.width() + 1)
            max_y = max(available.top(), available.bottom() - frame.height() + 1)
            x = min(max(frame.left(), available.left()), max_x)
            y = min(max(frame.top(), available.top()), max_y)
        self.move(x, y)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._screen_positioned:
            return
        self._screen_positioned = True
        QTimer.singleShot(0, lambda: self._place_window_on_screen(center=True))

    @staticmethod
    def _decode(value: str) -> Any:
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value

    def _launch_selector(self, action) -> None:
        self.hide()
        action()
        QTimer.singleShot(100, self._wait_for_selector)

    def _wait_for_selector(self) -> None:
        selector = getattr(self.engine, "region_selector", None)
        if selector is not None:
            QTimer.singleShot(100, self._wait_for_selector)
            return
        self.show()
        self.raise_()
        self.activateWindow()

    def run_command(self, name: str, raw: str = "") -> None:
        value = self._decode(raw)
        panel = self.engine.cooldown_panel
        if name == "capture_loading":
            self._release_manual_roster_lock()
            self._launch_selector(self.engine.capture_roster_from_screen)
        elif name == "recognize_current_loading":
            self._release_manual_roster_lock()
            self._recognize_current_discord_loading()
        elif name == "capture_scoreboard":
            self._release_manual_roster_lock()
            self._launch_selector(self.engine.capture_scoreboard_from_screen)
        elif name == "retry_roster":
            self._retry_current_roster()
        elif name == "select_region":
            self._manual_region_override = True
            self._auto_monitor_owned = False
            self._auto_monitor_paused = True
            self.engine.monitor_capture_provider = None
            self._launch_selector(self.engine.choose_monitor_region)
        elif name == "start_monitor":
            self._auto_monitor_owned = False
            self._auto_monitor_paused = True
            self.engine.monitor_capture_provider = None
            self.engine.start_live_monitor()
        elif name == "stop_monitor":
            self._auto_monitor_paused = True
            self.engine.stop_live_monitor()
        elif name == "auto_locate_stream":
            self._manual_region_override = False
            self._auto_monitor_paused = False
            self._start_discord_stream(open_saved_channel=False)
        elif name == "connect_discord_stream":
            self._manual_region_override = False
            self._auto_monitor_paused = False
            self._start_discord_stream(open_saved_channel=True)
        elif name == "disconnect_discord_stream":
            self._stop_discord_stream(stop_monitor=True)
            self.voice.disconnect_async()
        elif name == "profile_select":
            self._select_discord_profile(str(value))
        elif name == "profile_save" and isinstance(value, dict):
            self._save_discord_profile(value)
        elif name == "profile_delete":
            self._delete_discord_profile(str(value))
        elif name == "clear":
            panel.clear_roster()
            self._manual_roster_lock = False
            self._roster_confirmation = None
            self.engine.results = []
            self.engine.roster_results = []
            self.engine.has_current_roster = False
            save_last_roster([])
            self._clear_pending_reviews("本地软件已清空阵容和待确认记录")
            self._last_event = {}
            self._roster_recognition = {
                "status": "idle", "source": "", "recognized": 0, "attempt": 0,
                "message": "阵容已清空，等待下一次加载界面或计分板识别。",
                "can_retry": bool(self._discord_observation.get("frame_jpeg")),
            }
        elif name == "ready":
            panel.reset_all()
        elif name == "set_side":
            side = "left" if value == "left" else "right"
            panel.set_scoreboard_enemy_side(side)
            index = self.engine.scoreboard_side_combo.findData(side)
            if index >= 0:
                self.engine.scoreboard_side_combo.setCurrentIndex(index)
        elif name == "set_language":
            self._set_recognition_language(str(value))
        elif name == "add_hero":
            self._add_hero(str(value))
        elif name == "replace_hero" and isinstance(value, dict):
            self._replace_hero(int(value.get("index", -1)), str(value.get("hero_id", "")))
        elif name == "remove_hero":
            self._remove_hero(int(value))
        elif name == "spell" and isinstance(value, dict):
            self._spell_action(value)
        elif name == "review" and isinstance(value, dict):
            self._review_action(value)
        elif name == "screen_confirmation" and isinstance(value, dict):
            self._handle_screen_confirmation(value)
        elif name == "voice_save" and isinstance(value, dict):
            self._save_voice(value)
        elif name == "voice_connect":
            self._apply_selected_voice_channel()
            if not self.voice.connect_async():
                QMessageBox.warning(self, "Discord 语音", self.voice.last_error)
        elif name == "voice_disconnect":
            self.voice.disconnect_async()
        elif name == "voice_test":
            self.voice.test_async()
        elif name == "local_voice_test":
            self._speak_local("本地语音播报测试成功")
        elif name == "review_stage_samples":
            self._open_stage_sample_reviewer()
        elif name == "train_stage_model":
            self._start_stage_model_training()
        self._tick()

    def _open_stage_sample_reviewer(self) -> None:
        script = ROOT / "scripts" / "label_stage_frames.py"
        try:
            subprocess.Popen([sys.executable, str(script)], cwd=str(ROOT))
            self._discord_status = "已打开困难画面审核窗口；用快捷键标注后可自动训练。"
        except OSError as exc:
            QMessageBox.warning(self, "画面模型", f"无法打开样本审核窗口：{exc}")

    def _start_stage_model_training(self) -> None:
        if self._stage_training_process is not None and self._stage_training_process.poll() is None:
            self._discord_status = "画面模型正在训练，请等待当前任务完成。"
            return
        command = [
            sys.executable,
            str(ROOT / "scripts" / "train_stage_classifier.py"),
            "--activate",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self._stage_training_process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=flags,
            )
        except OSError as exc:
            QMessageBox.warning(self, "画面模型", f"无法启动自动训练：{exc}")
            return
        self._discord_status = "正在后台自动训练并验证画面模型；直播读取不会上传到网络。"
        QTimer.singleShot(800, self._poll_stage_model_training)

    def _poll_stage_model_training(self) -> None:
        process = self._stage_training_process
        if process is None:
            return
        if process.poll() is None:
            QTimer.singleShot(800, self._poll_stage_model_training)
            return
        output, _ = process.communicate()
        return_code = int(process.returncode or 0)
        self._stage_training_process = None
        if return_code == 0:
            if self._discord_worker is not None:
                self._discord_worker.learned_stage_classifier = LearnedStageClassifier()
            self._discord_status = "画面模型训练、固定测试和激活已完成；当前直播已加载新模型。"
        else:
            tail = "\n".join(str(output or "").splitlines()[-8:])
            self._discord_status = "候选画面模型未通过安全测试，已保留当前正式模型。"
            QMessageBox.warning(self, "画面模型", f"自动训练未通过安全门：\n{tail}")

    def _set_recognition_language(self, language: str) -> None:
        """Change OCR models/dictionaries without changing capture geometry."""
        index = self.engine.language_combo.findData(language)
        if index < 0:
            return
        previous = self.engine.recognition_language
        self.engine.language_combo.setCurrentIndex(index)
        current = self.engine.recognition_language
        if current == previous:
            return

        # Both workers read this field before each OCR pass. Updating it is
        # thread-safe for an immutable string and avoids interrupting a live
        # Discord capture or losing a just-appeared skill notification.
        if self._discord_worker is not None and self._discord_worker.isRunning():
            self._discord_worker.language = current
        live_worker = self.engine.live_worker
        if live_worker is not None and live_worker.isRunning():
            live_worker.language = current

        label = self.engine.language_combo.currentText()
        self._discord_status = f"识别语言已切换为 {label}；下一轮画面和技能 OCR 立即使用新语言。"

    def _apply_selected_voice_channel(self) -> None:
        profile = self.discord_channels.selected
        if profile is None:
            self.voice.set_confirmation_channel(self.voice.config.voice_channel_id)
            return
        current = self.voice.config
        confirmation_channel_id = (
            profile.confirmation_channel_id
            or profile.channel_id
            or current.voice_channel_id
        )
        self.voice.set_confirmation_channel(confirmation_channel_id)
        if current.voice_channel_id != profile.channel_id:
            self.voice.save_config(DiscordVoiceConfig(
                bot_token=current.bot_token,
                voice_channel_id=profile.channel_id,
                voice=current.voice,
                enabled=current.enabled,
                local_enabled=current.local_enabled,
                confirmations_enabled=current.confirmations_enabled,
            ))

    def _auto_connect_saved_voice(self) -> str:
        """Connect the shared Bot client for voice and/or remote confirmation."""
        self._apply_selected_voice_channel()
        config = self.voice.config
        if not config.enabled and not config.confirmations_enabled:
            return "Discord Bot 功能未启用"
        if not config.bot_token:
            self.voice.last_error = "Discord Bot 功能已开启，但尚未配置 Bot Token。"
            return self.voice.last_error
        if config.enabled and not config.voice_channel_id.isdigit():
            self.voice.last_error = "Discord 语音已开启，但直播与语音频道 ID 未配置。"
            if not (
                config.confirmations_enabled and
                self.voice.confirmation_channel_id.isdigit()
            ):
                return self.voice.last_error
        if (
            config.confirmations_enabled and
            not self.voice.confirmation_channel_id.isdigit() and
            not (config.enabled and config.voice_channel_id.isdigit())
        ):
            self.voice.last_error = "Discord 远程确认已开启，但没有可用的确认频道或直播与语音频道 ID。"
            return self.voice.last_error
        if self.voice.is_voice_connected():
            self._voice_retry_after = 0.0
            return "Discord 语音已连接"
        if self.voice.client_ready:
            if self.voice.connect_async():  # Also moves to a newly selected profile channel.
                self._voice_retry_after = time.monotonic() + 12.0
                return "Discord Bot 已上线，正在加入语音频道"
            return f"Discord Bot 加入语音失败：{self.voice.last_error}"
        if self.voice.connecting:
            return "Discord Bot 连接中"
        if self.voice.connect_async():
            self._voice_retry_after = time.monotonic() + 12.0
            return "正在自动连接 Discord Bot"
        return f"Discord Bot 自动连接失败：{self.voice.last_error}"

    def _maintain_discord_voice(self) -> None:
        """Keep voice joined whenever the Discord live source is active."""
        config = self.voice.config
        stream_running = bool(self._discord_worker and self._discord_worker.isRunning())
        stream_connected = bool(self._discord_observation.get("connected"))
        if not (config.enabled and stream_running and stream_connected):
            return
        if self.voice.is_voice_connected():
            self._voice_retry_after = 0.0
            return
        if self.voice.connecting:
            return
        now = time.monotonic()
        if now < self._voice_retry_after:
            return
        started = self.voice.connect_async()
        # A transient gateway/voice handshake failure must not leave a working
        # stream without announcements.  Retry slowly so a permanent config
        # error cannot create a tight reconnect loop.
        self._voice_retry_after = now + (12.0 if started else 30.0)

    def _select_discord_profile(self, profile_id: str) -> None:
        if not self.discord_channels.select(profile_id):
            return
        self._apply_selected_voice_channel()
        profile = self.discord_channels.selected
        profile_name = profile.name if profile is not None else "未命名频道"
        if self.voice.client_ready or self.voice.connecting:
            voice_status = self._auto_connect_saved_voice()
            self._discord_status = f"已切换到配置：{profile_name}；{voice_status}"
        else:
            self._discord_status = f"已切换到配置：{profile_name}；连接直播时 Bot 会加入该语音频道。"
        if self._discord_worker is not None and self._discord_worker.isRunning():
            self._start_discord_stream(open_saved_channel=False)

    def _save_discord_profile(self, value: dict[str, Any]) -> None:
        try:
            profile = self.discord_channels.upsert(value)
        except ValueError as exc:
            QMessageBox.warning(self, "Discord 频道配置", str(exc))
            return
        self._apply_selected_voice_channel()
        self._discord_status = f"已保存 Discord 配置：{profile.name}"
        if self.voice.client_ready or self.voice.connecting:
            self._discord_status += f"；{self._auto_connect_saved_voice()}"
        if self._discord_worker is not None and self._discord_worker.isRunning():
            self._start_discord_stream(open_saved_channel=False)

    def _delete_discord_profile(self, profile_id: str) -> None:
        if not profile_id:
            return
        if self.discord_channels.delete(profile_id):
            self._apply_selected_voice_channel()
            self._discord_status = "已删除频道配置；可以新建或选择另一套配置。"
            if self._discord_worker is not None and self._discord_worker.isRunning():
                self._start_discord_stream(open_saved_channel=False)

    def _start_discord_stream(self, open_saved_channel: bool) -> None:
        profile = self.discord_channels.selected
        if open_saved_channel and profile is not None:
            if profile.guild_id and profile.stream_channel_id:
                if not open_discord_channel(profile):
                    self._discord_status = "频道链接无效；仍会自动查找已打开的 Discord 直播。"
            else:
                self._discord_status = "当前配置未填写服务器/直播与语音频道 ID；正在查找已打开的 Discord。"
        # Reconnects can join a different match at any stage. Retaining the
        # previous result/loading phase would reject the new game indefinitely.
        self._stop_discord_stream(stop_monitor=True)
        self._discord_worker = DiscordStreamWorker(
            profile,
            self.engine.recognition_language,
            stage_ocr_provider=self._paddle_stage_ocr,
        )
        self._discord_worker.observation.connect(self._on_discord_observation)
        self._discord_worker.status_changed.connect(self._on_discord_status)
        self._discord_worker.failed.connect(self._on_discord_failure)
        self._retired_discord_workers.add(self._discord_worker)
        self._discord_worker.finished.connect(self._on_retired_discord_worker_finished)
        voice_status = self._auto_connect_saved_voice()
        self._discord_status = f"正在寻找 Discord 窗口和直播画面…；{voice_status}"
        self._discord_worker.start()

    def _paddle_stage_ocr(self, image: Image.Image, language: str) -> str:
        """Read stage text with the selected Paddle model when Windows cannot."""

        # A prior worker may still be finishing its daemon OCR request while a
        # Discord profile is switched.  Give every request an isolated folder
        # so neither pass can overwrite the other's frame.
        with tempfile.TemporaryDirectory(
            prefix="request_",
            dir=str(self._stage_ocr_dir),
        ) as directory:
            path = Path(directory) / "frame.png"
            preview = image.convert("RGB")
            preview.thumbnail((1280, 800), Image.Resampling.LANCZOS)
            preview.save(path, "PNG")
            payload = PADDLE_CLIENT.request_directory(directory, language)
            texts = payload.get("texts", {}) if isinstance(payload, dict) else {}
            if not isinstance(texts, dict):
                return ""
            return " / ".join(
                str(text).strip() for text in texts.values()
                if str(text).strip()
            )

    def _stop_discord_stream(self, stop_monitor: bool = False) -> None:
        # Invalidate in-flight automatic results without relabelling them as
        # manual requests. Committed rosters, timers and manual locks survive.
        self.engine.discord_session_generation += 1
        self._match_sequence.disconnect()
        self._draft_reset_gate.disconnect()
        self._screen_type = "unknown"
        self._screen_confidence = 0.0
        self._screen_candidate = "unknown"
        self._screen_candidate_count = 0
        worker, self._discord_worker = self._discord_worker, None
        if worker is not None and worker.isRunning():
            # Windows OCR may outlast the UI wait. Keep a strong reference
            # until finished so a reconnect never destroys a running QThread.
            worker.requestInterruption()
            worker.wait(15000)
        self._discord_observation = {}
        self._auto_monitor_window_box = None
        self._discord_status = "Discord 直播已断开"
        self._pending_auto_monitor = False
        self._screen_confirmation = None
        self._confirmation_frame_jpeg = b""
        self._uncertain_loading_count = 0
        self._auto_monitor_failure_count = 0
        self._auto_monitor_retry_after = 0.0
        self._loading_transition_armed = False
        self._loading_transition_evidence_count = 0
        self._loading_transition_asserted_until = 0.0
        self._pending_loading_frame = b""
        self._loading_attempts = 0
        self._last_loading_attempt = 0.0
        self._loading_succeeded_episode = False
        self._loading_prompted_episode = False
        self._loading_rejected_until = 0.0
        self._pending_scoreboard_frame = b""
        self._scoreboard_attempts = 0
        self._last_scoreboard_attempt = 0.0
        self._scoreboard_succeeded_episode = False
        self._forced_loading_frame = b""
        self._forced_loading_deadline = 0.0
        self._forced_loading_allow_local_ai = False
        self._forced_loading_enemy_side = ""
        self._manual_screen_assertion_until = 0.0
        self._last_frame = b""
        self._clear_pending_reviews("直播连接已结束，旧确认已关闭")
        self._recent_resolved_events.clear()
        self._roster_confirmation = None
        self._last_event = {}
        self._last_ocr = {}
        if not self._manual_region_override:
            # Never scan the old stream's coordinates while locating the new
            # one. An explicitly selected desktop region remains untouched.
            self.engine.monitor_box = None
            self.engine.monitor_capture_provider = None
        if stop_monitor and self._auto_monitor_owned:
            self._auto_monitor_owned = False
            self.engine.stop_live_monitor()

    @Slot()
    def _on_retired_discord_worker_finished(self) -> None:
        self._retired_discord_workers.discard(self.sender())

    def _on_discord_status(self, message: str) -> None:
        if not LocalTimerWindow._is_current_discord_signal(self):
            return
        if (
            self._screen_type in {"loading", "scoreboard"} and
            self.engine.worker is not None and self.engine.worker.isRunning()
        ):
            return
        self._discord_status = str(message)

    def _on_discord_failure(self, message: str) -> None:
        if not LocalTimerWindow._is_current_discord_signal(self):
            return
        self._discord_status = f"Discord 直播读取失败：{message}"

    def _is_current_discord_signal(self) -> bool:
        sender = getattr(self, "sender", lambda: None)()
        return sender is None or sender is self._discord_worker

    @staticmethod
    def _box_changed(first: tuple[int, ...] | None, second: tuple[int, ...] | None) -> bool:
        if not first or not second or len(first) != 4 or len(second) != 4:
            return True
        return any(abs(int(left) - int(right)) > 12 for left, right in zip(first, second))

    def _on_discord_observation(self, observation: dict[str, Any]) -> None:
        if not LocalTimerWindow._is_current_discord_signal(self):
            return
        old_box = tuple(self._discord_observation.get("chat_box", [])) or None
        self._discord_observation = dict(observation)
        if getattr(self, "_stage_sample_collector", None) is not None:
            LocalTimerWindow._collect_difficult_stage_frame(self, observation)
        # Window capture and Bot voice use different Discord connections.  A
        # successful live observation is the definitive point at which both
        # should be active, so recover voice here if its earlier attempt raced
        # Discord startup or a channel switch.
        self._maintain_discord_voice()
        display_frame = observation.get("frame_jpeg") or observation.get("preview_jpeg")
        if display_frame and not (self.engine.live_worker and self.engine.live_worker.isRunning()):
            self._last_frame = bytes(display_frame)

        state = str(observation.get("screen_type") or "unknown")
        if state not in SCREEN_LABELS:
            state = "unknown"
        definite_draft = (
            state == "draft" and (
                float(observation.get("draft_visual_score") or 0.0) >= 0.80 or
                int(observation.get("draft_text_evidence") or 0) >= 2 or
                bool(observation.get("draft_text_strong"))
            )
        )
        if definite_draft:
            # A previous false loading decision must not lock the lifecycle
            # gate. Only conclusive full-frame selection evidence can use this
            # narrow backward correction.
            self._match_sequence.correct_false_loading_to_draft()
            self._loading_transition_armed = False
            self._loading_transition_evidence_count = 0
            self._loading_transition_asserted_until = 0.0
            self._pending_loading_frame = b""
            self._loading_attempts = 0
            self._last_loading_attempt = 0.0
        now = time.monotonic()
        if now < self._loading_transition_asserted_until:
            state = "loading"
        if state == "loading" and time.monotonic() < self._loading_rejected_until:
            state = "unknown"
        self._screen_confidence = float(observation.get("confidence") or 0.0)
        uncertain_loading = (
            time.monotonic() >= self._loading_rejected_until and
            self._match_sequence.can_transition("loading") and
            is_uncertain_loading_observation(
                observation,
                after_draft=self._match_sequence.phase == "draft",
            )
        )
        if uncertain_loading:
            self._uncertain_loading_count += 1
        else:
            self._uncertain_loading_count = 0
        if state == self._screen_candidate:
            self._screen_candidate_count += 1
        else:
            self._screen_candidate = state
            self._screen_candidate_count = 1
        # A real loading screen may survive for only one expensive stage-OCR
        # cycle.  Its strong two-row card geometry is already more specific
        # than a second identical observation, so preserve that captured frame
        # immediately. Ambiguous loading guesses retain the normal two-frame
        # gate and the separate operator-confirmation path.
        required = (
            1 if state == "loading" and is_definite_loading_observation(observation)
            else (2 if state != "unknown" else 3)
        )
        if self._screen_candidate_count >= required:
            conclusive_state = bool(
                definite_draft or
                (state == "loading" and is_definite_loading_observation(observation))
            )
            self._apply_screen_state(
                state,
                bytes(observation.get("frame_jpeg") or b""),
                conclusive=conclusive_state,
            )
        if (
            state not in {"unknown", "loading"} and
            self._screen_candidate_count >= required and
            self._screen_confirmation is None and
            not (self.engine.worker is not None and self.engine.worker.isRunning())
        ):
            # A stable, clearly different screen ends the previous loading-like
            # episode, allowing a future match to ask once again if necessary.
            self._loading_prompted_episode = False
        if (
            self._uncertain_loading_count >= 3 and
            not (self.engine.worker is not None and self.engine.worker.isRunning())
        ):
            loading_score = float((observation.get("scores") or {}).get("loading") or 0.0)
            self._offer_loading_confirmation(
                None,
                confidence=loading_score,
                uncertain_screen=True,
            )

        new_box = tuple(observation.get("chat_box", [])) or None
        if (
            self._screen_type == "game" and new_box and
            (self._box_changed(old_box, new_box) or self.engine.monitor_box is None)
        ):
            self._set_auto_monitor_box(new_box)

    def _collect_difficult_stage_frame(self, observation: dict[str, Any]) -> None:
        prediction = observation.get("learned_stage")
        frame_jpeg = observation.get("frame_jpeg")
        if not isinstance(prediction, dict) or not prediction.get("available") or not frame_jpeg:
            return
        try:
            with Image.open(io.BytesIO(bytes(frame_jpeg))) as image:
                self._stage_sample_collector.maybe_save(
                    image.convert("RGB"),
                    prediction=prediction,
                    rule_result=observation,
                )
        except (OSError, ValueError):
            return

    def _recognize_current_discord_loading(self) -> None:
        """Trust the operator's state label and analyze the current full stream frame."""
        frame_jpeg = bytes(self._discord_observation.get("frame_jpeg") or b"")
        if not frame_jpeg:
            self._discord_status = (
                "还没有取得可用的 Discord 直播画面；请先连接并让右侧画面预览正常显示。"
            )
            return
        if bool(self._discord_observation.get("draft_text_strong")):
            self._discord_status = (
                "当前画面仍有明确的选人/准备界面标题，已阻止按加载界面裁图；"
                "请等待真正的上下两排十人加载画面。"
            )
            self._announce_confirmation("当前仍是选人准备界面，请等待加载画面")
            return
        self._queue_forced_loading_recognition(frame_jpeg, allow_local_ai=False)

    def _queue_forced_loading_recognition(
        self,
        frame_jpeg: bytes,
        *,
        allow_local_ai: bool,
        enemy_side: str = "",
    ) -> None:
        self._forced_loading_frame = frame_jpeg
        self._forced_loading_allow_local_ai = allow_local_ai
        self._forced_loading_enemy_side = enemy_side if enemy_side in {"top", "bottom"} else ""
        wait_seconds = 75.0 if allow_local_ai else 20.0
        self._forced_loading_deadline = time.monotonic() + wait_seconds
        self._manual_screen_assertion_until = time.monotonic() + wait_seconds
        self._auto_monitor_paused = False
        if self.engine.live_worker is not None and self.engine.live_worker.isRunning():
            self._auto_monitor_owned = False
            self.engine.stop_live_monitor()
        mode = "深度识别" if allow_local_ai else "快速识别"
        side_text = (
            "敌方上排" if self._forced_loading_enemy_side == "top" else
            "敌方下排" if self._forced_loading_enemy_side == "bottom" else
            "自动判断敌方位置"
        )
        self._discord_status = f"已按你的确认保存当前加载画面，正在准备{mode}{side_text}阵容…"
        QTimer.singleShot(0, self._start_forced_loading_recognition)

    def _offer_loading_confirmation(
        self,
        recognized: int | None,
        *,
        confidence: float | None = None,
        uncertain_screen: bool = False,
        enemy_side_uncertain: bool = False,
    ) -> None:
        if self._loading_prompted_episode or self._screen_confirmation is not None:
            return
        frame_jpeg = bytes(self._pending_loading_frame or self._discord_observation.get("frame_jpeg") or b"")
        if not frame_jpeg:
            return
        self._loading_prompted_episode = True
        self._confirmation_frame_jpeg = frame_jpeg
        if uncertain_screen:
            message = "程序连续检测到当前画面很像加载界面，但把握不足。若这是加载界面，请直接选择敌方在上排还是下排。"
            voice_message = "请确认当前是否为加载界面"
            stage = "uncertain_screen"
        elif enemy_side_uncertain:
            message = (
                f"程序已经读到 {int(recognized or 0)}/5 名英雄，但无法可靠判断哪一排是敌方。"
                "请按直播方视角选择敌方所在排。"
            )
            voice_message = "请确认敌方在上排还是下排"
            stage = "enemy_side"
        else:
            message = (
                f"程序判断当前像加载界面，但快速识别只确认 {int(recognized or 0)}/5。"
                "若这是加载界面，请选择敌方在上排还是下排后进行深度识别。"
            )
            voice_message = "请确认敌方在上排还是下排"
            stage = "incomplete_roster"
        self._screen_confirmation = {
            "id": uuid.uuid4().hex,
            "type": "loading",
            "stage": stage,
            "confidence": round(float(self._screen_confidence if confidence is None else confidence), 3),
            "recognized": None if recognized is None else int(recognized),
            "message": message,
        }
        self._announce_confirmation(voice_message)

    def _handle_screen_confirmation(self, value: dict[str, Any]) -> None:
        confirmation = self._screen_confirmation
        if not confirmation or str(value.get("id", "")) != confirmation.get("id"):
            return
        action = str(value.get("action", "later"))
        frame_jpeg = self._confirmation_frame_jpeg
        self._screen_confirmation = None
        self._confirmation_frame_jpeg = b""
        enemy_side = {
            "confirm_enemy_top": "top",
            "confirm_enemy_bottom": "bottom",
        }.get(action, "")
        if enemy_side and frame_jpeg:
            self._queue_forced_loading_recognition(
                frame_jpeg,
                allow_local_ai=True,
                enemy_side=enemy_side,
            )
        elif action == "confirm_loading" and frame_jpeg:
            # Backward-compatible action used by older cached local UI pages.
            self._queue_forced_loading_recognition(frame_jpeg, allow_local_ai=True)
        elif action == "reject_loading":
            self._loading_rejected_until = time.monotonic() + 20.0
            self._discord_status = "已按你的确认忽略本次加载界面判断，20 秒内不会再次询问。"
        else:
            self._discord_status = "已暂不处理这次加载界面确认；自动画面监控继续运行。"

    def _start_forced_loading_recognition(self) -> None:
        if not self._forced_loading_frame:
            return
        if time.monotonic() > self._forced_loading_deadline:
            self._forced_loading_frame = b""
            self._forced_loading_enemy_side = ""
            self._manual_screen_assertion_until = 0.0
            self._discord_status = "等待当前任务结束超时；请在加载画面仍显示时再点一次识别按钮。"
            return
        if self.engine.live_worker is not None and self.engine.live_worker.isRunning():
            self.engine.stop_live_monitor()
            QTimer.singleShot(200, self._start_forced_loading_recognition)
            return
        if self.engine.worker is not None and self.engine.worker.isRunning():
            self._discord_status = "正在等待上一项阵容识别结束，随后识别你指定的当前加载画面…"
            QTimer.singleShot(250, self._start_forced_loading_recognition)
            return

        frame_jpeg, self._forced_loading_frame = self._forced_loading_frame, b""
        allow_local_ai = self._forced_loading_allow_local_ai
        self._forced_loading_allow_local_ai = False
        enemy_side, self._forced_loading_enemy_side = self._forced_loading_enemy_side, ""
        capture_path = Path(self.engine.capture_temp_dir.name) / "discord_forced_loading_capture.jpg"
        try:
            capture_path.write_bytes(frame_jpeg)
        except OSError as exc:
            self._manual_screen_assertion_until = 0.0
            self._discord_status = f"无法保存当前 Discord 加载画面：{exc}"
            return
        self.engine.load_image(str(capture_path))
        # Keep this tagged as a Discord-frame result so the restored UI can
        # distinguish it from a manual file import. The explicit screen/side
        # confirmation lets the result preserve even one or two reliable names;
        # unresolved slots are handed to the sequential hero picker.
        self.engine.automatic_loading_request = True
        self.engine.forced_stream_loading_request = True
        self.engine.start_recognition(
            allow_local_ai=allow_local_ai,
            confirmed_loading=allow_local_ai,
            enemy_side_override=enemy_side or None,
            already_normalized=True,
            coordinate_profile=(
                str(self._discord_observation.get("stream_coordinate_profile") or "")
                if self._discord_observation.get("stream_coordinate_confirmed") else
                None
            ),
        )
        mode = "深度" if allow_local_ai else "快速"
        target_text = (
            "敌方上排阵容" if enemy_side == "top" else
            "敌方下排阵容" if enemy_side == "bottom" else
            "由程序判断敌我位置后的敌方阵容"
        )
        self._discord_status = f"正在{mode}识别你确认的{target_text}；结果可靠后会立即更新…"

    def _apply_screen_state(
        self,
        state: str,
        frame_jpeg: bytes,
        *,
        conclusive: bool = False,
    ) -> None:
        # Frame classification is intentionally noisy. Only let a stable
        # observation affect roster/monitor behavior when it follows the real
        # Wild Rift order: draft -> loading -> game -> result -> draft.
        # Scoreboard is mapped to the game phase by MatchSequenceGate.
        if not self._match_sequence.accept(state, conclusive=conclusive):
            return
        reset_new_match = self._draft_reset_gate.observe(
            state,
            conclusive=conclusive,
        )
        previous = self._screen_type
        if state == previous:
            if state == "loading":
                self._maybe_auto_loading_recognition(frame_jpeg)
            elif state == "scoreboard":
                self._maybe_auto_scoreboard_recognition(frame_jpeg)
            elif state == "game":
                box = tuple(self._discord_observation.get("chat_box", [])) or None
                if box:
                    self._set_auto_monitor_box(box)
                self._ensure_auto_monitor()
            return

        self._screen_type = state
        self._auto_monitor_paused = False
        if state == "loading":
            self._loading_attempts = 0
            self._last_loading_attempt = 0.0
            self._loading_succeeded_episode = False
            # Preserve a prompt that was already raised while the classifier
            # was just below the loading threshold; otherwise the same visual
            # episode could ask twice as soon as confidence rises slightly.
            if self._screen_confirmation is None:
                self._loading_prompted_episode = False
            self._pending_loading_frame = frame_jpeg
            self._stop_auto_monitor()
            self._maybe_auto_loading_recognition(frame_jpeg)
        elif state == "scoreboard":
            self._scoreboard_attempts = 0
            self._last_scoreboard_attempt = 0.0
            self._scoreboard_succeeded_episode = False
            self._pending_scoreboard_frame = frame_jpeg
            self._stop_auto_monitor()
            self._maybe_auto_scoreboard_recognition(frame_jpeg)
        elif state == "game":
            if time.monotonic() >= self._loading_transition_asserted_until:
                self._loading_transition_armed = False
            self._pending_loading_frame = b""
            self._pending_scoreboard_frame = b""
            box = tuple(self._discord_observation.get("chat_box", [])) or None
            if box:
                self._set_auto_monitor_box(box)
            self._ensure_auto_monitor()
        elif state == "draft":
            self._loading_transition_asserted_until = 0.0
            # A preparation title in any supported language may be observed
            # after a noisy visual frame briefly looked like loading. Do not
            # let those false attempts consume the three recognition passes
            # reserved for the real two-row loading screen.
            self._loading_attempts = 0
            self._last_loading_attempt = 0.0
            self._loading_succeeded_episode = False
            # A stable transition into champion select marks a new match.
            # Never carry the previous enemy roster or cooldown deadlines into
            # it. The lifecycle gate remains locked across draft/unknown/queue
            # classifier flicker, rather than unlocking after a fixed timeout.
            if reset_new_match:
                self.engine.cooldown_panel.clear_roster()
                self._manual_roster_lock = False
                self.engine.results = []
                self.engine.roster_results = []
                self.engine.has_current_roster = False
                self.engine.last_hybrid_result = {}
                save_last_roster([])
                self._clear_pending_reviews("已进入新一局选人界面，旧确认已关闭")
                self._recent_resolved_events.clear()
                self._last_event = {}
                self._previous_remaining.clear()
                self._voice_marks.clear()
                self._screen_confirmation = None
                self._confirmation_frame_jpeg = b""
                self._roster_confirmation = None
                self._roster_recognition = {
                    "status": "waiting", "source": "loading", "recognized": 0, "attempt": 0,
                    "message": "新一局阵容已清空，等待真正的十人加载界面。",
                    "can_retry": False,
                }
            self._pending_loading_frame = b""
            self._pending_scoreboard_frame = b""
            self._stop_auto_monitor()
            self._discord_status = (
                "已识别选人准备界面："
                + ("上一局阵容、技能计时和待确认记录已清空；" if reset_new_match else "已保持新一局的空白状态；")
                + "画面中间是直播方队伍，敌方英雄尚未公开；"
                + "正在等待真正的加载界面自动读取敌方阵容。"
            )
            if reset_new_match:
                self._announce("已进入选人界面，上一局阵容和技能计时已清空")
        else:
            self._pending_loading_frame = b""
            self._pending_scoreboard_frame = b""
            self._stop_auto_monitor()

    def _set_auto_monitor_box(self, box: tuple[int, ...]) -> None:
        if self._manual_region_override or len(box) != 4:
            return
        candidate = tuple(map(int, box))
        observed_window = tuple(map(
            int, self._discord_observation.get("window_box", []),
        ))
        if len(observed_window) != 4:
            observed_window = ()

        current = tuple(map(int, self.engine.monitor_box or ()))
        if len(current) == 4 and not LocalTimerWindow._box_changed(current, candidate):
            # Suppress only genuine locator jitter.  Opening Discord chat,
            # expanding the stream, or switching embedded/focus layout can
            # move the correct region by hundreds of pixels without changing
            # the outer Discord window size; those material changes must take
            # effect immediately.
            self.engine.monitor_capture_provider = self._capture_discord_chat
            self._auto_monitor_window_box = observed_window or self._auto_monitor_window_box
            return

        # First location or a materially different live layout.
        self.engine.monitor_box = candidate
        self._auto_monitor_window_box = observed_window or None
        x, y, width, height = self.engine.monitor_box
        self.engine.monitor_status.setText(
            f"实时监控：Discord 直播 · 聊天区域已自动定位 ({x}, {y}) {width}×{height}"
        )
        self.engine.monitor_capture_provider = self._capture_discord_chat

    def _capture_discord_chat(self):
        observation = dict(self._discord_observation)
        # Capture the stabilized effective region.  `_set_auto_monitor_box`
        # ignores tiny jitter but accepts real Discord layout changes.
        monitor_box = tuple(map(int, self.engine.monitor_box or ()))
        if len(monitor_box) != 4:
            return None
        x, y, width, height = monitor_box
        if observation.get("capture_source") == "screen_capture":
            return ImageGrab.grab(
                bbox=(x, y, x + width, y + height), all_screens=True,
            ).convert("RGB")
        profile = self.discord_channels.selected
        expected_hwnd = int(observation.get("window_hwnd", 0) or 0)
        windows = list_discord_windows(profile.title_hint if profile else "")
        window = next((item for item in windows if item.hwnd == expected_hwnd), None)
        if window is None:
            window = find_discord_window(profile.title_hint if profile else "")
        captured = print_window(window) if window is not None else None
        if captured is None or window is None:
            return None
        window_x, window_y, _window_width, _window_height = window.box
        left, top = x - window_x, y - window_y
        if left < 0 or top < 0 or left + width > captured.width or top + height > captured.height:
            return None
        return captured.crop((left, top, left + width, top + height)).convert("RGB")

    def _stop_auto_monitor(self) -> None:
        self._pending_auto_monitor = False
        if self._auto_monitor_owned and self.engine.live_worker and self.engine.live_worker.isRunning():
            self.engine.stop_live_monitor()
        self._auto_monitor_owned = False

    def _ensure_auto_monitor(self) -> None:
        if (
            self._screen_type != "game" or self._manual_region_override or
            self._auto_monitor_paused or not self.engine.monitor_box
        ):
            return
        if self.engine.live_worker is not None and self.engine.live_worker.isRunning():
            return
        retry_delay = self._auto_monitor_retry_after - time.monotonic()
        if retry_delay > 0:
            QTimer.singleShot(int(retry_delay * 1000) + 50, self._ensure_auto_monitor)
            return
        if self.engine.worker is not None and self.engine.worker.isRunning():
            self._pending_auto_monitor = True
            return
        if not PADDLE_CLIENT.start():
            self._discord_status = "已定位游戏画面，但缺少 PaddleOCR 环境，无法自动开始文字监控。"
            return
        self._pending_auto_monitor = False
        self._auto_monitor_owned = True
        self.engine.monitor_capture_provider = self._capture_discord_chat
        self.engine.start_live_monitor()

    def _release_manual_roster_lock(self) -> None:
        """Allow an explicit user-requested recognition to replace corrections."""
        self._manual_roster_lock = False
        self._loading_succeeded_episode = False
        self._scoreboard_succeeded_episode = False

    def _retry_current_roster(self) -> None:
        """Retry the current Discord loading/scoreboard frame on demand."""
        frame = bytes(self._discord_observation.get("frame_jpeg") or b"")
        if not frame:
            message = "当前没有可用的 Discord 直播画面，请先连接直播并等待预览出现。"
            self.engine.cooldown_panel.status.setText(message)
            self._roster_recognition.update(status="failed", message=message, can_retry=False)
            return
        self._release_manual_roster_lock()
        if self._screen_type == "loading":
            self._loading_attempts = 0
            self._last_loading_attempt = 0.0
            self._pending_loading_frame = frame
            self._maybe_auto_loading_recognition(frame)
            return
        if self._screen_type == "scoreboard":
            self._scoreboard_attempts = 0
            self._last_scoreboard_attempt = 0.0
            self._pending_scoreboard_frame = frame
            self._maybe_auto_scoreboard_recognition(frame)
            return
        message = "当前画面不是加载界面或游戏计分板；请先打开其中一个画面，再点重新识别。"
        self.engine.cooldown_panel.status.setText(message)
        self._roster_recognition.update(status="failed", message=message, can_retry=True)

    def _maybe_auto_loading_recognition(self, frame_jpeg: bytes = b"") -> None:
        if self._screen_type != "loading" or self._loading_succeeded_episode or self._manual_roster_lock:
            return
        if frame_jpeg:
            self._pending_loading_frame = frame_jpeg
        if self.engine.live_worker is not None and self.engine.live_worker.isRunning():
            self._stop_auto_monitor()
            return
        if self.engine.worker is not None and self.engine.worker.isRunning():
            return
        now = time.monotonic()
        if not self._pending_loading_frame:
            return
        # Final defensive gate immediately before launching the expensive
        # roster recognizer. Even if a stale observation somehow said loading,
        # the saved frame itself cannot be a champion-select catalog.
        try:
            pending_image = Image.open(io.BytesIO(self._pending_loading_frame)).convert("RGB")
            pending_draft_visual = draft_selection_visual_score(pending_image)
        except (OSError, ValueError):
            pending_draft_visual = 0.0
        observation_draft_evidence = int(
            self._discord_observation.get("draft_text_evidence") or 0
        )
        observation_strong_draft_text = bool(
            self._discord_observation.get("draft_text_strong")
        )
        if (
            pending_draft_visual >= 0.80 or
            observation_draft_evidence >= 2 or
            observation_strong_draft_text
        ):
            self._pending_loading_frame = b""
            self._loading_attempts = 0
            self._discord_status = (
                "已确认当前仍是选人界面，已取消错误的加载阵容识别；"
                "正在等待真正的上下两排加载画面。"
            )
            self._roster_recognition = {
                "status": "waiting", "source": "loading", "recognized": 0,
                "attempt": 0, "message": self._discord_status,
                "can_retry": False,
            }
            return
        if self._loading_attempts >= 3 or now - self._last_loading_attempt < 2.0:
            return
        capture_path = Path(self.engine.capture_temp_dir.name) / "discord_loading_capture.jpg"
        try:
            capture_path.write_bytes(self._pending_loading_frame)
        except OSError as exc:
            self._discord_status = f"无法保存 Discord 加载画面：{exc}"
            return
        self._loading_attempts += 1
        self._last_loading_attempt = now
        self.engine.load_image(str(capture_path))
        self.engine.automatic_loading_request = True
        self.engine.start_recognition(
            allow_local_ai=False,
            already_normalized=True,
            coordinate_profile=(
                str(self._discord_observation.get("stream_coordinate_profile") or "")
                if self._discord_observation.get("stream_coordinate_confirmed") else
                None
            ),
        )
        self._discord_status = f"检测到加载界面，正在自动识别双方阵容（第 {self._loading_attempts} 次）…"
        self._roster_recognition = {
            "status": "running", "source": "loading", "recognized": 0,
            "attempt": self._loading_attempts, "message": self._discord_status,
            "can_retry": False,
        }

    def _on_auto_roster_result(self, payload: dict[str, Any]) -> None:
        recognized = int(payload.get("recognized_count") or 0)
        applied = bool(payload.get("automatic_applied"))
        rejection = str(payload.get("automatic_rejection") or "")
        forced_stream_frame = bool(payload.get("forced_stream_frame"))
        if forced_stream_frame:
            self._manual_screen_assertion_until = 0.0
        if forced_stream_frame and applied and recognized >= 5:
            self._loading_succeeded_episode = True
            self._screen_confirmation = None
            self._confirmation_frame_jpeg = b""
            self._discord_status = "已按你的指定识别当前加载画面：敌方阵容 5/5 已更新。"
        elif forced_stream_frame and applied:
            self._discord_status = f"已按你的指定识别当前加载画面：确认敌方 {recognized}/5；请在弹出的英雄列表补全空位。"
        elif forced_stream_frame:
            self._discord_status = f"当前帧只可靠确认 {recognized}/5，为防止覆盖正确阵容已保留原结果；可在画面更清晰时再点一次。"
        elif applied and recognized >= 5:
            self._loading_succeeded_episode = True
            self._screen_confirmation = None
            self._confirmation_frame_jpeg = b""
            self._discord_status = "加载界面阵容识别完成：已读取敌方 5/5。"
        elif applied:
            self._discord_status = f"加载界面已确认敌方 {recognized}/5；正在继续自动补全，并弹出未识别英雄选择。"
        elif rejection == "screen_changed":
            self._discord_status = "识别完成时画面已离开加载界面，已丢弃这次过期阵容结果。"
        elif rejection == "unsafe_enemy_side":
            self._discord_status = "识别到英雄，但敌我上下排判断不可靠，已禁止写入敌方阵容并等待下一帧。"
        else:
            self._discord_status = f"加载界面仅确认 {recognized}/5，未覆盖原阵容，正在自动重试。"
        if applied and recognized >= 5:
            progress_status = "complete"
        elif applied:
            progress_status = "partial"
        else:
            progress_status = "failed" if self._loading_attempts >= 3 else "retrying"
        if recognized == 0 and forced_stream_frame:
            self._discord_status = (
                "已经按你的确认识别了当前加载画面，但这一帧没有可靠读出英雄名（0/5）；"
                "请在自动弹出的完整英雄列表中按位置补全敌方阵容。"
            )
        elif recognized == 0:
            self._discord_status = (
                "已经检测到加载界面，但这一帧的英雄名和头像均未可靠读出（0/5）；"
                "没有写入错误阵容。程序会自动换帧重试，也可点击“重新识别当前画面”。"
            )
        self._roster_recognition = {
            "status": progress_status,
            "source": "loading",
            "recognized": recognized,
            "attempt": self._loading_attempts,
            "message": self._discord_status,
            "can_retry": bool(self._discord_observation.get("frame_jpeg")),
        }
        if applied and recognized >= 5:
            self._clear_roster_confirmation(announce_if_open=True)
        elif applied and self._screen_confirmation is None:
            self._offer_missing_roster_confirmation(recognized)
        if not applied and not forced_stream_frame and self._screen_type == "loading":
            self._offer_loading_confirmation(
                recognized,
                enemy_side_uncertain=rejection == "unsafe_enemy_side",
            )

    def _missing_roster_slots(self) -> list[int]:
        roster = list(self.engine.cooldown_panel.enemy_roster[:5])
        return [
            index for index in range(5)
            if index >= len(roster) or not str(roster[index].get("english") or "")
        ]

    def _clear_roster_confirmation(self, *, announce_if_open: bool = False) -> None:
        was_open = self._roster_confirmation is not None
        self._roster_confirmation = None
        if was_open and announce_if_open:
            self._announce("敌方阵容已经完整识别，不需要再选择英雄")

    def _offer_missing_roster_confirmation(
        self,
        recognized: int,
        *,
        source: str = "loading",
    ) -> None:
        """Keep asking for each unresolved roster slot until all five are known."""
        missing = self._missing_roster_slots()
        if not missing:
            self._clear_roster_confirmation(announce_if_open=True)
            return
        signature = tuple(missing)
        current = self._roster_confirmation
        if current and tuple(current.get("missing_slots") or ()) == signature:
            current["recognized"] = 5 - len(missing)
            return
        evidence_jpeg = bytes(
            self._pending_loading_frame
            or self._confirmation_frame_jpeg
            or self._discord_observation.get("frame_jpeg")
            or b""
        )
        count = len(missing)
        first_slot = missing[0]
        self._roster_confirmation = {
            "id": uuid.uuid4().hex,
            "type": "missing_scoreboard_hero" if source == "scoreboard" else "missing_loading_hero",
            "active_slot": first_slot,
            "missing_slots": missing,
            "recognized": 5 - count,
            "message": (
                f"{'游戏计分板' if source == 'scoreboard' else '加载界面'}还有 {count} 名敌方英雄没有识别出来。"
                f"请先选择阵容第 {first_slot + 1} 位对应的英雄。"
            ),
            "evidence_image": self._data_url(evidence_jpeg, "image/jpeg"),
        }
        self._announce_confirmation(f"请确认第{first_slot + 1}位敌方英雄")

    def _advance_roster_confirmation_after_edit(self) -> None:
        if self._roster_confirmation is None:
            return
        missing = self._missing_roster_slots()
        if not missing:
            self._roster_confirmation = None
            self._announce("敌方阵容已经手动补全")
            return
        self._offer_missing_roster_confirmation(5 - len(missing))

    def _maybe_auto_scoreboard_recognition(self, frame_jpeg: bytes = b"") -> None:
        if self._screen_type != "scoreboard" or self._scoreboard_succeeded_episode or self._manual_roster_lock:
            return
        if frame_jpeg:
            self._pending_scoreboard_frame = frame_jpeg
        if self.engine.live_worker is not None and self.engine.live_worker.isRunning():
            self._stop_auto_monitor()
            return
        if self.engine.worker is not None and self.engine.worker.isRunning():
            return
        now = time.monotonic()
        if self._scoreboard_attempts >= 3 or now - self._last_scoreboard_attempt < 2.0:
            return
        if not self._pending_scoreboard_frame:
            return
        capture_path = Path(self.engine.capture_temp_dir.name) / "discord_scoreboard_capture.jpg"
        try:
            capture_path.write_bytes(self._pending_scoreboard_frame)
        except OSError as exc:
            self._discord_status = f"无法保存 Discord 计分板画面：{exc}"
            return
        self._scoreboard_attempts += 1
        self._last_scoreboard_attempt = now
        self.engine.load_image(str(capture_path))
        # Wild Rift's normal in-game scoreboard always presents the local team
        # on the left and enemy intelligence on the right. Automatic Discord
        # recovery therefore must not inherit a stale manual "left" choice.
        right_index = self.engine.scoreboard_side_combo.findData("right")
        if right_index >= 0 and self.engine.scoreboard_side_combo.currentIndex() != right_index:
            self.engine.scoreboard_side_combo.setCurrentIndex(right_index)
        self.engine.automatic_scoreboard_request = True
        # The five row coordinates are now located cheaply before this point.
        # Let the local visual model inspect only the cropped enemy half when
        # OCR/template matching leaves skin portraits or multilingual names
        # unresolved. The old fast-only path could locate the scoreboard but
        # still return 0/5 forever.
        self.engine.start_scoreboard_recognition(allow_local_ai=True)
        self._discord_status = (
            "检测到游戏计分板，已暂停技能 OCR，正在自动读取右侧敌方五行"
            f"（第 {self._scoreboard_attempts} 次）…"
        )
        self._roster_recognition = {
            "status": "running", "source": "scoreboard", "recognized": 0,
            "attempt": self._scoreboard_attempts, "message": self._discord_status,
            "can_retry": False,
        }

    def _on_auto_scoreboard_result(self, payload: dict[str, Any]) -> None:
        recognized = int(payload.get("recognized_count") or 0)
        applied = bool(payload.get("automatic_applied"))
        rejection = str(payload.get("automatic_rejection") or "")
        if applied and recognized >= 5:
            self._scoreboard_succeeded_episode = True
            self._discord_status = "游戏计分板识别完成：敌方 5/5，阵容和技能槽已更新。"
        elif applied:
            self._discord_status = f"计分板已确认敌方 {recognized}/5，等待下一张清晰画面补全。"
        elif rejection == "incomplete_would_downgrade":
            self._discord_status = (
                f"计分板这次只确认 {recognized}/5；已有完整阵容，因此没有用残缺结果覆盖。"
                "请保持计分板打开等待下一帧，或手动纠正具体英雄。"
            )
        else:
            self._discord_status = f"计分板仅确认 {recognized}/5，未覆盖原阵容，等待下一张清晰画面。"
        self._roster_recognition = {
            "status": "complete" if applied and recognized >= 5 else ("partial" if applied else "retrying"),
            "source": "scoreboard",
            "recognized": recognized,
            "attempt": self._scoreboard_attempts,
            "message": self._discord_status,
            "can_retry": bool(self._discord_observation.get("frame_jpeg")),
        }
        if applied and recognized >= 5:
            self._clear_roster_confirmation(announce_if_open=True)
        elif applied:
            self._offer_missing_roster_confirmation(recognized, source="scoreboard")

    def _on_auto_recognition_error(self, message: str) -> None:
        self._manual_screen_assertion_until = 0.0
        if str(message).startswith("手动截图未识别："):
            self._discord_status = str(message)
            self._roster_recognition.update(
                status="failed", message=self._discord_status,
                can_retry=bool(self._discord_observation.get("frame_jpeg")),
            )
            return
        source = "加载画面" if self._screen_type == "loading" else "计分板"
        self._discord_status = f"自动{source}识别未成功：{message}；将等待下一张清晰画面重试。"
        self._roster_recognition.update(
            status="failed", source="loading" if self._screen_type == "loading" else "scoreboard",
            message=self._discord_status,
            can_retry=bool(self._discord_observation.get("frame_jpeg")),
        )

    def _on_live_monitor_finished(self) -> None:
        self._auto_monitor_owned = False
        if self._screen_type == "loading":
            self._maybe_auto_loading_recognition()
        elif self._screen_type == "scoreboard":
            self._maybe_auto_scoreboard_recognition()
        elif self._screen_type == "game" and not self._manual_region_override and not self._auto_monitor_paused:
            QTimer.singleShot(250, self._ensure_auto_monitor)

    def _on_auto_monitor_error(self, message: str) -> None:
        self._auto_monitor_failure_count += 1
        delay = min(30, 2 ** min(self._auto_monitor_failure_count, 4))
        self._auto_monitor_retry_after = time.monotonic() + delay
        self._discord_status = (
            f"技能监控暂时中断：{message}；将在 {delay} 秒后自动重试。"
        )

    def _add_hero(self, english: str) -> None:
        hero = hero_by_id(english)
        if not hero:
            return
        panel = self.engine.cooldown_panel
        if not panel.dynamic_mode:
            panel.status.setText("截图识别模式已经固定阵容；可点“修改英雄”校正，或先清空阵容再手动添加。")
            return
        if len(panel.enemy_roster) >= 5:
            panel.status.setText("当前阵容已经有 5 名英雄。")
            return
        added = panel._append_dynamic_hero({
            "english": english,
            "chinese": hero_display_name(hero, self.engine.recognition_language),
            "confidence": 1.0,
            "source": "manual",
        })
        if added:
            self._commit_manual_roster(f"已手动添加：{hero_display_name(hero, self.engine.recognition_language)}")

    @staticmethod
    def _capture_roster_runtime(panel) -> dict[str, Any]:
        return {
            "assignments": {key: list(value) for key, value in panel.slot_assignments.items()},
            "deadlines": dict(panel.tracker.deadlines),
            "smite_charges": dict(panel.tracker.smite_charges),
            "smite_queue": {key: list(value) for key, value in panel.tracker.smite_ready_queue.items()},
            "smite_locks": dict(panel.tracker.smite_lock_deadlines),
        }

    @staticmethod
    def _restore_roster_runtime(panel, runtime: dict[str, Any], remap: dict[str, str | None]) -> None:
        """Restore cooldowns after a lineup edit, optionally moving one row to a new hero ID."""
        valid = set(panel.tracker.roster)

        def mapped(hero_id: str) -> str | None:
            return remap.get(hero_id, hero_id)

        for old_id, assignments in runtime["assignments"].items():
            new_id = mapped(str(old_id))
            if new_id in panel.slot_assignments:
                panel.slot_assignments[new_id] = list(assignments)

        restored_deadlines = {}
        for (old_id, spell), deadline in runtime["deadlines"].items():
            new_id = mapped(str(old_id))
            if new_id in valid:
                restored_deadlines[(new_id, spell)] = deadline
        panel.tracker.deadlines = restored_deadlines

        restored_charges = {hero_id: 2 for hero_id in valid}
        restored_queue = {hero_id: [] for hero_id in valid}
        restored_locks = {}
        for old_id, charges in runtime["smite_charges"].items():
            new_id = mapped(str(old_id))
            if new_id in valid:
                restored_charges[new_id] = charges
        for old_id, deadlines in runtime["smite_queue"].items():
            new_id = mapped(str(old_id))
            if new_id in valid:
                restored_queue[new_id] = list(deadlines)
        for old_id, deadline in runtime["smite_locks"].items():
            new_id = mapped(str(old_id))
            if new_id in valid:
                restored_locks[new_id] = deadline
        panel.tracker.smite_charges = restored_charges
        panel.tracker.smite_ready_queue = restored_queue
        panel.tracker.smite_lock_deadlines = restored_locks
        panel.update_countdowns()

    def _persisted_roster_items(self) -> list[dict[str, Any]]:
        panel = self.engine.cooldown_panel
        source = panel.dynamic_roster if panel.dynamic_mode else panel.full_roster
        result = []
        for index, hero in enumerate(source):
            item = dict(hero)
            try:
                item["slot"] = int(item.get("slot", index))
            except (TypeError, ValueError):
                item["slot"] = index
            result.append(item)
        return result

    def _commit_manual_roster(self, message: str) -> None:
        """Persist a correction and stop later automatic frames from undoing it."""
        records = self._persisted_roster_items()
        self.engine.roster_results = [
            {
                "slot": int(item.get("slot", index)),
                "chinese": str(item.get("chinese") or "待修正"),
                "english": str(item.get("english") or ""),
            }
            for index, item in enumerate(records)
        ]
        by_slot = {int(item["slot"]): item for item in self.engine.roster_results}
        for result in getattr(self.engine, "results", []):
            item = by_slot.get(int(getattr(result, "slot", -1)))
            if item is None:
                continue
            result.chinese = item["chinese"]
            result.english = item["english"]
            result.confidence = 1.0 if item["english"] else 0.0
            result.source = "manual" if item["english"] else "manual_removed"
        save_last_roster([
            SimpleNamespace(
                slot=item["slot"], chinese=item["chinese"], english=item["english"]
            )
            for item in self.engine.roster_results
        ])
        known = sum(1 for item in self.engine.roster_results if item["english"])
        self.engine.has_current_roster = known > 0
        self._manual_roster_lock = True
        self._loading_succeeded_episode = True
        self._scoreboard_succeeded_episode = True
        lock_message = f"{message}。本局阵容已按手动结果锁定，自动识别不会覆盖。"
        self.engine.cooldown_panel.status.setText(lock_message)
        self._discord_status = lock_message
        self._roster_recognition = {
            "status": "manual_locked", "source": "manual", "recognized": known,
            "attempt": 0, "message": lock_message,
            "can_retry": bool(self._discord_observation.get("frame_jpeg")),
        }

    def _replace_hero(self, index: int, english: str) -> None:
        hero = hero_by_id(english)
        panel = self.engine.cooldown_panel
        if not hero or index < 0 or index >= len(panel.enemy_roster):
            return
        target = panel.enemy_roster[index]
        old_english = str(target.get("english") or "")
        if old_english == english:
            panel.status.setText("选择的就是当前英雄，阵容没有变化。")
            return
        if any(
            position != index and str(item.get("english") or "") == english
            for position, item in enumerate(panel.enemy_roster)
        ):
            panel.status.setText("这个英雄已经在当前敌方阵容中，不能重复添加。")
            return
        runtime = self._capture_roster_runtime(panel)
        replacement = dict(target)
        replacement.update(english=english, chinese=hero_display_name(hero, self.engine.recognition_language), confidence=1.0, source="manual")
        if panel.dynamic_mode:
            panel.dynamic_roster[index] = replacement
        else:
            slot = int(target.get("slot", index))
            for pos, item in enumerate(panel.full_roster):
                if int(item.get("slot", pos)) == slot:
                    panel.full_roster[pos] = replacement
                    break
        panel._rebuild_rows()
        self._restore_roster_runtime(panel, runtime, {old_english: english} if old_english else {})
        self._commit_manual_roster(f"第 {index + 1} 位已手动修改为 {replacement['chinese']}")
        self._advance_roster_confirmation_after_edit()

    def _remove_hero(self, index: int) -> None:
        panel = self.engine.cooldown_panel
        if index < 0 or index >= len(panel.enemy_roster):
            return
        target = panel.enemy_roster[index]
        old_english = str(target.get("english") or "")
        old_name = str(target.get("chinese") or old_english or "未识别英雄")
        runtime = self._capture_roster_runtime(panel)
        if panel.dynamic_mode:
            panel.dynamic_roster.pop(index)
            for position, item in enumerate(panel.dynamic_roster):
                item["slot"] = position
        else:
            slot = int(target.get("slot", index))
            blank = {
                "slot": slot,
                "chinese": "待修正",
                "english": "",
                "confidence": 0.0,
                "source": "manual_removed",
            }
            for position, item in enumerate(panel.full_roster):
                if int(item.get("slot", position)) == slot:
                    panel.full_roster[position] = blank
                    break
        panel._rebuild_rows()
        self._restore_roster_runtime(panel, runtime, {old_english: None} if old_english else {})
        self._commit_manual_roster(f"已移除第 {index + 1} 位的错误英雄 {old_name}，该位置等待重新指定")
        self._advance_roster_confirmation_after_edit()

    def _spell_action(self, value: dict) -> None:
        panel = self.engine.cooldown_panel
        english = str(value.get("hero_id", ""))
        slot = int(value.get("slot", 0))
        action = str(value.get("action", "assign"))
        spell = str(value.get("spell", ""))
        if english not in panel.slot_assignments or slot not in (0, 1):
            return
        current = panel.slot_assignments[english][slot]
        if action == "assign" and spell in SPELL_DATA:
            panel.assign_spell(english, slot, spell)
        elif action == "restart" and current:
            panel._manual_restart(english, current)
        elif action == "ready" and current:
            panel._manual_ready(english, current)
        elif action == "clear":
            panel.clear_slot(english, slot)

    def _clear_pending_reviews(self, reason: str) -> None:
        reviews, self._pending = self._pending, []
        for review in reviews:
            self.voice.complete_confirmation_async(
                str(review.get("id") or ""),
                f"ℹ️ {reason}",
            )

    def _dispatch_discord_review(self, review: dict[str, Any]) -> None:
        if not review.get("review_announced"):
            return
        if not self.voice.config.confirmations_enabled:
            review["discord_delivery"] = "disabled"
            return
        delivery = str(review.get("discord_delivery") or "new")
        if delivery in {"sending", "sent"}:
            return
        now = time.monotonic()
        if now - float(review.get("discord_last_attempt") or 0.0) < 10.0:
            return
        review["discord_last_attempt"] = now
        candidates = []
        for english, roster_item in self.engine.cooldown_panel.tracker.roster.items():
            hero = hero_by_id(english)
            if not hero:
                continue
            candidates.append({
                "id": english,
                "name": str(
                    roster_item.get("chinese")
                    or hero_display_name(hero, self.engine.recognition_language)
                ),
            })
        event = review.get("event", {})
        suggested_english = str(event.get("suggested_english") or "")
        suggested = hero_by_id(suggested_english)
        if suggested and suggested_english not in {item["id"] for item in candidates}:
            candidates.insert(0, {
                "id": suggested_english,
                "name": f"疑似 {hero_display_name(suggested, self.engine.recognition_language)}",
            })
        hero_catalog = []
        for hero in champions():
            hero_catalog.append({
                "id": str(hero.get("english") or ""),
                "name": hero_display_name(hero, self.engine.recognition_language),
                "aliases": [
                    str(value) for value in (
                        hero.get("english"), hero.get("english_name"),
                        hero.get("chinese"), hero.get("cn_chinese"),
                        hero.get("traditional_chinese"), hero.get("japanese"),
                        *(hero.get("aliases") or ()),
                    ) if value
                ],
            })
        accepted = self.voice.request_confirmation_async({
            "id": str(review.get("id") or ""),
            "spell": str(event.get("spell") or "召唤师技能"),
            "ocr_text": str(event.get("raw") or ""),
            "detected_at": str(review.get("detected_at") or ""),
            "evidence_jpeg": bytes(review.get("evidence_jpeg") or b""),
            "candidates": candidates,
            "hero_catalog": hero_catalog,
        })
        review["discord_delivery"] = "sending" if accepted else "waiting"
        review["discord_error"] = "" if accepted else self.voice.confirmation_last_error

    def _promote_pending_reviews(self) -> None:
        """Expose only events that stayed unresolved throughout the grace window."""
        now = time.monotonic()
        for review in self._pending:
            if review.get("review_announced"):
                continue
            if now < float(review.get("notify_after") or 0.0):
                continue
            review["review_announced"] = True
            self._last_event = dict(review.get("event") or {})
            self._dispatch_discord_review(review)
            spell = str((review.get("event") or {}).get("spell") or "召唤师技能")
            self.engine.cooldown_panel.status.setText(
                f"已经读到“{spell}”，等待后续帧后仍未确认英雄；请在本地或 Discord 选择。"
            )
            self._announce_confirmation(f"请确认{spell}属于哪个英雄")

    def _on_discord_review_event(self, payload: dict[str, Any]) -> None:
        review_id = str(payload.get("id") or "")
        kind = str(payload.get("kind") or "")
        review = next((item for item in self._pending if item.get("id") == review_id), None)
        if kind == "posted":
            if review:
                review["discord_delivery"] = "sent"
                review["discord_error"] = ""
            return
        if kind == "failed":
            if review:
                review["discord_delivery"] = "failed"
                review["discord_error"] = str(payload.get("error") or "发送失败")
            return
        if kind != "action":
            return
        actor = str(payload.get("actor") or "Discord 频道成员")
        accepted = self._review_action({
            "id": review_id,
            "action": str(payload.get("action") or "ignore"),
            "hero_id": str(payload.get("hero_id") or ""),
            "resolved_by": f"Discord 用户 {actor}",
            "discord_interaction": True,
        })
        result = payload.get("_ack_result")
        if isinstance(result, dict):
            result["accepted"] = accepted
        acknowledgement = payload.get("_ack_event")
        if acknowledgement is not None and hasattr(acknowledgement, "set"):
            acknowledgement.set()

    def _review_action(self, value: dict) -> bool:
        review_id = str(value.get("id", ""))
        action = str(value.get("action", "later"))
        resolved_by = str(value.get("resolved_by") or "本地软件")
        discord_interaction = bool(value.get("discord_interaction"))
        review = next((x for x in self._pending if x["id"] == review_id), None)
        if not review:
            return False
        if action == "later":
            self._pending.append(self._pending.pop(self._pending.index(review)))
            return True
        if action == "ignore":
            self._pending.remove(review)
            if not discord_interaction:
                self.voice.complete_confirmation_async(
                    review_id,
                    f"🚫 {resolved_by} 已标记：不是敌方 / 忽略",
                )
            return True
        if action != "confirm":
            return False
        english = str(value.get("hero_id", ""))
        if not hero_by_id(english):
            return False
        event = dict(review["event"])
        event["english"] = english
        event["hero"] = hero_display_name(hero_by_id(english), self.engine.recognition_language)
        event["enemy_red"] = True
        panel = self.engine.cooldown_panel
        if not panel.tracker.contains(english):
            if panel.dynamic_mode:
                panel._append_dynamic_hero({
                    "english": english,
                    "chinese": event["hero"],
                    "source": "manual_review",
                    "confidence": 1.0,
                })
            else:
                unknown_index = next((
                    index for index, hero in enumerate(panel.enemy_roster)
                    if not hero.get("english")
                ), None)
                if unknown_index is not None:
                    self._replace_hero(unknown_index, english)
        if not panel.tracker.contains(english):
            panel.status.setText(
                "当前固定阵容已经有五名英雄；请先修改阵容中的错误英雄，再确认这条提示。"
            )
            return False
        self._pending.remove(review)
        panel.handle_event(event)
        spell = str(event.get("spell", ""))
        if spell and spell != "惩戒" and panel.tracker.contains(english):
            duration = int(SPELL_DATA[spell].get("base_cooldown_seconds", 0))
            panel.tracker.deadlines[(english, spell)] = float(review["detected_mono"]) + duration
        hero_name = str(event.get("hero") or english)
        self._last_event = dict(event)
        if not discord_interaction:
            self.voice.complete_confirmation_async(
                review_id,
                f"✅ {resolved_by} 已确认：{hero_name}—{spell}",
            )
        self._announce(f"{hero_name}的{spell}已确认并开始计时")
        return True

    def _save_voice(self, value: dict) -> None:
        old = self.voice.config
        token = str(value.get("bot_token", "")).strip() or old.bot_token
        voice_channel_id = str(value.get("voice_channel_id", "")).strip()
        if voice_channel_id and not voice_channel_id.isdigit():
            QMessageBox.warning(self, "Discord 语音", "直播与语音频道 ID 必须是数字。")
            return
        config = DiscordVoiceConfig(
            bot_token=token,
            voice_channel_id=voice_channel_id,
            voice=str(value.get("voice", "zh-CN-XiaoxiaoNeural")).strip() or "zh-CN-XiaoxiaoNeural",
            enabled=bool(value.get("enabled", False)),
            local_enabled=bool(value.get("local_enabled", False)),
            confirmations_enabled=bool(value.get("confirmations_enabled", True)),
        )
        self.voice.save_config(config)
        selected = self.discord_channels.selected
        if selected is not None and config.voice_channel_id != selected.voice_channel_id:
            try:
                self.discord_channels.upsert({
                    "id": selected.id,
                    "name": selected.name,
                    "guild_id": selected.guild_id,
                    "stream_channel_id": selected.stream_channel_id,
                    "voice_channel_id": config.voice_channel_id,
                    "confirmation_channel_id": selected.confirmation_channel_id,
                    "title_hint": selected.title_hint,
                })
            except ValueError:
                pass
        self._apply_selected_voice_channel()
        stream_running = bool(self._discord_worker and self._discord_worker.isRunning())
        if config.enabled and stream_running:
            voice_status = self._auto_connect_saved_voice()
            self._discord_status = f"{self._discord_status}；{voice_status}"
        elif old.enabled and not config.enabled:
            self.voice.disconnect_async()

    def _on_frame(self, payload: bytes) -> None:
        self._last_frame = bytes(payload)
        self._auto_monitor_failure_count = 0
        self._auto_monitor_retry_after = 0.0

    def _on_ocr(self, observation: dict) -> None:
        # This observation comes from the small in-game skill-notification ROI,
        # not from the complete Discord frame. Champion select exposes ally and
        # enemy names in the same left/right bands, so using two names from this
        # crop to force a loading transition repeatedly misclassified the live
        # draft screen. Full-frame Discord classification is the sole owner of
        # screen-state transitions; this callback only retains debug evidence.
        self._last_ocr = dict(observation)

    def _on_spell_event(self, event: dict) -> None:
        clean_event = dict(event)
        evidence_jpeg = clean_event.pop("evidence_jpeg", b"")
        now = time.monotonic()
        self._recent_resolved_events = [
            item for item in self._recent_resolved_events
            if now - float(item.get("detected_mono", 0.0)) <= RESOLVED_EVENT_MEMORY_SECONDS
        ]
        english = str(clean_event.get("english") or "").strip()
        if english:
            # One persistent notification may first be fuzzy and then clear,
            # or the other way around. Remove any unresolved copy once this
            # version has identified the hero, including a copy that turns out
            # to belong to an ally.
            automatically_resolved = [
                item for item in self._pending
                if (
                    now - float(item.get("detected_mono", 0.0)) <= SPELL_NOTIFICATION_MERGE_SECONDS and
                    self._same_spell_notification(item.get("event", {}), clean_event)
                )
            ]
            if automatically_resolved:
                resolved_ids = {item["id"] for item in automatically_resolved}
                self._pending = [
                    item for item in self._pending if item["id"] not in resolved_ids
                ]
                auto_name = str(clean_event.get("hero") or english)
                auto_spell = str(clean_event.get("spell") or "召唤师技能")
            # The cooldown panel has already applied the event before it reaches
            # this bridge. If the recognized champion is not in that enemy
            # tracker, it is an ally/noise event: do not show it as the latest
            # enemy event and do not ask the operator to do anything with it.
            is_enemy = (
                clean_event.get("enemy_red") is not False
                and self.engine.cooldown_panel.tracker.contains(english)
            )
            if automatically_resolved:
                was_announced = any(item.get("review_announced") for item in automatically_resolved)
                message = (
                    f"✅ 程序随后已自动读清：{auto_name}—{auto_spell}"
                    if is_enemy else
                    "ℹ️ 程序随后确认这不是当前敌方事件，无需处理"
                )
                for item in automatically_resolved:
                    if item.get("review_announced"):
                        self.voice.complete_confirmation_async(str(item["id"]), message)
                if was_announced:
                    if is_enemy:
                        self._announce(f"已自动识别为{auto_name}，无需确认")
                    else:
                        self._announce("后续确认不是当前敌方事件，无需处理")
            if not is_enemy:
                return
            self._last_event = clean_event
            self._recent_resolved_events.append({
                "event": clean_event,
                "detected_mono": now,
            })
            if clean_event.get("timer_started"):
                hero_name = str(clean_event.get("hero") or clean_event.get("english"))
                spell_name = str(clean_event.get("spell") or "召唤师技能")
                self._announce(f"{hero_name}的{spell_name}开始计时")
            return
        if not spell_event_needs_manual_review(clean_event):
            # Unknown ally-colored or colorless notifications must never enter
            # the enemy confirmation queue. The Paddle backend supplies this
            # flag from the actual pixels, rather than guessing from OCR text.
            return
        if any(
            now - float(item.get("detected_mono", 0.0)) <= SPELL_NOTIFICATION_MERGE_SECONDS and
            self._same_spell_notification(item.get("event", {}), clean_event)
            for item in self._recent_resolved_events
        ):
            # The hero was already resolved and timed from a clearer scan of
            # this same on-screen notification. Do not ask for it again.
            return
        raw = str(clean_event.get("raw", ""))
        duplicate = next((
            item for item in self._pending
            if now - float(item.get("detected_mono", 0.0)) <= SPELL_NOTIFICATION_MERGE_SECONDS and
            self._same_spell_notification(item.get("event", {}), clean_event)
        ), None)
        if duplicate:
            return
        review = {
            "id": uuid.uuid4().hex,
            "event": clean_event,
            "detected_at": clean_event.get("detected_at") or datetime.now().isoformat(timespec="seconds"),
            "detected_mono": time.monotonic(),
            "evidence_image": self._data_url(bytes(evidence_jpeg) if evidence_jpeg else self._last_frame, "image/jpeg"),
            "evidence_jpeg": bytes(evidence_jpeg) if evidence_jpeg else bytes(self._last_frame),
            "discord_delivery": "new",
            "discord_last_attempt": 0.0,
            "discord_error": "",
            "review_announced": False,
            "notify_after": now + SPELL_REVIEW_GRACE_SECONDS,
        }
        self._pending.append(review)
        spell = str(clean_event.get("spell") or "召唤师技能")
        self.engine.cooldown_panel.status.setText(
            f"已读到“{spell}”，正在等待后续清晰帧自动确认英雄…"
        )

    @staticmethod
    def _same_spell_notification(first: dict[str, Any], second: dict[str, Any]) -> bool:
        if str(first.get("spell") or "") != str(second.get("spell") or ""):
            return False
        try:
            first_y = float(first.get("line_y"))
            second_y = float(second.get("line_y"))
        except (TypeError, ValueError):
            first_y = second_y = -10_000.0
        def normalized(value: Any) -> str:
            return "".join(
                character for character in str(value or "").lower()
                if character.isalnum() or "\u4e00" <= character <= "\u9fff"
            )

        def target_fragment(event: dict[str, Any]) -> str:
            raw = str(event.get("raw") or "")
            closing = max(raw.rfind("）"), raw.rfind(")"))
            if closing >= 0:
                raw = raw[closing + 1:]
            compact = normalized(raw)
            spell = normalized(event.get("spell"))
            if spell and spell in compact:
                compact = compact.rsplit(spell, 1)[0]
            return compact

        first_target = target_fragment(first)
        second_target = target_fragment(second)
        vertical_distance = (
            abs(first_y - second_y)
            if first_y > -9_000 and second_y > -9_000 else
            None
        )

        # Adjacent notification rows are only about 18–22 px apart.  The old
        # 32 px shortcut merged two simultaneous Flash pings and could leave
        # the wrong confirmation card alive.  A very close row is safe; larger
        # movement requires matching target text.
        if vertical_distance is not None and vertical_distance <= 10.0:
            return True
        if first_target and second_target:
            shorter, longer = sorted((first_target, second_target), key=len)
            target_matches = (
                shorter in longer
                or SequenceMatcher(None, first_target, second_target).ratio() >= 0.50
            )
            if target_matches and (vertical_distance is None or vertical_distance <= 64.0):
                return True

        left = normalized(first.get("raw"))
        right = normalized(second.get("raw"))
        shorter, longer = sorted((left, right), key=len)
        return (
            len(shorter) >= 2
            and shorter in longer
            and (vertical_distance is None or vertical_distance <= 64.0)
        )

    @staticmethod
    def _data_url(payload: bytes, mime: str) -> str:
        return f"data:{mime};base64,{base64.b64encode(payload).decode()}" if payload else ""

    def _asset(self, category: str, filename: str) -> str:
        path = ROOT / "assets" / category / filename
        return f"{self.origin}/assets/{category}/{filename}" if path.is_file() else ""

    def _hero_catalog(self) -> list[dict[str, str]]:
        result = []
        for hero in champions():
            english = str(hero.get("english", ""))
            result.append({
                "id": english,
                "name": hero_display_name(hero, self.engine.recognition_language),
                "icon_url": self._asset("champion_icons", f"{english}.jpg"),
            })
        return result

    def _team(self) -> list[dict[str, Any]]:
        panel = self.engine.cooldown_panel
        now_mono, now_ms = time.monotonic(), int(time.time() * 1000)
        team = []
        results_by_id = {getattr(x, "english", ""): x for x in getattr(self.engine, "results", [])}
        for index, hero in enumerate(panel.enemy_roster[:5]):
            english = str(hero.get("english", ""))
            result = results_by_id.get(english)
            assignments = panel.slot_assignments.get(english, [None, None])
            spells: list[dict[str, Any] | None] = []
            for slot, spell in enumerate(assignments):
                if not spell:
                    spells.append(None)
                    continue
                remaining = panel.tracker.remaining_seconds(english, spell, now=now_mono)
                icon = spell_icon_path(spell)
                spells.append({
                    "name": spell,
                    "slot": slot,
                    "remaining_seconds": remaining,
                    "ready_at_ms": now_ms + remaining * 1000 if remaining else 0,
                    "icon_url": self._asset("summoner_spells", icon.name) if icon else "",
                })
            team.append({
                "slot": index,
                "hero": {
                    "id": english,
                    "name": str(hero.get("chinese") or english or "未识别"),
                    "icon_url": self._asset("champion_icons", f"{english}.jpg"),
                    "confidence": float(hero.get("confidence", getattr(result, "confidence", 0.0)) or 0.0),
                    "source": str(hero.get("source", getattr(result, "source", "识别结果")) or "识别结果"),
                },
                "spells": spells,
            })
        return team

    def _review_payloads(self, team: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates = [x["hero"] for x in team if x["hero"]["id"]]
        visible_reviews = [review for review in self._pending if review.get("review_announced")]
        result = []
        for index, review in enumerate(visible_reviews):
            event = review["event"]
            elapsed = max(0, int(time.monotonic() - float(review["detected_mono"])))
            base = int(SPELL_DATA.get(str(event.get("spell", "")), {}).get("base_cooldown_seconds", 0))
            suggested_english = str(event.get("suggested_english") or "")
            suggested = hero_by_id(suggested_english)
            suggested_payload = None
            if suggested:
                suggested_payload = {
                    "id": suggested_english,
                    "name": hero_display_name(suggested, self.engine.recognition_language),
                    "confidence": float(event.get("confidence", 0.0)),
                    "icon_url": self._asset("champion_icons", f"{suggested_english}.jpg"),
                }
            result.append({
                "id": review["id"], "queue_index": index + 1, "queue_total": len(visible_reviews),
                "spell": str(event.get("spell", "未知技能")), "confidence": float(event.get("confidence", 0.0)),
                "source": str(event.get("source", "paddleocr")), "ocr_text": str(event.get("raw", "")),
                "detected_at": review["detected_at"], "elapsed": elapsed, "remaining": max(0, base - elapsed),
                "evidence_image": review["evidence_image"], "candidates": candidates,
                "suggested": suggested_payload,
                "discord_delivery": str(review.get("discord_delivery") or "disabled"),
                "discord_error": str(review.get("discord_error") or ""),
            })
        return result

    def snapshot(self) -> dict[str, Any]:
        team = self._team()
        panel = self.engine.cooldown_panel
        monitoring = bool(self.engine.live_worker and self.engine.live_worker.isRunning())
        stream_running = bool(self._discord_worker and self._discord_worker.isRunning())
        if time.monotonic() < self._manual_screen_assertion_until:
            effective_screen_type = "loading"
            effective_screen_confidence = 1.0
        else:
            effective_screen_type = "game" if monitoring and self._manual_region_override else self._screen_type
            effective_screen_confidence = 0.0 if effective_screen_type != self._screen_type else self._screen_confidence
        voice_status = (
            "语音已连接" if self.voice.connected else
            "Bot 已连接" if self.voice.client_ready else
            "连接中" if self.voice.connecting else "未连接"
        )
        profiles = [{
            "id": profile.id,
            "name": profile.name,
            "guild_id": profile.guild_id,
            "channel_id": profile.channel_id,
            "stream_channel_id": profile.stream_channel_id,
            "voice_channel_id": profile.voice_channel_id,
            "confirmation_channel_id": profile.confirmation_channel_id,
            "title_hint": profile.title_hint,
        } for profile in self.discord_channels.profiles]
        learned_stage = self._discord_observation.get("learned_stage")
        if not isinstance(learned_stage, dict):
            learned_stage = {}
        inbox_count = len(list(self._stage_sample_collector.inbox_dir.glob("*.jpg")))
        return {
            "enemy_team": team,
            "heroes": self._hero_catalog(),
            "spell_catalog": [{"name": name, "mode": data.get("mode", "standard")} for name, data in SPELL_DATA.items()],
            "roster_recognition": dict(self._roster_recognition),
            "manual_roster_lock": self._manual_roster_lock,
            "pending_reviews": self._review_payloads(team),
            "screen_confirmation": self._screen_confirmation,
            "roster_confirmation": self._roster_confirmation,
            "monitoring": monitoring,
            "monitor_status": self.engine.monitor_status.text() if monitoring else self._discord_status,
            "screen_type": effective_screen_type,
            "screen_label": SCREEN_LABELS.get(effective_screen_type, SCREEN_LABELS["unknown"]),
            "screen_confidence": effective_screen_confidence,
            "match_phase": self._match_sequence.phase,
            "stage_model": {
                **learned_stage,
                "vetoed_loading": bool(
                    self._discord_observation.get("learned_loading_veto")
                ),
                "inbox_count": inbox_count,
                "training": bool(
                    self._stage_training_process is not None
                    and self._stage_training_process.poll() is None
                ),
            },
            "notice": panel.status.text(),
            "last_event": self._last_event,
            "last_text": self.engine.last_ocr_text.text().replace("最近一次读到的文字：", ""),
            "ocr_text": str(self._last_ocr.get("raw") or "暂无 OCR 记录"),
            "ocr_log": self.engine.ocr_output.toPlainText(),
            "preview_image": self._data_url(self._last_frame, "image/jpeg"),
            "language": self.engine.recognition_language,
            "scoreboard_side": self.engine.scoreboard_enemy_side,
            "busy": bool(self.engine.worker and self.engine.worker.isRunning()),
            "can_add_hero": panel.dynamic_mode and len(team) < 5,
            "voice": {
                "enabled": self.voice.config.enabled, "local_enabled": self.voice.config.local_enabled,
                "confirmations_enabled": self.voice.config.confirmations_enabled,
                "voice_channel_id": self.voice.config.voice_channel_id, "voice": self.voice.config.voice,
                "has_token": bool(self.voice.config.bot_token), "status": voice_status, "error": self.voice.last_error,
                "confirmation_status": (
                    "已连接" if self.voice.client_ready and self.voice.confirmation_channel_id.isdigit() else
                    "连接中" if self.voice.connecting else
                    self.voice.confirmation_last_error or "未连接"
                ),
            },
            "discord_stream": {
                "running": stream_running,
                "connected": bool(self._discord_observation.get("connected")),
                "status": self._discord_status,
                "window_title": str(self._discord_observation.get("window_title") or ""),
                "capture_source": str(self._discord_observation.get("capture_source") or ""),
                "device_type": str(self._discord_observation.get("stream_device_type") or ""),
                "device_label": str(self._discord_observation.get("stream_device_label") or ""),
                "device_confirmed": bool(self._discord_observation.get("stream_device_confirmed")),
                "content_width": self._discord_observation.get("stream_content_width"),
                "content_height": self._discord_observation.get("stream_content_height"),
                "content_resolution": str(self._discord_observation.get("stream_content_resolution") or ""),
                "device_aspect": self._discord_observation.get("stream_device_aspect"),
                "device_confidence": self._discord_observation.get("stream_device_confidence"),
                "coordinate_profile": str(self._discord_observation.get("stream_coordinate_profile") or ""),
                "coordinate_label": str(self._discord_observation.get("stream_coordinate_label") or ""),
                "coordinate_confirmed": bool(self._discord_observation.get("stream_coordinate_confirmed")),
                "viewport_mode": str(self._discord_observation.get("stream_viewport_mode") or ""),
                "has_current_frame": bool(self._discord_observation.get("frame_jpeg")),
                "viewport_box": list(self._discord_observation.get("viewport_box") or []),
                "chat_box": list(self._discord_observation.get("chat_box") or []),
                "effective_monitor_box": list(self.engine.monitor_box or []),
                "manual_override": self._manual_region_override,
                "selected_profile_id": self.discord_channels.selected_profile_id,
                "profiles": profiles,
            },
        }

    def _announce(self, text: str) -> None:
        if self.voice.config.local_enabled:
            self._speak_local(text)
        self.voice.speak_async(text)

    def _announce_confirmation(self, text: str) -> None:
        """Always make an operator-required confirmation audible somewhere.

        Normal event announcements follow the user's local/Discord switches.
        Confirmation prompts are different: missing one leaves the workflow
        blocked while the operator is watching the stream. Prefer the Discord
        voice channel when it is connected, otherwise fall back to this PC even
        when local event announcements are disabled.
        """
        discord_audible = bool(self.voice.config.enabled and self.voice.connected)
        if self.voice.config.local_enabled or not discord_audible:
            self._speak_local(text)
        if discord_audible:
            self.voice.speak_async(text)

    def _speak_local(self, text: str) -> None:
        if self.local_tts is None:
            self.local_tts = QTextToSpeech(self)
        self.local_tts.say(text)

    def _check_voice_milestones(self, team: list[dict[str, Any]]) -> None:
        panel = self.engine.cooldown_panel
        current: dict[tuple[str, str], int] = {}
        for member in team:
            hero = member["hero"]
            english, name = hero["id"], hero["name"]
            for spell in member["spells"]:
                if not spell:
                    continue
                key = (english, spell["name"])
                remaining = int(spell["remaining_seconds"])
                current[key] = remaining
                previous = self._previous_remaining.get(key, 0)
                deadline = int(panel.tracker.deadline(english, spell["name"]) or 0)
                if remaining and remaining <= 30 and (previous > 30 or previous == 0):
                    mark = (english, spell["name"], deadline, "30")
                    if mark not in self._voice_marks:
                        self._voice_marks.add(mark); self._announce(f"{name}的{spell['name']}还剩三十秒")
                if previous > 0 and remaining == 0:
                    mark = (english, spell["name"], deadline, "ready")
                    if mark not in self._voice_marks:
                        self._voice_marks.add(mark); self._announce(f"{name}的{spell['name']}好了")
        for key, previous in self._previous_remaining.items():
            if key not in current and previous > 0:
                english, spell = key
                name = str(panel.tracker.roster.get(english, {}).get("chinese") or english)
                self._announce(f"{name}的{spell}好了")
        self._previous_remaining = current

    def _tick(self) -> None:
        self._maintain_discord_voice()
        self._promote_pending_reviews()
        for review in list(self._pending):
            self._dispatch_discord_review(review)
        state = self.snapshot()
        self._check_voice_milestones(state["enemy_team"])
        encoded = json.dumps(state, ensure_ascii=False, sort_keys=True)
        if encoded != self._last_state:
            self._last_state = encoded
            if hasattr(self, "bridge"):
                self.bridge.stateChanged.emit(json.dumps(state, ensure_ascii=False))

    def closeEvent(self, event) -> None:  # noqa: N802
        self.publisher.stop()
        self._stop_discord_stream(stop_monitor=True)
        if any(worker.isRunning() for worker in self._retired_discord_workers):
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        self.voice.disconnect_async()
        self.engine.close()
        if self._server:
            self._server.shutdown(); self._server.server_close()
        PADDLE_CLIENT.close()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Wild Rift 敌方技能监控")
    instance_server: QLocalServer | None = None
    instance_mutex: int | None = None
    instance_guard_enabled = not (
        os.environ.get("WR_LOCAL_SELF_TEST") == "1"
        or os.environ.get("WR_LOCAL_SMOKE_TEST") == "1"
    )
    if instance_guard_enabled:
        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
            kernel32.CreateMutexW.restype = ctypes.c_void_p
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_bool
            instance_mutex = kernel32.CreateMutexW(None, False, SINGLE_INSTANCE_MUTEX)
            mutex_error = kernel32.GetLastError()
            if not instance_mutex:
                QMessageBox.critical(None, "启动失败", "无法建立程序单实例锁。")
                return 1
            if mutex_error == 183:  # ERROR_ALREADY_EXISTS
                # The mutex is the authoritative, race-free guard. The local
                # socket is only a best-effort request to raise the first UI.
                existing = QLocalSocket()
                existing.connectToServer(SINGLE_INSTANCE_NAME)
                if existing.waitForConnected(1200):
                    existing.write(b"activate")
                    existing.waitForBytesWritten(350)
                    existing.disconnectFromServer()
                kernel32.CloseHandle(instance_mutex)
                return 0

            instance_server = QLocalServer(app)
            if not instance_server.listen(SINGLE_INSTANCE_NAME):
                # The mutex proves there is no live first instance, so a
                # leftover socket name is safe to remove here.
                QLocalServer.removeServer(SINGLE_INSTANCE_NAME)
                if not instance_server.listen(SINGLE_INSTANCE_NAME):
                    kernel32.CloseHandle(instance_mutex)
                    QMessageBox.critical(None, "启动失败", "无法建立程序单实例通道。")
                    return 1
        else:
            instance_server = QLocalServer(app)
            if instance_server.listen(SINGLE_INSTANCE_NAME):
                pass
            else:
                existing = QLocalSocket()
                existing.connectToServer(SINGLE_INSTANCE_NAME)
                if existing.waitForConnected(1200):
                    existing.write(b"activate")
                    existing.waitForBytesWritten(350)
                    existing.disconnectFromServer()
                    return 0
                QLocalServer.removeServer(SINGLE_INSTANCE_NAME)
                if not instance_server.listen(SINGLE_INSTANCE_NAME):
                    QMessageBox.critical(None, "启动失败", "无法建立程序单实例通道。")
                    return 1
    try:
        window = LocalTimerWindow()
    except Exception as exc:
        if instance_mutex:
            ctypes.windll.kernel32.CloseHandle(instance_mutex)
        QMessageBox.critical(None, "新版界面启动失败", str(exc))
        return 1

    if instance_server is not None:
        def activate_existing_window() -> None:
            while instance_server.hasPendingConnections():
                connection = instance_server.nextPendingConnection()
                connection.waitForReadyRead(50)
                connection.readAll()
                connection.disconnectFromServer()
            window.showNormal()
            window.raise_()
            window.activateWindow()

        instance_server.newConnection.connect(activate_existing_window)
    window.show()
    if instance_server is not None and instance_server.hasPendingConnections():
        QTimer.singleShot(0, activate_existing_window)
    if os.environ.get("WR_LOCAL_SELF_TEST") == "1":
        roster_path = ROOT / "last_roster.json"
        roster_existed = roster_path.is_file()
        roster_backup = roster_path.read_bytes() if roster_existed else b""

        def run_self_test() -> None:
            try:
                window.run_command("clear")
                window.run_command("add_hero", "Jhin")
                state = window.snapshot()
                assert len(state["enemy_team"]) == 1
                assert state["enemy_team"][0]["hero"]["id"] == "Jhin"
                window.run_command("spell", json.dumps({"hero_id": "Jhin", "slot": 1, "action": "assign", "spell": "闪现"}, ensure_ascii=False))
                window.run_command("spell", json.dumps({"hero_id": "Jhin", "slot": 1, "action": "restart"}, ensure_ascii=False))
                state = window.snapshot()
                assert state["enemy_team"][0]["spells"][1]["remaining_seconds"] > 0
                assert not window.engine.isVisible()
                assert not window.engine.cooldown_panel.isVisible()
                full_evidence = b"full-resolution-evidence"
                announcements: list[str] = []
                window._announce = announcements.append
                # Confirmation prompts use their own always-audible path; capture
                # it too so the self-test neither misses it nor speaks aloud.
                window._announce_confirmation = announcements.append
                window._on_spell_event({"hero": "戏命师", "english": "Jhin", "spell": "闪现", "timer_started": True})
                # Ally-colored unresolved lines are ignored completely.
                window._on_spell_event({"hero": "", "english": "", "spell": "闪现", "raw": "队友—闪现", "confidence": .91, "source": "self_test", "enemy_red": False, "evidence_jpeg": full_evidence})
                assert not window.snapshot()["pending_reviews"]
                assert announcements == ["戏命师的闪现开始计时"]
                # Only an unresolved red enemy line is allowed to ask the user.
                window._on_spell_event({"hero": "", "english": "", "spell": "闪现", "raw": "未知敌方英雄—闪现", "confidence": .91, "source": "self_test", "enemy_red": True, "evidence_jpeg": full_evidence})
                assert not window.snapshot()["pending_reviews"]
                assert announcements == ["戏命师的闪现开始计时"]
                window._pending[0]["notify_after"] = 0.0
                window._promote_pending_reviews()
                review = window.snapshot()["pending_reviews"][0]
                assert review["evidence_image"].endswith(base64.b64encode(full_evidence).decode())
                assert announcements == [
                    "戏命师的闪现开始计时",
                    "请确认闪现属于哪个英雄",
                ]
                key = ("Jhin", "闪现")
                window._previous_remaining = {key: 31}
                milestone_team = [{
                    "hero": {"id": "Jhin", "name": "戏命师"},
                    "spells": [{"name": "闪现", "remaining_seconds": 30}],
                }]
                window._check_voice_milestones(milestone_team)
                milestone_team[0]["spells"][0]["remaining_seconds"] = 0
                window._check_voice_milestones(milestone_team)
                assert announcements[-2:] == ["戏命师的闪现还剩三十秒", "戏命师的闪现好了"]
                json.dumps(window.snapshot(), ensure_ascii=False)
                window.run_command("review", json.dumps({"id": review["id"], "action": "confirm", "hero_id": "Jhin"}, ensure_ascii=False))
                assert not window.snapshot()["pending_reviews"]
                print("LOCAL_SELF_TEST=OK")
            finally:
                if roster_existed:
                    roster_path.write_bytes(roster_backup)
                else:
                    roster_path.unlink(missing_ok=True)
                window.close()
                app.quit()
        QTimer.singleShot(1000, run_self_test)
    if os.environ.get("WR_LOCAL_SMOKE_TEST") == "1":
        print(f"LOCAL_UI_URL={window.local_url.toString()}")
        def finish_smoke() -> None:
            screenshot = os.environ.get("WR_LOCAL_SCREENSHOT", "").strip()
            if screenshot:
                window.grab().save(screenshot, "PNG")
                app.quit()
                return
            if os.environ.get("WR_LOCAL_BRIDGE_TEST") == "1":
                def verify_bridge(_value=None) -> None:
                    def verify() -> None:
                        assert any(item["hero"]["id"] == "Jhin" for item in window.snapshot()["enemy_team"])
                        print("LOCAL_BRIDGE_TEST=OK", flush=True)
                        app.quit()
                    QTimer.singleShot(400, verify)
                window.web.page().runJavaScript("cmd('add_hero','Jhin')", verify_bridge)
                return
            window.web.page().runJavaScript(
                "typeof cmd + '|' + document.querySelectorAll('.hero').length + '|' + document.body.innerText.slice(0,24)",
                lambda value: (print(f"LOCAL_UI_JS={value!r}", flush=True), app.quit()),
            )
            QTimer.singleShot(1500, app.quit)
        QTimer.singleShot(3000, finish_smoke)
    exit_code = app.exec()
    if instance_mutex:
        ctypes.windll.kernel32.CloseHandle(instance_mutex)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
