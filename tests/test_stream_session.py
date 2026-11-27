from __future__ import annotations

import importlib.util
import gc
import io
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import QApplication, QMainWindow

import app as ENGINE_MODULE
from match_lifecycle import DraftResetGate, MatchSequenceGate


PATH = Path(__file__).resolve().parents[1] / "启动新版闪现计时器.py"
SPEC = importlib.util.spec_from_file_location("wr_stream_session", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class _Worker:
    def __init__(self, *args, **kwargs):
        self.running = False
        self.observation = Mock()
        self.status_changed = Mock()
        self.failed = Mock()
        self.finished = Mock()

    def isRunning(self):
        return self.running

    def start(self):
        self.running = True

    def requestInterruption(self):
        self.running = False

    def wait(self, timeout):
        return not self.running


class _Window:
    _start_discord_stream = MODULE.LocalTimerWindow._start_discord_stream
    _stop_discord_stream = MODULE.LocalTimerWindow._stop_discord_stream
    _apply_screen_state = MODULE.LocalTimerWindow._apply_screen_state
    _on_discord_observation = MODULE.LocalTimerWindow._on_discord_observation
    _on_discord_status = MODULE.LocalTimerWindow._on_discord_status
    _on_discord_failure = MODULE.LocalTimerWindow._on_discord_failure
    _set_auto_monitor_box = MODULE.LocalTimerWindow._set_auto_monitor_box
    _ensure_auto_monitor = MODULE.LocalTimerWindow._ensure_auto_monitor
    _stop_auto_monitor = MODULE.LocalTimerWindow._stop_auto_monitor
    _maybe_auto_loading_recognition = MODULE.LocalTimerWindow._maybe_auto_loading_recognition
    _maybe_auto_scoreboard_recognition = MODULE.LocalTimerWindow._maybe_auto_scoreboard_recognition
    _box_changed = staticmethod(MODULE.LocalTimerWindow._box_changed)
    _on_retired_discord_worker_finished = MODULE.LocalTimerWindow._on_retired_discord_worker_finished
    _clear_pending_reviews = MODULE.LocalTimerWindow._clear_pending_reviews

    def __init__(self, directory):
        panel = SimpleNamespace(enemy_roster=[{"english": "Garen"}], deadlines={"Flash": 123})
        self.engine = SimpleNamespace(
            discord_session_generation=4, recognition_language="en", worker=None,
            live_worker=None, monitor_box=(10, 20, 300, 100),
            monitor_capture_provider=lambda: None, cooldown_panel=panel,
            monitor_status=Mock(), capture_temp_dir=SimpleNamespace(name=directory),
            load_image=Mock(), start_recognition=Mock(), start_scoreboard_recognition=Mock(),
            start_live_monitor=Mock(), stop_live_monitor=Mock(),
            scoreboard_side_combo=Mock(),
        )
        self.engine.scoreboard_side_combo.findData.return_value = 1
        self.engine.scoreboard_side_combo.currentIndex.return_value = 0
        self.discord_channels = SimpleNamespace(selected=None)
        self._discord_worker = _Worker()
        self._discord_worker.start()
        self._retired_discord_workers = {self._discord_worker}
        self._pending = []
        self._recent_resolved_events = []
        self.voice = SimpleNamespace(complete_confirmation_async=Mock())
        self._signal_sender = None
        self._match_sequence = MatchSequenceGate("result")
        self._draft_reset_gate = DraftResetGate(armed=False)
        self._screen_type = "result"
        self._screen_candidate = "result"
        self._screen_candidate_count = 10
        self._discord_observation = {"frame_jpeg": b"old", "chat_box": [10, 20, 300, 100]}
        self._manual_region_override = False
        self._manual_roster_lock = False
        self._auto_monitor_owned = True
        self._auto_monitor_paused = False
        self._loading_succeeded_episode = True
        self._scoreboard_succeeded_episode = True
        self._roster_recognition = {}
        self._capture_discord_chat = Mock()
        self._paddle_stage_ocr = Mock()
        self._auto_connect_saved_voice = Mock(return_value="test")
        self._maintain_discord_voice = Mock()
        self._offer_loading_confirmation = Mock()

    def sender(self):
        return self._signal_sender


class StreamSessionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.window = _Window(directory.name)
        self.worker_patch = patch.object(MODULE, "DiscordStreamWorker", _Worker)
        self.worker_patch.start()
        self.addCleanup(self.worker_patch.stop)
        self.paddle_patch = patch.object(MODULE.PADDLE_CLIENT, "start", return_value=True)
        self.paddle_patch.start()
        self.addCleanup(self.paddle_patch.stop)
        buffer = io.BytesIO()
        Image.new("RGB", (640, 360), "navy").save(buffer, "JPEG")
        self.frame = buffer.getvalue()

    def _reconnect(self):
        self.window._start_discord_stream(open_saved_channel=False)

    def test_result_then_reconnect_accepts_new_game_and_starts_monitor(self):
        old_worker = self.window._discord_worker
        self._reconnect()

        self.assertFalse(old_worker.running)
        self.assertEqual(self.window._match_sequence.phase, "idle")
        self.assertEqual(self.window._screen_type, "unknown")
        self.assertEqual(self.window._screen_candidate_count, 0)
        self.assertEqual(self.window._discord_observation, {})
        self.assertIsNone(self.window.engine.monitor_box)
        self.window.engine.stop_live_monitor.assert_called_once()
        observation = {
            "screen_type": "game", "confidence": 0.9, "frame_jpeg": self.frame,
            "chat_box": [100, 200, 400, 120], "window_box": [0, 0, 1000, 800],
        }
        self.window._on_discord_observation(observation)
        self.assertEqual(self.window._screen_type, "unknown")
        self.window._on_discord_observation(observation)

        self.assertEqual(self.window._screen_type, "game")
        self.assertEqual(self.window.engine.monitor_box, (100, 200, 400, 120))
        self.window.engine.start_live_monitor.assert_called_once()

    def test_result_then_reconnect_can_recover_midgame_scoreboard(self):
        self._reconnect()
        self.window._apply_screen_state("scoreboard", self.frame)

        self.assertEqual(self.window._match_sequence.phase, "game")
        self.window.engine.start_scoreboard_recognition.assert_called_once_with(allow_local_ai=True)

    def test_same_loading_or_scoreboard_episode_is_retried_after_reconnect(self):
        for state in ("loading", "scoreboard"):
            with self.subTest(state=state):
                self.window._screen_type = state
                self.window._match_sequence.phase = MatchSequenceGate.phase_for(state)
                self.window._loading_succeeded_episode = True
                self.window._scoreboard_succeeded_episode = True
                self.window._loading_attempts = self.window._scoreboard_attempts = 3
                self.window.engine.start_recognition.reset_mock()
                self.window.engine.start_scoreboard_recognition.reset_mock()
                self._reconnect()
                self.window._apply_screen_state(state, self.frame)

                if state == "loading":
                    self.window.engine.start_recognition.assert_called_once()
                    self.assertEqual(self.window._loading_attempts, 1)
                else:
                    self.window.engine.start_scoreboard_recognition.assert_called_once()
                    self.assertEqual(self.window._scoreboard_attempts, 1)

    def test_reconnect_keeps_manual_roster_lock_roster_and_timers(self):
        self.window._manual_roster_lock = True
        panel = self.window.engine.cooldown_panel
        roster, deadlines = panel.enemy_roster.copy(), panel.deadlines.copy()
        self._reconnect()
        self.window._apply_screen_state("scoreboard", self.frame)

        self.assertTrue(self.window._manual_roster_lock)
        self.assertEqual(panel.enemy_roster, roster)
        self.assertEqual(panel.deadlines, deadlines)
        self.window.engine.start_scoreboard_recognition.assert_not_called()

    def test_disconnect_clears_pending_frames_but_keeps_manual_region(self):
        self.window._manual_region_override = True
        self.window._pending_loading_frame = b"old loading"
        self.window._pending_scoreboard_frame = b"old scoreboard"
        self.window._forced_loading_frame = b"old manual stream assertion"
        self.window._stop_discord_stream(stop_monitor=True)

        self.assertEqual(self.window.engine.discord_session_generation, 5)
        self.assertEqual(self.window._pending_loading_frame, b"")
        self.assertEqual(self.window._pending_scoreboard_frame, b"")
        self.assertEqual(self.window._forced_loading_frame, b"")
        self.assertEqual(self.window.engine.monitor_box, (10, 20, 300, 100))

    def test_retired_discord_worker_cannot_change_new_session(self):
        old_worker = self.window._discord_worker
        self._reconnect()
        status = self.window._discord_status
        self.window._signal_sender = old_worker
        self.window._on_discord_observation({"screen_type": "loading", "frame_jpeg": b"old"})
        self.window._on_discord_status("old status")
        self.window._on_discord_failure("old failure")

        self.assertEqual(self.window._discord_observation, {})
        self.assertEqual(self.window._discord_status, status)
        self.assertEqual(self.window._screen_candidate_count, 0)

    def test_reconnect_invalidates_pending_and_recent_reviews(self):
        self.window._pending = [{"id": "old-confirmation"}]
        self.window._recent_resolved_events = [{"english": "Garen", "spell": "闪现"}]
        self._reconnect()

        self.assertEqual(self.window._pending, [])
        self.assertEqual(self.window._recent_resolved_events, [])
        self.window.voice.complete_confirmation_async.assert_called_once()

    def test_timed_out_worker_is_retained_until_its_finished_callback(self):
        old = self.window._discord_worker
        old.requestInterruption = Mock()
        old.wait = Mock(return_value=False)
        self._reconnect()

        self.assertTrue(old.running)
        self.assertIn(old, self.window._retired_discord_workers)
        old.wait.assert_called_once_with(15000)
        old.running = False
        self.window._signal_sender = old
        self.window._on_retired_discord_worker_finished()
        self.assertNotIn(old, self.window._retired_discord_workers)

    def test_successful_wait_does_not_release_sender_before_queued_signals(self):
        old = self.window._discord_worker
        self._reconnect()
        self.assertFalse(old.running)
        self.assertIn(old, self.window._retired_discord_workers)


class _Engine(MODULE.HeadlessRecognitionWindow):
    """Only Python orchestration state; no Qt window, config, OCR or Discord."""

    def __init__(self):
        self.worker = _Worker()
        self.live_worker = None
        self.chat_ai_worker = None
        self.discord_session_generation = 5
        self._discord_result_workers = set()
        self._signal_sender = self.worker
        self.automatic_loading_request = True
        self.forced_stream_loading_request = False
        self.automatic_scoreboard_request = True
        self.automatic_loading_state_provider = lambda: True
        self.monitor_capture_provider = lambda: None
        self.roster_event = Mock()
        self.scoreboard_event = Mock()
        self.recognition_error_event = Mock()
        self.spell_event = Mock()
        self.frame_event = Mock()
        self.ocr_event = Mock()
        self.monitor_error_event = Mock()
        self.monitor_finished_event = Mock()
        self.status = Mock()
        self.cooldown_panel = SimpleNamespace(enemy_roster=[])

    def sender(self):
        return self._signal_sender


class StaleAutomaticResultTests(unittest.TestCase):
    def test_stale_loading_and_forced_loading_never_apply_or_complete_new_episode(self):
        for forced in (False, True):
            with self.subTest(forced=forced):
                engine = _Engine()
                engine.worker._discord_session_generation = 4
                engine.forced_stream_loading_request = forced
                with patch.object(MODULE.MainWindow, "on_loading_hybrid_results") as apply:
                    engine.on_loading_hybrid_results({"recognitions": []})
                apply.assert_not_called()
                engine.roster_event.emit.assert_not_called()
                self.assertFalse(engine.automatic_loading_request)
                self.assertFalse(engine.forced_stream_loading_request)

    def test_stale_scoreboard_result_never_applies(self):
        engine = _Engine()
        engine.worker._discord_session_generation = 4
        with patch.object(MODULE.MainWindow, "on_scoreboard_results") as apply:
            engine.on_scoreboard_results({"results": []})
        apply.assert_not_called()
        engine.scoreboard_event.emit.assert_not_called()

    def test_queued_old_result_does_not_clear_new_workers_request_flags(self):
        engine = _Engine()
        engine._signal_sender._discord_session_generation = 4
        engine.worker = _Worker()
        engine.worker._discord_session_generation = 5
        engine.on_loading_hybrid_results({"recognitions": []})

        self.assertTrue(engine.automatic_loading_request)
        self.assertTrue(engine.automatic_scoreboard_request)
        engine.roster_event.emit.assert_not_called()

    def test_stale_errors_and_live_events_do_not_reach_current_session(self):
        engine = _Engine()
        engine.worker._discord_session_generation = 4
        engine.on_error("old error")
        engine.on_live_spell_event({"english": "Garen", "spell": "闪现"})
        engine.on_live_frame_observed(b"old frame")
        engine.on_live_ocr_observed({"raw": "old text"})
        engine.on_live_monitor_error("old live error")

        for signal in (engine.recognition_error_event, engine.spell_event, engine.frame_event,
                       engine.ocr_event, engine.monitor_error_event):
            signal.emit.assert_not_called()
        engine.status.setText.assert_not_called()

    def test_current_automatic_result_still_applies_when_existing_safety_gate_passes(self):
        engine = _Engine()
        engine.worker._discord_session_generation = 5
        payload = {"recognitions": [SimpleNamespace(english=f"Hero{i}") for i in range(5)]}
        with patch.object(MODULE, "automatic_loading_result_is_safe", return_value=True), \
                patch.object(MODULE.MainWindow, "on_loading_hybrid_results") as apply:
            engine.on_loading_hybrid_results(payload)
        apply.assert_called_once_with(payload)
        self.assertTrue(engine.roster_event.emit.call_args.args[0]["automatic_applied"])

    def test_untagged_manual_result_keeps_manual_behavior(self):
        engine = _Engine()
        engine.automatic_loading_request = False
        engine.automatic_loading_state_provider = lambda: False
        payload = {"recognitions": []}
        with patch.object(MODULE.MainWindow, "on_loading_hybrid_results") as apply:
            engine.on_loading_hybrid_results(payload)
        apply.assert_called_once_with(payload)

    def test_prestart_hook_stamps_and_retains_all_automatic_worker_kinds(self):
        for kind in ("loading", "scoreboard", "live", "chat_ai"):
            with self.subTest(kind=kind):
                engine = _Engine()
                engine._signal_sender._discord_session_generation = 5
                created = _Worker()
                engine._prepare_recognition_worker(created, kind)
                self.assertEqual(created._discord_session_generation, 5)
                self.assertIn(created, engine._discord_result_workers)
                created.finished.connect.assert_called_once()

    def test_manual_workers_are_not_tagged_as_discord_requests(self):
        engine = _Engine()
        engine.automatic_loading_request = False
        engine.automatic_scoreboard_request = False
        engine.monitor_capture_provider = None
        for kind in ("loading", "scoreboard", "live", "chat_ai"):
            created = _Worker()
            engine._prepare_recognition_worker(created, kind)
            self.assertFalse(hasattr(created, "_discord_session_generation"))

    def test_old_live_finished_cannot_clear_replacement_monitor(self):
        engine = _Engine()
        engine.live_worker = _Worker()
        with patch.object(MODULE.MainWindow, "on_live_monitor_finished") as finish:
            engine.on_live_monitor_finished()
        finish.assert_not_called()
        engine.monitor_finished_event.emit.assert_not_called()

    def test_current_stale_live_finished_still_cleans_up_and_restarts(self):
        engine = _Engine()
        engine.live_worker = engine._signal_sender
        engine.live_worker._discord_session_generation = 4
        with patch.object(MODULE.MainWindow, "on_live_monitor_finished") as finish:
            engine.on_live_monitor_finished()
        finish.assert_called_once()
        engine.monitor_finished_event.emit.assert_called_once()

    def test_stale_ai_requests_and_results_are_discarded(self):
        engine = _Engine()
        engine._signal_sender._discord_session_generation = 4
        for name in ("on_chat_ai_fallback_requested", "on_chat_ai_candidate", "on_chat_ai_unavailable"):
            with self.subTest(method=name), patch.object(MODULE.MainWindow, name) as callback:
                getattr(engine, name)({})
                callback.assert_not_called()

    def test_ai_restart_waits_for_queued_finished_cleanup(self):
        engine = _Engine()
        engine.chat_ai_worker = _Worker()
        self.assertFalse(engine.chat_ai_worker.isRunning())
        with patch.object(MODULE.MainWindow, "on_chat_ai_fallback_requested") as callback:
            engine.on_chat_ai_fallback_requested({})
        callback.assert_not_called()


class _QueuedResultWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, *args, **kwargs):
        super().__init__()

    def run(self):
        self.succeeded.emit({"recognitions": []})


class _QtEngine(MODULE.HeadlessRecognitionWindow):
    def __init__(self):
        QMainWindow.__init__(self)
        _Engine.__init__(self)
        self.seen_senders = []

    def _discard_stale_discord_result(self):
        sender = self.sender()
        result = super()._discard_stale_discord_result()
        self.seen_senders.append((sender is not None, result))
        return result


class _QueuedDiscordWorker(QThread):
    observation = Signal(object)
    status_changed = Signal(str)
    failed = Signal(str)
    emit_observation = True

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.should_emit = self.emit_observation

    def run(self):
        if self.should_emit:
            self.observation.emit({"screen_type": "result", "frame_jpeg": b"old frame"})


class _QtWindow(MODULE.LocalTimerWindow):
    def __init__(self, directory):
        QMainWindow.__init__(self)
        _Window.__init__(self, directory)


class QueuedQtSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_actual_loading_dispatch_retains_sender_until_queued_result_is_discarded(self):
        engine = _QtEngine()
        engine.language_combo = Mock()
        engine.language_combo.currentData.return_value = "en"
        engine.set_capture_actions_enabled = Mock()
        for name in ("open_button", "capture_roster_button", "run_button", "spell_button",
                     "video_button", "save_button"):
            setattr(engine, name, Mock())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.png"
            Image.new("RGB", (640, 360), "navy").save(path)
            engine.image_path = str(path)
            with patch.object(ENGINE_MODULE, "Worker", _QueuedResultWorker), \
                    patch.object(ENGINE_MODULE, "classify_stream_frame", return_value={}), \
                    patch.object(MODULE.MainWindow, "on_loading_hybrid_results") as apply:
                engine.start_recognition(already_normalized=True)
                old = engine.worker
                self.assertEqual(old._discord_session_generation, 5)
                self.assertTrue(old.wait(3000))
                ref = weakref.ref(old)
                engine.discord_session_generation += 1
                engine.worker = _Worker()
                del old
                gc.collect()
                self.assertIsNotNone(ref(), "queued Qt signals must retain their source")
                self.app.processEvents()

                apply.assert_not_called()
                self.assertEqual(engine.seen_senders, [(True, True)])
                self.assertEqual(engine._discord_result_workers, set())
        engine.deleteLater()

    def test_queued_discord_observation_after_successful_wait_is_not_new_session_data(self):
        with tempfile.TemporaryDirectory() as directory:
            window = _QtWindow(directory)
            # The initial synthetic worker has no Qt finished queue.
            window._retired_discord_workers.clear()
            with patch.object(MODULE, "DiscordStreamWorker", _QueuedDiscordWorker):
                _QueuedDiscordWorker.emit_observation = True
                window._start_discord_stream(False)
                old = window._discord_worker
                self.assertTrue(old.wait(3000))
                ref = weakref.ref(old)
                _QueuedDiscordWorker.emit_observation = False
                window._start_discord_stream(False)
                self.assertTrue(window._discord_worker.wait(3000))
                del old
                gc.collect()
                self.assertIsNotNone(ref())
                self.app.processEvents()

                self.assertEqual(window._discord_observation, {})
                self.assertEqual(window._screen_candidate_count, 0)
                self.assertEqual(window._retired_discord_workers, set())
            window.deleteLater()


if __name__ == "__main__":
    unittest.main()
