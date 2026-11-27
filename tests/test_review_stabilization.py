from __future__ import annotations

import importlib.util
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image


LAUNCHER_PATH = Path(__file__).resolve().parents[1] / "启动新版闪现计时器.py"
SPEC = importlib.util.spec_from_file_location("wr_review_stabilization", LAUNCHER_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class _Status:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, value: str) -> None:  # noqa: N802 - mirrors Qt
        self.text = value


class _DummyWindow:
    def __init__(self) -> None:
        self.engine = type("Engine", (), {
            "cooldown_panel": type("Panel", (), {"status": _Status()})(),
        })()
        self._last_event = {}
        self.sent = []
        self.spoken = []
        self._pending = []

    def _dispatch_discord_review(self, review) -> None:
        self.sent.append(review)

    def _announce_confirmation(self, text: str) -> None:
        self.spoken.append(text)


class ReviewStabilizationTests(unittest.TestCase):
    def test_unresolved_event_stays_silent_until_grace_deadline(self) -> None:
        window = _DummyWindow()
        review = {
            "event": {"spell": "闪现"},
            "notify_after": time.monotonic() + 30.0,
            "review_announced": False,
        }
        window._pending = [review]

        MODULE.LocalTimerWindow._promote_pending_reviews(window)

        self.assertFalse(review["review_announced"])
        self.assertEqual(window.sent, [])
        self.assertEqual(window.spoken, [])
        self.assertEqual(window._last_event, {})

    def test_due_event_is_exposed_and_announced_once(self) -> None:
        window = _DummyWindow()
        review = {
            "event": {"spell": "闪现"},
            "notify_after": 0.0,
            "review_announced": False,
        }
        window._pending = [review]

        MODULE.LocalTimerWindow._promote_pending_reviews(window)
        MODULE.LocalTimerWindow._promote_pending_reviews(window)

        self.assertTrue(review["review_announced"])
        self.assertEqual(window.sent, [review])
        self.assertEqual(window.spoken, ["请确认闪现属于哪个英雄"])
        self.assertEqual(window._last_event, {"spell": "闪现"})

    def test_adjacent_flash_rows_are_not_mistaken_for_the_same_notification(self) -> None:
        first = {
            "spell": "闪现", "line_y": 73.0,
            "raw": "测试玩家乙（弗拉迪米尔）：润炎-闪现",
        }
        adjacent = {
            "spell": "闪现", "line_y": 92.0,
            "raw": "测试玩家乙（弗拉迪米尔）：素拉卡-闪现",
        }

        self.assertFalse(MODULE.LocalTimerWindow._same_spell_notification(first, adjacent))

    def test_fuzzy_clearer_read_closes_the_original_review(self) -> None:
        fuzzy = {
            "spell": "闪现", "line_y": 73.0,
            "raw": "测试玩家乙（弗拉迪米尔）：润炎-闪现",
        }
        clear = {
            "spell": "闪现", "line_y": 111.0,
            "raw": "测试玩家乙（弗拉迪米尔）：烟炎-闪现",
        }

        self.assertTrue(MODULE.LocalTimerWindow._same_spell_notification(fuzzy, clear))


class LoadingSideConfirmationTests(unittest.TestCase):
    def test_operator_can_choose_enemy_bottom_row(self) -> None:
        class Window:
            def __init__(self) -> None:
                self._screen_confirmation = {"id": "confirm-1"}
                self._confirmation_frame_jpeg = b"frame"
                self.queued = None

            def _queue_forced_loading_recognition(self, frame, **kwargs) -> None:
                self.queued = (frame, kwargs)

        window = Window()

        MODULE.LocalTimerWindow._handle_screen_confirmation(window, {
            "id": "confirm-1",
            "action": "confirm_enemy_bottom",
        })

        self.assertEqual(window.queued, (
            b"frame",
            {"allow_local_ai": True, "enemy_side": "bottom"},
        ))
        self.assertIsNone(window._screen_confirmation)
        self.assertEqual(window._confirmation_frame_jpeg, b"")


class OperatorVoiceConfirmationTests(unittest.TestCase):
    @staticmethod
    def _window(*, connected: bool, local_enabled: bool = False):
        class Voice:
            def __init__(self) -> None:
                self.config = type("Config", (), {
                    "enabled": True,
                    "local_enabled": local_enabled,
                })()
                self.connected = connected
                self.spoken = []

            def speak_async(self, text: str) -> None:
                self.spoken.append(text)

        window = type("Window", (), {
            "voice": Voice(),
            "local": [],
        })()
        window._speak_local = lambda text: window.local.append(text)
        return window

    def test_confirmation_uses_connected_discord_voice(self) -> None:
        window = self._window(connected=True)

        MODULE.LocalTimerWindow._announce_confirmation(window, "请确认敌方英雄")

        self.assertEqual(window.voice.spoken, ["请确认敌方英雄"])
        self.assertEqual(window.local, [])

    def test_confirmation_falls_back_to_local_voice_when_discord_is_unavailable(self) -> None:
        window = self._window(connected=False)

        MODULE.LocalTimerWindow._announce_confirmation(window, "请确认加载界面")

        self.assertEqual(window.voice.spoken, [])
        self.assertEqual(window.local, ["请确认加载界面"])


class MissingRosterConfirmationTests(unittest.TestCase):
    @staticmethod
    def _window():
        roster = [
            {"english": "Garen"},
            {"english": ""},
            {"english": "Ahri"},
            {"english": ""},
            {"english": "Soraka"},
        ]

        class Window:
            _missing_roster_slots = MODULE.LocalTimerWindow._missing_roster_slots
            _clear_roster_confirmation = MODULE.LocalTimerWindow._clear_roster_confirmation
            _offer_missing_roster_confirmation = MODULE.LocalTimerWindow._offer_missing_roster_confirmation
            _data_url = staticmethod(MODULE.LocalTimerWindow._data_url)

            def __init__(self) -> None:
                self.engine = type("Engine", (), {
                    "cooldown_panel": type("Panel", (), {"enemy_roster": roster})(),
                })()
                self._roster_confirmation = None
                self._screen_confirmation = {"id": "side-choice-must-stay"}
                self._confirmation_frame_jpeg = b"screen-frame"
                self._pending_loading_frame = b"loading-frame"
                self._discord_observation = {"frame_jpeg": b"latest-frame"}
                self._loading_attempts = 1
                self._screen_type = "loading"
                self._discord_status = ""
                self._roster_recognition = {}
                self.spoken = []

            def _announce_confirmation(self, text: str) -> None:
                self.spoken.append(text)

            def _announce(self, text: str) -> None:
                self.spoken.append(text)

        return Window()

    def test_partial_loading_result_keeps_side_dialog_without_competing_hero_prompt(self) -> None:
        window = self._window()

        MODULE.LocalTimerWindow._on_auto_roster_result(window, {
            "recognized_count": 3,
            "automatic_applied": True,
            "forced_stream_frame": True,
        })

        self.assertEqual(window._screen_confirmation, {"id": "side-choice-must-stay"})
        self.assertEqual(window._confirmation_frame_jpeg, b"screen-frame")
        self.assertIsNone(window._roster_confirmation)
        self.assertEqual(window.spoken, [])

    def test_partial_loading_result_opens_first_missing_slot_after_screen_is_confirmed(self) -> None:
        window = self._window()
        window._screen_confirmation = None

        MODULE.LocalTimerWindow._on_auto_roster_result(window, {
            "recognized_count": 3,
            "automatic_applied": True,
            "forced_stream_frame": True,
        })

        self.assertEqual(window._roster_confirmation["active_slot"], 1)
        self.assertEqual(window._roster_confirmation["missing_slots"], [1, 3])
        self.assertEqual(window.spoken, ["请确认第2位敌方英雄"])


class LoadingTransitionTests(unittest.TestCase):
    @staticmethod
    def _borderless_loading_observation() -> dict:
        return {
            "screen_type": "unknown",
            "confidence": 0.428,
            "scores": {
                "loading": 0.428,
                "game": 0.275,
                "draft": 0.0,
                "scoreboard": 0.20,
            },
            "loading_layout_score": 1.0,
            "loading_row_balance_score": 1.0,
            "loading_card_grid_score": 0.0,
            "draft_visual_score": 0.0,
            "draft_text_evidence": 0,
            "draft_text_strong": False,
            "scoreboard_kda_count": 0,
            "game_hud_anchor": [],
            "frame_jpeg": b"loading-frame",
        }

    @staticmethod
    def _observation_window(phase: str):
        class Window:
            _box_changed = staticmethod(MODULE.LocalTimerWindow._box_changed)

            def __init__(self) -> None:
                self.engine = type("Engine", (), {
                    "live_worker": None,
                    "worker": None,
                    "monitor_box": None,
                })()
                self._discord_observation = {}
                self._last_frame = b""
                self._screen_type = phase if phase != "idle" else "unknown"
                self._screen_confidence = 0.0
                self._screen_candidate = "unknown"
                self._screen_candidate_count = 0
                self._match_sequence = MODULE.MatchSequenceGate(phase=phase)
                self._loading_transition_asserted_until = 0.0
                self._loading_rejected_until = 0.0
                self._uncertain_loading_count = 0
                self._screen_confirmation = None
                self._loading_prompted_episode = False
                self.applied = []
                self.confirmations = []

            def _maintain_discord_voice(self) -> None:
                return

            def _apply_screen_state(self, state, frame, **kwargs) -> None:
                self.applied.append((state, frame, kwargs))

            def _offer_loading_confirmation(self, recognized, **kwargs) -> None:
                self.confirmations.append((recognized, kwargs))

        return Window()

    def test_three_borderless_loading_frames_after_draft_offer_confirmation(self) -> None:
        window = self._observation_window("draft")
        observation = self._borderless_loading_observation()

        for _index in range(3):
            MODULE.LocalTimerWindow._on_discord_observation(window, observation)

        self.assertEqual(len(window.confirmations), 1)
        self.assertEqual(window.confirmations[0], (
            None,
            {"confidence": 0.428, "uncertain_screen": True},
        ))

    def test_same_weak_frames_on_direct_connection_do_not_prompt(self) -> None:
        window = self._observation_window("idle")
        observation = self._borderless_loading_observation()

        for _index in range(4):
            MODULE.LocalTimerWindow._on_discord_observation(window, observation)

        self.assertEqual(window.confirmations, [])

    def test_skill_roi_hero_names_never_force_a_loading_transition(self) -> None:
        class Window:
            def __init__(self) -> None:
                self.engine = type("Engine", (), {"recognition_language": "en"})()
                self._last_ocr = {}
                self._discord_observation = {"frame_jpeg": b"frame"}
                self._loading_transition_armed = False
                self._loading_transition_evidence_count = 0
                self._loading_transition_asserted_until = 0.0
                self.applied = []

            def _apply_screen_state(self, state, frame) -> None:
                self.applied.append((state, frame))

        window = Window()

        MODULE.LocalTimerWindow._on_ocr(window, {
            "raw": "DRAGON LANE SUPPORT ALLY BANS",
        })
        MODULE.LocalTimerWindow._on_ocr(window, {
            "raw": "YUUMI TestPlayerAlpha ZERI TestPlayerBeta",
        })
        MODULE.LocalTimerWindow._on_ocr(window, {
            "raw": "YUUMI TestPlayerAlpha ZERI TestPlayerBeta",
        })

        self.assertEqual(window._loading_transition_asserted_until, 0.0)
        self.assertEqual(window.applied, [])

    def test_definite_draft_evidence_blocks_the_final_loading_recognizer(self) -> None:
        class Window:
            def __init__(self) -> None:
                self.engine = type("Engine", (), {
                    "live_worker": None,
                    "worker": None,
                })()
                self._screen_type = "loading"
                self._loading_succeeded_episode = False
                self._manual_roster_lock = False
                self._pending_loading_frame = b"not-an-image"
                self._loading_attempts = 1
                self._last_loading_attempt = 0.0
                self._discord_observation = {"draft_text_evidence": 3}
                self._discord_status = ""
                self._roster_recognition = {}

        window = Window()

        MODULE.LocalTimerWindow._maybe_auto_loading_recognition(window)

        self.assertEqual(window._pending_loading_frame, b"")
        self.assertEqual(window._loading_attempts, 0)
        self.assertIn("取消错误的加载阵容识别", window._discord_status)
        self.assertEqual(window._roster_recognition["status"], "waiting")

    def test_strong_multilingual_draft_title_preserves_real_loading_attempts(self) -> None:
        class Window:
            def __init__(self) -> None:
                self.engine = type("Engine", (), {
                    "live_worker": None,
                    "worker": None,
                })()
                self._screen_type = "loading"
                self._loading_succeeded_episode = False
                self._manual_roster_lock = False
                self._pending_loading_frame = b"not-an-image"
                self._loading_attempts = 3
                self._last_loading_attempt = 12.0
                self._discord_observation = {
                    "draft_text_evidence": 0,
                    "draft_text_strong": True,
                }
                self._discord_status = ""
                self._roster_recognition = {}

        window = Window()

        MODULE.LocalTimerWindow._maybe_auto_loading_recognition(window)

        self.assertEqual(window._pending_loading_frame, b"")
        self.assertEqual(window._loading_attempts, 0)
        self.assertEqual(window._last_loading_attempt, 12.0)
        self.assertIn("取消错误的加载阵容识别", window._discord_status)


class RecognitionLanguageSwitchTests(unittest.TestCase):
    def test_running_workers_receive_new_language_immediately(self) -> None:
        class Combo:
            values = ["zh-Hans", "en"]

            def __init__(self) -> None:
                self.index = 0

            def findData(self, value: str) -> int:  # noqa: N802 - mirrors Qt
                return self.values.index(value) if value in self.values else -1

            def setCurrentIndex(self, index: int) -> None:  # noqa: N802
                self.index = index

            def currentData(self):  # noqa: N802
                return self.values[self.index]

            def currentText(self) -> str:  # noqa: N802
                return "English" if self.index == 1 else "国际服简体中文"

        class Worker:
            language = "zh-Hans"

            @staticmethod
            def isRunning() -> bool:  # noqa: N802
                return True

        combo = Combo()
        engine = type("Engine", (), {
            "language_combo": combo,
            "live_worker": Worker(),
            "monitor_box": (100, 200, 300, 80),
            "recognition_language": property(lambda self: self.language_combo.currentData()),
        })()
        window = type("Window", (), {
            "engine": engine,
            "_discord_worker": Worker(),
            "_discord_status": "",
        })()

        MODULE.LocalTimerWindow._set_recognition_language(window, "en")

        self.assertEqual(engine.recognition_language, "en")
        self.assertEqual(window._discord_worker.language, "en")
        self.assertEqual(engine.live_worker.language, "en")
        self.assertEqual(engine.monitor_box, (100, 200, 300, 80))
        self.assertIn("English", window._discord_status)


class AutoMonitorGeometryTests(unittest.TestCase):
    @staticmethod
    def _window(*, monitor_box=(120, 250, 400, 120), window_box=(20, 30, 1200, 800)):
        engine = type("Engine", (), {
            "monitor_box": monitor_box,
            "monitor_status": _Status(),
            "monitor_capture_provider": None,
        })()
        window = type("Window", (), {
            "engine": engine,
            "_manual_region_override": False,
            "_auto_monitor_window_box": window_box,
            "_discord_observation": {"window_box": list(window_box)},
        })()
        window._capture_discord_chat = lambda: None
        return window

    def test_small_locator_jitter_is_ignored_while_discord_window_is_unchanged(self) -> None:
        window = self._window()

        MODULE.LocalTimerWindow._set_auto_monitor_box(window, (128, 258, 407, 126))

        self.assertEqual(window.engine.monitor_box, (120, 250, 400, 120))

    def test_material_layout_change_is_not_ignored_when_outer_window_is_same(self) -> None:
        window = self._window()

        MODULE.LocalTimerWindow._set_auto_monitor_box(window, (150, 280, 450, 140))

        self.assertEqual(window.engine.monitor_box, (150, 280, 450, 140))

    def test_pinned_region_follows_an_actual_discord_window_move(self) -> None:
        window = self._window()
        window._discord_observation["window_box"] = [70, 50, 1200, 800]

        MODULE.LocalTimerWindow._set_auto_monitor_box(window, (190, 300, 400, 120))

        self.assertEqual(window.engine.monitor_box, (190, 300, 400, 120))
        self.assertEqual(window._auto_monitor_window_box, (70, 50, 1200, 800))

    def test_window_resize_accepts_a_fresh_auto_located_region(self) -> None:
        window = self._window()
        window._discord_observation["window_box"] = [20, 30, 1500, 900]

        MODULE.LocalTimerWindow._set_auto_monitor_box(window, (160, 290, 500, 135))

        self.assertEqual(window.engine.monitor_box, (160, 290, 500, 135))
        self.assertEqual(window._auto_monitor_window_box, (20, 30, 1500, 900))

    def test_screen_capture_uses_pinned_box_not_latest_locator_candidate(self) -> None:
        expected = Image.new("RGB", (400, 120), "navy")
        engine = type("Engine", (), {"monitor_box": (120, 250, 400, 120)})()
        window = type("Window", (), {
            "engine": engine,
            "_discord_observation": {
                "capture_source": "screen_capture",
                "chat_box": [150, 280, 450, 140],
            },
        })()

        with patch.object(MODULE.ImageGrab, "grab", return_value=expected) as grab:
            actual = MODULE.LocalTimerWindow._capture_discord_chat(window)

        grab.assert_called_once_with(bbox=(120, 250, 520, 370), all_screens=True)
        self.assertEqual(actual.size, (400, 120))


if __name__ == "__main__":
    unittest.main()
