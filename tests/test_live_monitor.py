from __future__ import annotations

import io
import importlib.util
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import app as module
from spell_parser import parse_spell_text


def load_paddle_backend_without_model():
    backend_path = Path(__file__).resolve().parents[1] / "paddle_video_backend.py"
    spec = importlib.util.spec_from_file_location("wr_paddle_color_test", backend_path)
    backend = importlib.util.module_from_spec(spec)
    fake_paddle = types.ModuleType("paddleocr")
    fake_paddle.PaddleOCR = object
    assert spec.loader is not None
    with patch.dict(sys.modules, {"paddleocr": fake_paddle}):
        spec.loader.exec_module(backend)
    return backend


class LiveMonitorBufferTests(unittest.TestCase):
    def test_separate_english_ocr_boxes_keep_word_boundaries(self):
        backend = load_paddle_backend_without_model()
        entries = [
            {
                "text": "Vladimir", "ocr_score": 0.95,
                "box": [10, 5, 100, 28], "x": 55, "y": 16, "height": 23,
            },
            {
                "text": "Flash", "ocr_score": 0.96,
                "box": [112, 5, 166, 28], "x": 139, "y": 16, "height": 23,
            },
        ]

        grouped = backend.group_entries(entries)
        events, _raw = backend._parse_lines(entries, "test", language="en")

        self.assertEqual(grouped[0]["text"], "Vladimir Flash")
        self.assertTrue(any(
            event.get("english") == "Vladimir" and event.get("spell") == "闪现"
            for event in events
        ))

    def test_fuzzy_new_english_hero_requires_review_in_empty_roster(self):
        event = {
            "english": "Gnar", "hero": "Gnar", "spell": "闪现",
            "confidence": 0.75, "enemy_red": True,
        }
        self.assertTrue(module.dynamic_english_event_needs_review(
            event,
            language="en",
            dynamic_mode=True,
            hero_already_known=False,
        ))
        self.assertFalse(module.dynamic_english_event_needs_review(
            {**event, "confidence": 1.0},
            language="en",
            dynamic_mode=True,
            hero_already_known=False,
        ))
        self.assertFalse(module.dynamic_english_event_needs_review(
            event,
            language="en",
            dynamic_mode=True,
            hero_already_known=True,
        ))
        self.assertEqual(module.live_event_required_observations(event), 2)
        self.assertEqual(module.live_event_required_observations({**event, "confidence": 0.86}), 1)
        self.assertTrue(module.dynamic_english_event_needs_review(
            {**event, "confidence": 0.99, "requires_manual_review": True},
            language="en",
            dynamic_mode=True,
            hero_already_known=False,
        ))

    def test_fuzzy_red_event_for_confirmed_enemy_emits_on_first_frame(self):
        event = {
            "english": "Riven", "hero": "Riven", "spell": "闪现",
            "confidence": 0.80, "hero_score": 0.80, "spell_score": 1.0,
            "enemy_red": True,
        }

        self.assertEqual(module.live_event_required_observations(event), 2)
        self.assertEqual(
            module.live_event_required_observations(event, ("Riven", "Karma")),
            1,
        )
        self.assertEqual(
            module.live_event_required_observations(
                {**event, "enemy_red": False},
                ("Riven",),
            ),
            2,
        )

    def test_spell_target_aliases_are_shared_across_ui_languages(self):
        english_on_chinese = parse_spell_text(
            "player (Sett): Rtven-Flash",
            "zh-Hans",
        )
        traditional_on_english = parse_spell_text("雷玟-閃現", "en")

        self.assertEqual(english_on_chinese["english"], "Riven")
        self.assertEqual(english_on_chinese["spell"], "闪现")
        self.assertEqual(traditional_on_english["english"], "Riven")
        self.assertEqual(traditional_on_english["spell"], "闪现")

    def test_exact_english_loading_name_beats_skin_title_suffix(self):
        hero, english, confidence = module.match_scoreboard_hero(
            "CONFESSION / MELODY MEL",
            "en",
        )

        self.assertEqual(hero, "Mel")
        self.assertEqual(english, "Mel")
        self.assertEqual(confidence, 1.0)

        joined_hero, joined_english, joined_confidence = module.match_scoreboard_hero(
            "MELODYMEL",
            "en",
        )
        false_hero, false_english, _false_confidence = module.match_scoreboard_hero(
            "CONFESSION",
            "en",
        )

        self.assertEqual((joined_hero, joined_english), ("Mel", "Mel"))
        self.assertGreaterEqual(joined_confidence, 0.95)
        self.assertEqual(false_english, "")
        self.assertEqual(false_hero, "未识别")

    def test_only_unresolved_red_enemy_event_needs_manual_review(self):
        base = {"english": "", "spell": "闪现"}

        self.assertTrue(module.spell_event_needs_manual_review({**base, "enemy_red": True}))
        self.assertFalse(module.spell_event_needs_manual_review({**base, "enemy_red": False}))
        self.assertFalse(module.spell_event_needs_manual_review(base))
        self.assertFalse(module.spell_event_needs_manual_review({
            **base,
            "english": "Jhin",
            "enemy_red": True,
        }))

    def test_enemy_color_uses_target_after_parenthesized_sender(self):
        backend = load_paddle_backend_without_model()
        line = {
            "text": "玩家（弗拉迪米尔）：烟炎-闪现",
            "box": [0, 5, 220, 30],
            "height": 25,
        }
        ally_target = np.zeros((40, 240, 3), dtype=np.uint8)
        ally_target[7:28, 5:110] = (20, 30, 220)   # warm sender pixels
        ally_target[7:28, 145:215] = (220, 185, 20)  # cyan target pixels
        enemy_target = np.zeros((40, 240, 3), dtype=np.uint8)
        enemy_target[7:28, 5:110] = (220, 185, 20)
        enemy_target[7:28, 145:215] = (20, 30, 220)

        self.assertFalse(backend._line_has_enemy_red(ally_target, line))
        self.assertTrue(backend._line_has_enemy_red(enemy_target, line))

    def test_english_enemy_color_uses_recognized_target_without_parentheses(self):
        backend = load_paddle_backend_without_model()
        line = {
            "text": "TestPlayerBeta Yunara Aatrox - Flash",
            "box": [0, 5, 320, 30],
            "height": 25,
        }
        event = {"hero_ocr": "aatrox", "english": "Aatrox", "spell": "闪现"}
        ally_target = np.zeros((40, 340, 3), dtype=np.uint8)
        ally_target[7:28, 5:170] = (20, 30, 220)     # warm/red sender pixels
        ally_target[7:28, 190:315] = (220, 185, 20)  # cyan target pixels
        enemy_target = np.zeros((40, 340, 3), dtype=np.uint8)
        enemy_target[7:28, 5:170] = (220, 185, 20)
        enemy_target[7:28, 190:315] = (20, 30, 220)

        self.assertFalse(backend._line_has_enemy_red(ally_target, line, event))
        self.assertTrue(backend._line_has_enemy_red(enemy_target, line, event))

    def test_rejected_ally_event_is_not_written_to_enemy_event_log(self):
        class Status:
            def __init__(self):
                self.value = ""

            def setText(self, value):  # noqa: N802
                self.value = value

        class Panel:
            dynamic_mode = False

            def handle_event(self, _event):
                return False

        dummy = type("Window", (), {
            "cooldown_panel": Panel(),
            "recognition_language": "en",
            "status": Status(),
            "append_event_log": lambda *_args: (_ for _ in ()).throw(
                AssertionError("ally event must not be logged")
            ),
        })()

        accepted = module.MainWindow.on_live_spell_event(dummy, {
            "hero": "弗拉迪米尔",
            "english": "Vladimir",
            "spell": "闪现",
            "enemy_red": False,
        })

        self.assertFalse(accepted)
        self.assertIn("已忽略队友提示", dummy.status.value)

    def test_monitor_preview_keeps_native_pixels_and_review_is_legibly_enlarged(self):
        frame = Image.new("RGB", (370, 126), "#173d42")

        with Image.open(io.BytesIO(module.encode_monitor_image(frame))) as preview:
            self.assertEqual(preview.size, (370, 126))
        with Image.open(io.BytesIO(module.encode_monitor_image(frame, review_evidence=True))) as evidence:
            self.assertEqual(evidence.size, (960, 327))

    def test_enemy_notification_visual_score_prefers_text_line_not_red_portrait(self):
        text_frame = Image.new("RGB", (460, 140), "#173d42")
        draw = ImageDraw.Draw(text_frame)
        # Several separated glyph-like components on one baseline.
        for left, width in ((80, 6), (91, 8), (105, 5), (116, 9), (131, 6)):
            draw.rectangle((left, 64, left + width, 78), fill="#e04c4c")
        portrait_frame = Image.new("RGB", (460, 140), "#173d42")
        ImageDraw.Draw(portrait_frame).rectangle((260, 42, 310, 96), fill="#d93a42")

        self.assertGreaterEqual(module.enemy_notification_visual_score(text_frame), 0.70)
        self.assertEqual(module.enemy_notification_visual_score(portrait_frame), 0.0)

    def test_capture_continues_while_ocr_is_busy(self):
        original_grab = module.ImageGrab.grab
        original_request = module.PADDLE_CLIENT.request_region_fast
        counts = {"capture": 0, "ocr": 0}
        lock = threading.Lock()

        def fake_grab(**_kwargs):
            with lock:
                counts["capture"] += 1
                index = counts["capture"]
            image = Image.new("RGB", (480, 180), "#173d42")
            draw = ImageDraw.Draw(image)
            draw.rectangle((20 + index % 40, 30, 300, 80), fill="#e7ecef")
            draw.text((35, 45), f"frame {index}", fill="black")
            return image

        def fake_ocr(_path, _language="zh-Hans"):
            with lock:
                counts["ocr"] += 1
            time.sleep(0.08)
            return {"events": [], "raw": "（未读到文字）"}

        module.ImageGrab.grab = fake_grab
        module.PADDLE_CLIENT.request_region_fast = fake_ocr
        worker = module.LiveMonitorWorker((0, 0, 480, 180), interval_ms=15)
        try:
            worker.start()
            time.sleep(0.55)
            worker.requestInterruption()
            self.assertTrue(worker.wait(3000))
        finally:
            module.ImageGrab.grab = original_grab
            module.PADDLE_CLIENT.request_region_fast = original_request

        self.assertGreater(counts["ocr"], 2)
        self.assertGreater(counts["capture"], counts["ocr"] * 2)

    def test_discord_provider_recovers_after_transient_missing_frames(self):
        original_request = module.PADDLE_CLIENT.request_region_fast
        counts = {"capture": 0, "ocr": 0, "failed": 0}

        def intermittent_provider():
            counts["capture"] += 1
            if counts["capture"] <= 5:
                return None
            image = Image.new("RGB", (480, 180), "#173d42")
            draw = ImageDraw.Draw(image)
            draw.rectangle((30, 35, 310, 90), fill="#e7ecef")
            draw.text((45, 50), f"recovered {counts['capture']}", fill="black")
            return image

        def fake_ocr(_path, _language="zh-Hans"):
            counts["ocr"] += 1
            return {"events": [], "raw": "（未读到文字）"}

        module.PADDLE_CLIENT.request_region_fast = fake_ocr
        worker = module.LiveMonitorWorker(
            (0, 0, 480, 180),
            interval_ms=15,
            capture_provider=intermittent_provider,
        )
        worker.failed.connect(lambda _message: counts.__setitem__("failed", counts["failed"] + 1))
        try:
            worker.start()
            time.sleep(0.45)
            worker.requestInterruption()
            self.assertTrue(worker.wait(3000))
        finally:
            module.PADDLE_CLIENT.request_region_fast = original_request

        self.assertGreater(counts["capture"], 5)
        self.assertGreater(counts["ocr"], 0)
        self.assertEqual(counts["failed"], 0)


if __name__ == "__main__":
    unittest.main()
