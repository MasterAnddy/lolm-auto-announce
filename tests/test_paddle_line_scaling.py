from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load_backend_without_model():
    backend_path = Path(__file__).resolve().parents[1] / "paddle_video_backend.py"
    spec = importlib.util.spec_from_file_location("wr_paddle_line_scaling_test", backend_path)
    backend = importlib.util.module_from_spec(spec)
    fake_paddle = types.ModuleType("paddleocr")
    fake_paddle.PaddleOCR = object
    assert spec.loader is not None
    with patch.dict(sys.modules, {"paddleocr": fake_paddle}):
        spec.loader.exec_module(backend)
    return backend


class PaddleLineScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = load_backend_without_model()

    @staticmethod
    def entries(scale: float, *, split: bool) -> list[dict]:
        entries = []
        for row, hero in enumerate(("Riven", "Karma")):
            center_y = (10 + row * 8) * scale
            fragments = (
                ((hero, 10, 25), ("Flash", 40, 25))
                if split else ((f"{hero}-Flash", 10, 55),)
            )
            for text, left, width in fragments:
                entries.append({
                    "text": text,
                    "ocr_score": 0.98,
                    "box": [
                        left * scale, center_y - 3 * scale,
                        (left + width) * scale, center_y + 3 * scale,
                    ],
                    "x": (left + width / 2) * scale,
                    "y": center_y,
                    "height": 6 * scale,
                })
        return entries

    def test_split_boxes_keep_separate_notification_rows_at_every_scale(self):
        for scale in (0.5, 1.0, 2.0, 4.0):
            with self.subTest(scale=scale):
                entries = self.entries(scale, split=True)
                lines = self.backend.group_entries(entries)
                self.assertEqual(
                    [line["text"] for line in lines],
                    ["Riven Flash", "Karma Flash"],
                )
                events, _raw = self.backend._parse_lines(entries, "test", language="en")
                consolidated = self.backend.consolidate_events(events)
                self.assertEqual(
                    [event["english"] for event in consolidated], ["Riven", "Karma"]
                )

    def test_same_spell_on_adjacent_rows_is_not_deduplicated_at_small_scale(self):
        for scale in (0.5, 1.0, 2.0, 4.0):
            with self.subTest(scale=scale):
                events, _raw = self.backend._parse_lines(
                    self.entries(scale, split=False), "test", language="en"
                )
                consolidated = self.backend.consolidate_events(events)
                self.assertEqual(
                    [event["english"] for event in consolidated], ["Riven", "Karma"]
                )
                self.assertTrue(all(event["spell"] == "闪现" for event in consolidated))

    def test_same_row_variants_still_merge_with_small_vertical_jitter(self):
        for scale in (0.5, 1.0, 2.0, 4.0):
            with self.subTest(scale=scale):
                first, second = self.entries(scale, split=True)[:2]
                second = {
                    **second,
                    "y": second["y"] + 2 * scale,
                    "box": [
                        second["box"][0], second["box"][1] + 2 * scale,
                        second["box"][2], second["box"][3] + 2 * scale,
                    ],
                }
                self.assertEqual(
                    [line["text"] for line in self.backend.group_entries([first, second])],
                    ["Riven Flash"],
                )
                event = {
                    "english": "Riven", "spell": "闪现", "line_y": 10 * scale,
                    "line_height": 6 * scale, "score": 0.95, "enemy_red": True,
                }
                retry = {**event, "line_y": 12 * scale, "score": 0.98}
                consolidated = self.backend.consolidate_events([event, retry])
                self.assertEqual(len(consolidated), 1)
                self.assertEqual(consolidated[0]["score"], 0.98)

    def test_small_cyan_notifications_do_not_gain_enemy_red_evidence(self):
        for scale in (0.5, 1.0, 2.0, 4.0):
            with self.subTest(scale=scale):
                # BGR cyan contains no enemy-red evidence. Geometry repairs
                # must not change the existing enemy/ally color safety gate.
                region = np.full(
                    (int(32 * scale), int(80 * scale), 3),
                    (220, 185, 20), dtype=np.uint8,
                )
                events, _raw = self.backend._parse_lines(
                    self.entries(scale, split=True), "test", region, language="en"
                )
                consolidated = self.backend.consolidate_events(events)
                self.assertEqual(
                    [event["english"] for event in consolidated], ["Riven", "Karma"]
                )
                self.assertTrue(all(event["enemy_red"] is False for event in consolidated))


if __name__ == "__main__":
    unittest.main()
