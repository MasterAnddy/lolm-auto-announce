from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw
from PySide6.QtCore import QRect

from hero_data import champions, hero_display_name

from app import (
    _loading_spell_boxes,
    _scoreboard_kda_rows,
    capture_looks_blank,
    logical_rect_to_capture_box,
    match_hero,
    match_scoreboard_hero,
    paddle_ocr_language,
    recognize,
    resolve_loading_enemy_row,
    select_layout,
    windows_ocr_language,
)


class ScreenCaptureTests(unittest.TestCase):
    def test_operator_enemy_row_override_is_authoritative(self):
        ambiguous = Image.new("RGB", (1000, 600), "black")
        self.assertEqual(resolve_loading_enemy_row(ambiguous, "top"), ("top", 1.0))
        self.assertEqual(resolve_loading_enemy_row(ambiguous, "bottom"), ("bottom", 1.0))

    def test_black_frame_is_reported_as_blank(self):
        self.assertTrue(capture_looks_blank(Image.new("RGB", (800, 450), "black")))

    def test_normal_game_like_frame_is_not_blank(self):
        image = Image.new("RGB", (800, 450), "#173d42")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 320, 180), fill="#d44b3f")
        draw.text((40, 60), "Flash", fill="white")
        self.assertFalse(capture_looks_blank(image))

    def test_qt_logical_selection_is_scaled_to_physical_pixels(self):
        class FakeScreen:
            @staticmethod
            def geometry():
                return QRect(1920, 2, 1536, 864)

            @staticmethod
            def devicePixelRatio():
                return 1.25

        box = logical_rect_to_capture_box(FakeScreen(), QRect(100, 100, 400, 200))
        self.assertEqual(box, (2045, 127, 500, 250))

    def test_scoreboard_rows_are_located_from_enemy_kda_slashes(self):
        words = []
        for center_y in (300, 410, 520, 630, 740):
            words.extend([
                {"text": "/", "x": 1420, "y": center_y - 10, "height": 20},
                {"text": "/", "x": 1460, "y": center_y - 10, "height": 20},
            ])
        words.extend([
            {"text": "/", "x": 400, "y": 290, "height": 20},
            {"text": "/", "x": 440, "y": 290, "height": 20},
        ])
        self.assertEqual(_scoreboard_kda_rows(words, 1920, 1080), [300, 410, 520, 630, 740])

    def test_scoreboard_accepts_first_row_above_old_twenty_percent_boundary(self):
        words = []
        for center_y in (190, 300, 410, 520, 630):
            words.extend([
                {"text": "/", "x": 1420, "y": center_y - 10, "height": 20},
                {"text": "/", "x": 1460, "y": center_y - 10, "height": 20},
            ])
        self.assertEqual(_scoreboard_kda_rows(words, 1920, 1080), [190, 300, 410, 520, 630])

    def test_scoreboard_infers_one_missing_kda_row(self):
        words = []
        for center_y in (190, 300, 520, 630):
            words.extend([
                {"text": "/", "x": 1420, "y": center_y - 10, "height": 20},
                {"text": "/", "x": 1460, "y": center_y - 10, "height": 20},
            ])
        inferred = _scoreboard_kda_rows(words, 1920, 1080)
        self.assertEqual([round(value) for value in inferred], [190, 300, 410, 520, 630])

    def test_scoreboard_accepts_compact_kda_when_slashes_become_ones(self):
        # Windows OCR output from a real 1942x910 Discord expanded-player
        # frame. The visible right-side values were 1/3/0, 1/2/0, 1/2/2,
        # 0/2/1 and 1/2/1, but the slash glyphs were all returned as ``1``.
        words = [
            {"text": text, "x": 1313, "y": center_y - 11, "height": 22}
            for text, center_y in zip(
                ("11310", "11210", "11212", "01211", "11211"),
                (222, 343, 464, 584, 705),
            )
        ]
        # Nearby gold must not create a sixth row.
        words.append({"text": "4,103", "x": 1507, "y": 213, "height": 21})

        self.assertEqual(
            [round(value) for value in _scoreboard_kda_rows(words, 1942, 910)],
            [222, 343, 464, 584, 705],
        )

    def test_scoreboard_supports_complete_english_hero_names(self):
        self.assertEqual(match_scoreboard_hero("SomePlayer Lee Sin")[1], "LeeSin")
        self.assertEqual(match_scoreboard_hero("Player Kha'Zix")[1], "Khazix")

    def test_loading_and_scoreboard_support_japanese_and_traditional_names(self):
        self.assertEqual(match_scoreboard_hero("スターガーディアン ジン")[1], "Jhin")
        self.assertEqual(match_scoreboard_hero("星光戰士 燼")[1], "Jhin")

    def test_every_official_hero_name_round_trips_in_every_supported_language(self):
        for language in ("zh-Hans", "zh-CN", "zh-Hant", "ja", "en"):
            for hero in champions():
                name = hero_display_name(hero, language)
                with self.subTest(language=language, hero=hero["english"], name=name):
                    localized, hero_id, confidence = match_scoreboard_hero(name, language)
                    self.assertEqual(hero_id, hero["english"])
                    self.assertEqual(localized, name)
                    self.assertGreaterEqual(confidence, 0.99)

    def test_english_fallback_does_not_match_inside_player_id(self):
        self.assertEqual(match_scoreboard_hero("Zedestiny")[1], "")

    def test_simplified_versions_share_ocr_engine_but_not_hero_names(self):
        self.assertEqual(paddle_ocr_language("zh-Hans"), "ch")
        self.assertEqual(paddle_ocr_language("zh-CN"), "ch")
        self.assertEqual(windows_ocr_language("zh-Hans"), "zh-Hans")
        self.assertEqual(windows_ocr_language("zh-CN"), "zh-Hans")
        self.assertEqual(match_hero("犽凝", "zh-Hans")[:2], ("犽凝", "Yone"))
        self.assertEqual(match_hero("永恩", "zh-CN")[:2], ("永恩", "Yone"))
        self.assertEqual(match_hero("永恩", "zh-Hans")[1], "")
        self.assertEqual(match_hero("犽凝", "zh-CN")[1], "")

    def test_every_selectable_language_uses_its_matching_ocr_models(self):
        expected = {
            "zh-Hans": ("zh-Hans", "ch"),
            "zh-CN": ("zh-Hans", "ch"),
            "zh-Hant": ("zh-Hant", "chinese_cht"),
            "en": ("en", "en"),
            "ja": ("ja", "japan"),
        }
        for language, (windows_language, paddle_language) in expected.items():
            with self.subTest(language=language):
                self.assertEqual(windows_ocr_language(language), windows_language)
                self.assertEqual(paddle_ocr_language(language), paddle_language)

    def test_loading_layouts_distinguish_4_3_16_9_and_ultrawide(self):
        self.assertEqual(select_layout(1920, 1440)["name"], "4:3")
        self.assertEqual(select_layout(1332, 735)["name"], "16:9")
        self.assertEqual(select_layout(1920, 1080)["name"], "16:9")
        self.assertEqual(select_layout(2048, 936)["name"], "宽屏")

    def test_locked_coordinate_profile_overrides_one_bad_frame_ratio(self):
        # A transient 4:3 crop from a phone stream must still use the locked
        # phone card coordinates during loading recognition.
        self.assertEqual(
            select_layout(990, 735, "phone_ultrawide")["name"],
            "宽屏",
        )
        self.assertEqual(
            select_layout(1554, 741, "ipad_4_3")["name"],
            "4:3",
        )

    def test_16_9_bottom_spell_boxes_follow_real_1332_by_735_capture(self):
        boxes = _loading_spell_boxes(
            1332,
            735,
            [SimpleNamespace(slot=slot) for slot in range(5, 10)],
        )
        self.assertEqual(boxes[5], [(125, 669, 148, 692), (148, 669, 171, 692)])
        self.assertEqual(boxes[9], [(966, 670, 987, 691), (988, 670, 1009, 691)])

    def test_two_row_loading_recognizes_all_ten_cards_in_every_supported_language(self):
        hero_ids = [
            "Garen", "LeeSin", "Ahri", "Jinx", "Soraka",
            "Aatrox", "Kayn", "Akali", "Kaisa", "Rakan",
        ]
        heroes = {hero["english"]: hero for hero in champions()}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "loading.png"
            Image.new("RGB", (1000, 600), "#182132").save(path)
            for language in ("zh-Hans", "zh-CN", "zh-Hant", "ja", "en"):
                names = [hero_display_name(heroes[hero_id], language) for hero_id in hero_ids]

                def fake_ocr(directory, _language):
                    details = {}
                    for image_path in Path(directory).glob("*.png"):
                        index = int(image_path.name[:2])
                        name = names[index]
                        details[image_path.name] = {
                            "text": name,
                            "confidence": 0.98,
                            "source": "mock",
                            "items": [{"text": name, "confidence": 0.98}],
                        }
                    return details

                with self.subTest(language=language, names=names):
                    with patch("app.run_selected_ocr_details", side_effect=fake_ocr):
                        results = recognize(str(path), language)
                    self.assertEqual([result.english for result in results], hero_ids)
                    self.assertTrue(all(result.confidence >= 0.97 for result in results))

    def test_loading_enemy_row_uses_card_border_color_not_language(self):
        image = Image.new("RGB", (1000, 600), "#101820")
        draw = ImageDraw.Draw(image)
        layout = select_layout(*image.size)
        for left_ratio, right_ratio in layout["x_ranges"]:
            right = int(image.width * right_ratio)
            top, bottom = (
                int(image.height * layout["frame_y"][0][0]),
                int(image.height * layout["frame_y"][0][1]),
            )
            draw.line((right, top, right, bottom), fill=(220, 40, 35), width=5)

        side, confidence = resolve_loading_enemy_row(image)

        self.assertEqual(side, "top")
        self.assertGreaterEqual(confidence, 0.60)


if __name__ == "__main__":
    unittest.main()
