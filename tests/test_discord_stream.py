from __future__ import annotations

import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from discord_stream import (
    _loading_card_grid_score,
    _windows_ocr,
    DiscordChannelStore,
    DiscordStreamWorker,
    DiscordWindow,
    chat_region_for_viewport,
    classify_stream_device_size,
    classify_stream_frame,
    draft_selection_visual_score,
    draft_interface_evidence,
    hero_ids_in_text,
    is_definite_loading_observation,
    is_uncertain_loading_observation,
    locate_skill_hud_anchor,
    locate_stream_viewport,
    normalize_stream_screenshot,
    promote_loading_after_draft,
    scan_discord_stream_windows,
    StreamDeviceTracker,
    stage_ocr_needs_refresh,
    trim_discord_call_tiles,
    trim_discord_focus_header,
    trim_discord_side_panel,
    trim_stream_letterbox,
)
from hero_data import champions, hero_display_name


class DiscordChannelStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "discord_channels.json"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_multiple_named_profiles_and_selection_are_persisted(self) -> None:
        store = DiscordChannelStore(self.path)
        first = store.upsert({
            "name": "主服务器",
            "guild_id": "111111",
            "stream_channel_id": "222222",
            "voice_channel_id": "333333",
            "confirmation_channel_id": "777777",
        })
        second = store.upsert({
            "name": "备用服务器",
            "guild_id": "444444",
            "stream_channel_id": "555555",
            "voice_channel_id": "666666",
            "title_hint": "常规",
        })
        self.assertEqual(store.selected_profile_id, second.id)
        self.assertTrue(store.select(first.id))

        restored = DiscordChannelStore(self.path)
        self.assertEqual([item.name for item in restored.profiles], ["主服务器", "备用服务器"])
        self.assertEqual(restored.selected_profile_id, first.id)
        self.assertEqual(restored.selected.voice_channel_id, "333333")
        self.assertEqual(restored.selected.stream_channel_id, "333333")
        self.assertEqual(restored.selected.confirmation_channel_id, "777777")

    def test_channel_ids_must_be_numeric_and_token_is_not_a_profile_field(self) -> None:
        store = DiscordChannelStore(self.path)
        with self.assertRaisesRegex(ValueError, "直播与语音频道 ID"):
            store.upsert({"name": "错误", "stream_channel_id": "not-a-number"})
        with self.assertRaisesRegex(ValueError, "远程确认频道 ID"):
            store.upsert({"name": "错误", "confirmation_channel_id": "not-a-number"})
        profile = store.upsert({"name": "安全配置", "bot_token": "must-not-be-saved"})
        self.assertFalse(hasattr(profile, "bot_token"))
        self.assertNotIn("must-not-be-saved", self.path.read_text(encoding="utf-8"))

    def test_existing_single_voice_channel_can_be_migrated(self) -> None:
        store = DiscordChannelStore(self.path)
        store.migrate_voice_channel("998877")
        self.assertEqual(len(store.profiles), 1)
        self.assertEqual(store.selected.voice_channel_id, "998877")

    def test_voice_channel_is_the_default_stream_channel(self) -> None:
        store = DiscordChannelStore(self.path)
        profile = store.upsert({
            "name": "同一频道直播和语音",
            "guild_id": "112233",
            "voice_channel_id": "445566",
            "stream_channel_id": "",
        })

        self.assertEqual(profile.voice_channel_id, "445566")
        self.assertEqual(profile.stream_channel_id, "445566")
        restored = DiscordChannelStore(self.path)
        self.assertEqual(restored.selected.stream_channel_id, "445566")

    def test_legacy_distinct_channels_are_normalized_to_the_voice_channel(self) -> None:
        store = DiscordChannelStore(self.path)
        profile = store.upsert({
            "name": "旧配置",
            "guild_id": "112233",
            "stream_channel_id": "445566",
            "voice_channel_id": "778899",
        })

        self.assertEqual(profile.channel_id, "778899")
        self.assertEqual(profile.stream_channel_id, "778899")
        self.assertEqual(profile.voice_channel_id, "778899")


class DiscordStreamVisionTests(unittest.TestCase):
    @staticmethod
    def textured_stream() -> Image.Image:
        random = np.random.default_rng(4)
        canvas = np.full((720, 1200, 3), 18, dtype=np.uint8)
        canvas[80:600, 300:1100] = random.integers(10, 245, (520, 800, 3), dtype=np.uint8)
        return Image.fromarray(canvas, "RGB")

    def test_locates_large_landscape_video_to_right_of_discord_navigation(self) -> None:
        box, confidence = locate_stream_viewport(self.textured_stream())
        self.assertIsNotNone(box)
        x, y, width, height = box
        self.assertLess(abs(x - 300), 40)
        self.assertLess(abs(y - 80), 40)
        self.assertGreater(width, 760)
        self.assertGreater(height, 490)
        self.assertGreater(confidence, 0.60)

    def test_expanded_discord_stream_keeps_the_game_left_edge(self) -> None:
        random = np.random.default_rng(45)
        canvas = np.full((720, 1200, 3), 16, dtype=np.uint8)
        # Discord focus/expand mode: a thin top title row remains, while the
        # actual video starts at the window's left edge and fills the rest.
        canvas[54:690] = random.integers(
            18, 225, (636, 1200, 3), dtype=np.uint8,
        )

        box, confidence = locate_stream_viewport(Image.fromarray(canvas, "RGB"))

        self.assertIsNotNone(box)
        assert box is not None
        self.assertLessEqual(box[0], 5)
        self.assertLess(abs(box[1] - 54), 40)
        self.assertGreater(box[2], 1180)
        self.assertGreater(box[3], 650)
        self.assertGreater(confidence, 0.70)

    def test_expanded_discord_title_is_removed_before_device_classification(self) -> None:
        random = np.random.default_rng(46)
        canvas = np.zeros((720, 1200, 3), dtype=np.uint8)
        # Low-saturation Discord title glyphs above a short black gutter.
        canvas[22:39, 35:190] = (205, 205, 205)
        canvas[54:] = random.integers(18, 225, (666, 1200, 3), dtype=np.uint8)

        cropped, removed = trim_discord_focus_header(
            Image.fromarray(canvas, "RGB"),
            focus_mode=True,
        )

        self.assertGreaterEqual(removed, 48)
        self.assertLessEqual(removed, 60)
        self.assertEqual(cropped.size, (1200, 720 - removed))

    def test_focus_header_trim_is_disabled_for_normal_embedded_video(self) -> None:
        canvas = np.zeros((600, 1000, 3), dtype=np.uint8)
        canvas[20:40, 30:180] = (220, 220, 220)

        cropped, removed = trim_discord_focus_header(
            Image.fromarray(canvas, "RGB"),
            focus_mode=False,
        )

        self.assertEqual(removed, 0)
        self.assertEqual(cropped.size, (1000, 600))

    def test_dark_draft_component_expands_to_the_full_discord_video_container(self) -> None:
        random = np.random.default_rng(5)
        canvas = np.full((720, 1200, 3), 12, dtype=np.uint8)
        # Only the central champion catalog is textured; the in-game player
        # rail to its right is intentionally flat/dark.
        canvas[90:590, 300:825] = random.integers(
            18, 220, (500, 525, 3), dtype=np.uint8,
        )

        box, _confidence = locate_stream_viewport(Image.fromarray(canvas, "RGB"))

        self.assertIsNotNone(box)
        assert box is not None
        self.assertLess(abs(box[0] - 300), 45)
        self.assertGreater(box[2], 830)

    def test_embedded_stream_is_separated_from_busy_navigation_and_text_chat(self) -> None:
        random = np.random.default_rng(20260815)
        canvas = np.full((830, 1550, 3), 18, dtype=np.uint8)
        # Busy but neutral Discord navigation and text-chat rails touch the
        # player container on both sides. A texture-only connected component
        # merges all three and incorrectly returns the entire Discord window.
        left_gray = random.integers(18, 112, (801, 375), dtype=np.uint8)
        canvas[29:, :375] = np.repeat(left_gray[:, :, None], 3, axis=2)
        right_gray = random.integers(20, 105, (801, 230), dtype=np.uint8)
        canvas[29:, 1320:] = np.repeat(right_gray[:, :, None], 3, axis=2)
        # The shared phone game is bottom-aligned inside a black call player.
        canvas[320:770, 375:1320] = random.integers(
            18, 225, (450, 945, 3), dtype=np.uint8,
        )

        box, confidence = locate_stream_viewport(Image.fromarray(canvas, "RGB"))

        self.assertIsNotNone(box)
        assert box is not None
        self.assertLessEqual(abs(box[0] - 375), 45)
        self.assertLessEqual(abs(box[1] - 320), 45)
        self.assertGreaterEqual(box[2], 900)
        self.assertLessEqual(box[2], 1010)
        self.assertGreaterEqual(box[3], 410)
        self.assertGreater(confidence, 0.62)

    def test_stage_ocr_falls_back_when_selected_windows_language_is_unavailable(self) -> None:
        image = Image.new("RGB", (640, 360), "#182132")
        unavailable = subprocess.CalledProcessError(1, "powershell.exe")
        fallback = SimpleNamespace(stdout='[{"text":"敵方正在選擇"}]')

        with patch("discord_stream.subprocess.run", side_effect=[unavailable, fallback]) as run:
            text = _windows_ocr(image, "zh-Hant")

        self.assertEqual(text, "敵方正在選擇")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args[0][-1], "zh-Hant")
        self.assertEqual(run.call_args_list[1].args[0][-1], "zh-Hans")

    def test_stage_ocr_uses_english_fallback_when_selected_model_returns_no_stage_signal(self) -> None:
        image = Image.new("RGB", (640, 360), "#182132")
        weak_selected = SimpleNamespace(stdout='[{"text":"19 プレイヤー"}]')
        english_action = SimpleNamespace(stdout='[{"text":"OPPONENTS PICKING 19"}]')

        with patch("discord_stream.subprocess.run", side_effect=[weak_selected, english_action]) as run:
            text = _windows_ocr(image, "ja")

        self.assertIn("19 プレイヤー", text)
        self.assertIn("OPPONENTS PICKING 19", text)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args[0][-1], "ja")
        self.assertEqual(run.call_args_list[1].args[0][-1], "en")

    def test_scans_all_discord_windows_instead_of_trusting_the_largest(self) -> None:
        blank = Image.new("RGB", (1200, 720), "#101116")
        stream = self.textured_stream()
        wrong_largest = DiscordWindow(101, "Discord", "Discord.exe", (0, 0, 1250, 760))
        actual_stream = DiscordWindow(202, "直播弹出窗口", "Discord.exe", (0, 0, 1200, 720))

        def captured(window):
            return blank if window.hwnd == wrong_largest.hwnd else stream

        with (
            patch("discord_stream.list_discord_windows", return_value=[wrong_largest, actual_stream]),
            patch("discord_stream.print_window", side_effect=captured),
            patch("discord_stream.screen_window", side_effect=captured),
        ):
            windows, selected, _all_occluded = scan_discord_stream_windows()

        self.assertEqual(len(windows), 2)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.window.hwnd, actual_stream.hwnd)

    def test_chat_region_tracks_the_middle_left_of_stream(self) -> None:
        self.assertEqual(chat_region_for_viewport((100, 50, 1000, 500)), (120, 350, 310, 90))

    def test_device_type_is_chosen_before_coordinate_profile(self) -> None:
        ipad = classify_stream_device_size(975, 733)
        cropped_ipad = classify_stream_device_size(1242, 799)
        phone = classify_stream_device_size(1286, 610)

        self.assertEqual(ipad["type"], "ipad")
        self.assertEqual(cropped_ipad["type"], "ipad")
        self.assertEqual(phone["type"], "phone")
        self.assertEqual(ipad["label"], "iPad直播")
        self.assertEqual(cropped_ipad["coordinate_profile"], "ipad_4_3")
        self.assertEqual(phone["label"], "手机直播")
        self.assertEqual(ipad["coordinate_profile"], "ipad_4_3")
        self.assertEqual(phone["coordinate_profile"], "phone_ultrawide")
        self.assertEqual(phone["resolution"], "1286×610")

    def test_device_tracker_does_not_flip_after_three_bad_crops(self) -> None:
        tracker = StreamDeviceTracker()
        for _index in range(3):
            result = tracker.update(1554, 741)
        self.assertTrue(result["device_confirmed"])
        self.assertEqual(result["effective_device_type"], "phone")

        # This was enough to flip the old worker from phone to iPad.
        for _index in range(3):
            result = tracker.update(990, 735)

        self.assertEqual(result["effective_device_type"], "phone")
        self.assertEqual(result["effective_coordinate_profile"], "phone_ultrawide")
        self.assertEqual(result["contrary_device_frames"], 3)

    def test_device_tracker_can_switch_after_sustained_physical_change(self) -> None:
        tracker = StreamDeviceTracker()
        for _index in range(3):
            tracker.update(1554, 741)

        for _index in range(StreamDeviceTracker.SWITCH_DEVICE_FRAMES):
            result = tracker.update(1024, 768)

        self.assertTrue(result["device_changed"])
        self.assertEqual(result["effective_device_type"], "ipad")
        self.assertEqual(result["effective_coordinate_profile"], "ipad_4_3")

    def test_device_tracker_holds_last_answer_in_uncertainty_band(self) -> None:
        tracker = StreamDeviceTracker()
        for _index in range(3):
            tracker.update(1024, 768)

        for _index in range(30):
            result = tracker.update(1600, 1000)  # 1.60 is deliberately ambiguous.

        self.assertEqual(result["effective_device_type"], "ipad")
        self.assertEqual(result["contrary_device_frames"], 0)

    def test_chat_region_width_is_bounded_by_video_height_on_wide_devices(self) -> None:
        regular = chat_region_for_viewport((0, 0, 975, 732))
        ultrawide = chat_region_for_viewport((0, 0, 1604, 732))

        self.assertEqual(regular[2], 429)
        self.assertEqual(ultrawide[2], int(732 * 0.62))

    def test_skill_message_region_tracks_the_gold_shop_hud(self) -> None:
        # Use a true 16:9 phone surface.  Discord-cropped iPad feeds can reach
        # about 1.55-1.60:1 and must no longer be treated as phones.
        canvas = np.full((600, 1067, 3), (32, 76, 58), dtype=np.uint8)
        # Synthetic version of the supplied HUD crop: a near-square dark panel,
        # bright rectangular border and a gold/orange coin in its upper half.
        canvas[60:134, 25:99] = (15, 24, 27)
        canvas[60:63, 25:99] = (132, 148, 126)
        canvas[131:134, 25:99] = (132, 148, 126)
        canvas[60:134, 25:28] = (132, 148, 126)
        canvas[60:134, 96:99] = (132, 148, 126)
        yy, xx = np.ogrid[:600, :1067]
        coin = (xx - 62) ** 2 + (yy - 91) ** 2 <= 22 ** 2
        canvas[coin] = (218, 158, 37)

        anchor = locate_skill_hud_anchor(Image.fromarray(canvas, "RGB"))
        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertLessEqual(abs(anchor[0] - 25), 5)
        self.assertLessEqual(abs(anchor[1] - 60), 5)

        region = chat_region_for_viewport((100, 50, 1067, 600), anchor)
        expected_margin = max(2, int(round(anchor[3] * 0.04)))
        self.assertEqual(
            region[1],
            50 + anchor[1] + anchor[3] + expected_margin,
        )
        self.assertEqual(region[2], int(600 * 0.62))

    def test_phone_anchor_region_covers_real_skill_message_band(self) -> None:
        # Current real Discord phone frame.  The user-marked skill notification
        # band is x=121..529, y=406..523 in the normalized 1536×766 game image.
        region = chat_region_for_viewport(
            (0, 0, 1536, 766),
            (130, 315, 87, 88),
            "phone",
        )

        rx, ry, rw, rh = region
        self.assertLessEqual(rx, 121)
        self.assertLessEqual(ry, 406 + 2)
        self.assertGreaterEqual(rx + rw, 529)
        self.assertGreaterEqual(ry + rh, 523)
        self.assertLess(ry + rh, 560)  # Do not drift down over the joystick.

    def test_ipad_anchor_region_also_starts_immediately_below_hud(self) -> None:
        # iPad uses a different width/height profile, but its skill messages are
        # likewise directly below the shop row.  It must not retain the former
        # frame-relative 29% or 5%-of-height vertical offsets.
        anchor = (24, 205, 55, 55)
        region = chat_region_for_viewport(
            (0, 0, 975, 732),
            anchor,
            "ipad",
        )

        expected_y = anchor[1] + anchor[3] + max(2, int(round(anchor[3] * 0.04)))
        self.assertEqual(region[1], expected_y)
        self.assertEqual(region[2], int(975 * 0.44))
        self.assertEqual(region[3], int(732 * 0.20))

    def test_phone_gold_shop_anchor_can_be_below_the_tall_minimap(self) -> None:
        canvas = np.full((740, 1554, 3), (30, 68, 54), dtype=np.uint8)
        # Real landscape-phone layout: the minimap occupies the upper-left
        # third and the gold/shop square begins around 43% of frame height.
        canvas[315:402, 139:226] = (13, 22, 26)
        canvas[315:319, 139:226] = (142, 154, 126)
        canvas[398:402, 139:226] = (142, 154, 126)
        canvas[315:402, 139:143] = (142, 154, 126)
        canvas[315:402, 222:226] = (142, 154, 126)
        yy, xx = np.ogrid[:740, :1554]
        coin = (xx - 182) ** 2 + (yy - 350) ** 2 <= 24 ** 2
        canvas[coin] = (224, 163, 38)

        anchor = locate_skill_hud_anchor(
            Image.fromarray(canvas, "RGB"),
            "phone",
        )

        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertLessEqual(abs(anchor[0] - 139), 6)
        self.assertLessEqual(abs(anchor[1] - 315), 6)

    def test_full_screen_item_shop_card_is_not_used_as_skill_hud_anchor(self) -> None:
        canvas = np.full((766, 1536, 3), (10, 17, 24), dtype=np.uint8)
        # A gold-accented, dark item card in the full-screen shop.  Its geometry
        # matches the false live anchor observed at x=442, but it is far too far
        # right to be the minimap-attached gold HUD.
        canvas[171:240, 442:499] = (12, 20, 24)
        canvas[171:174, 442:499] = (135, 149, 125)
        canvas[237:240, 442:499] = (135, 149, 125)
        canvas[171:240, 442:445] = (135, 149, 125)
        canvas[171:240, 496:499] = (135, 149, 125)
        yy, xx = np.ogrid[:766, :1536]
        coin = (xx - 470) ** 2 + (yy - 198) ** 2 <= 16 ** 2
        canvas[coin] = (224, 163, 38)

        anchor = locate_skill_hud_anchor(
            Image.fromarray(canvas, "RGB"),
            "phone",
        )

        self.assertIsNone(anchor)

    def test_optional_discord_chat_panel_is_removed_dynamically(self) -> None:
        random = np.random.default_rng(15)
        canvas = np.zeros((620, 1240, 3), dtype=np.uint8)
        canvas[:, :980] = random.integers(
            18, 225, (620, 980, 3), dtype=np.uint8,
        )
        canvas[:, 980:] = (26, 26, 30)
        # Chat messages leave small text/avatar details over Discord's broad,
        # neutral background without turning it into video-like texture.
        for top in (38, 150, 286, 430, 535):
            canvas[top:top + 64, 980:1240] = (36, 36, 41)
            canvas[top + 7:top + 13, 1040:1170] = (145, 151, 160)

        trimmed, retained_width = trim_discord_side_panel(Image.fromarray(canvas, "RGB"))

        self.assertLessEqual(abs(retained_width - 980), 4)
        self.assertEqual(trimmed.size, (retained_width, 620))

    def test_flat_in_game_player_rail_is_not_trimmed_as_discord_chat(self) -> None:
        random = np.random.default_rng(151)
        canvas = random.integers(18, 225, (620, 1240, 3), dtype=np.uint8)
        canvas[:, 980:] = (26, 26, 30)
        # Five evenly spaced in-game player slots over one flat rail.
        for center_y in (75, 190, 305, 420, 535):
            yy, xx = np.ogrid[:620, :1240]
            circle = (xx - 1130) ** 2 + (yy - center_y) ** 2 <= 31 ** 2
            canvas[circle] = (239, 239, 241)

        trimmed, retained_width = trim_discord_side_panel(Image.fromarray(canvas, "RGB"))

        self.assertEqual(retained_width, 1240)
        self.assertEqual(trimmed.size, (1240, 620))

    def test_normal_game_without_discord_chat_panel_is_not_cropped(self) -> None:
        random = np.random.default_rng(16)
        frame = Image.fromarray(
            random.integers(18, 225, (620, 1100, 3), dtype=np.uint8),
            "RGB",
        )

        trimmed, retained_width = trim_discord_side_panel(frame)

        self.assertEqual(retained_width, 1100)
        self.assertEqual(trimmed.size, frame.size)

    def test_discord_participant_tiles_are_trimmed_below_mobile_stream(self) -> None:
        random = np.random.default_rng(17)
        canvas = np.zeros((740, 800, 3), dtype=np.uint8)
        canvas[:560] = random.integers(8, 210, (560, 800, 3), dtype=np.uint8)
        canvas[560:582] = 2
        for left, right, color in ((12, 258, 66), (270, 518, 112), (530, 788, 148)):
            canvas[592:728, left:right] = color
            canvas[615:690, left + 48:right - 48] = random.integers(
                20, 235, (75, right - left - 96, 3), dtype=np.uint8
            )

        trimmed, retained_height = trim_discord_call_tiles(Image.fromarray(canvas, "RGB"))

        self.assertGreaterEqual(retained_height, 550)
        self.assertLessEqual(retained_height, 590)
        self.assertEqual(trimmed.size, (800, retained_height))

    def test_loading_progress_footer_is_not_mistaken_for_participant_tiles(self) -> None:
        random = np.random.default_rng(18)
        canvas = random.integers(24, 210, (733, 975, 3), dtype=np.uint8)
        canvas[645:] = (13, 18, 20)
        canvas[718:723, 80:895] = (218, 232, 239)

        trimmed, retained_height = trim_discord_call_tiles(Image.fromarray(canvas, "RGB"))

        self.assertEqual(retained_height, 733)
        self.assertEqual(trimmed.size, (975, 733))

    def test_black_letterbox_is_removed_before_normalized_recognition(self) -> None:
        random = np.random.default_rng(23)
        canvas = np.zeros((660, 960, 3), dtype=np.uint8)
        canvas[23:646, 59:872] = random.integers(
            28, 225, (623, 813, 3), dtype=np.uint8,
        )

        trimmed, box = trim_stream_letterbox(Image.fromarray(canvas, "RGB"))

        self.assertLessEqual(abs(box[0] - 59), 2)
        self.assertLessEqual(abs(box[1] - 23), 2)
        self.assertLessEqual(abs(box[2] - 813), 4)
        self.assertLessEqual(abs(box[3] - 623), 4)
        self.assertEqual(trimmed.size, (box[2], box[3]))

    def test_thin_discord_scrollbar_does_not_preserve_a_wide_black_side_bar(self) -> None:
        random = np.random.default_rng(24)
        canvas = np.zeros((720, 1445, 3), dtype=np.uint8)
        canvas[:, :974] = random.integers(
            24, 220, (720, 974, 3), dtype=np.uint8,
        )
        # Exact failure shape from the English live frame: a detached bright
        # strip at the outer window edge beyond hundreds of black pixels.
        canvas[:, 1437:] = 242

        trimmed, box = trim_stream_letterbox(Image.fromarray(canvas, "RGB"))

        self.assertLessEqual(abs(box[0]), 2)
        self.assertLessEqual(abs(box[2] - 974), 3)
        self.assertEqual(trimmed.width, box[2])

    def test_letterbox_trimmer_keeps_normal_full_frame(self) -> None:
        random = np.random.default_rng(31)
        frame = Image.fromarray(
            random.integers(22, 230, (540, 960, 3), dtype=np.uint8),
            "RGB",
        )

        trimmed, box = trim_stream_letterbox(frame)

        self.assertEqual(box, (0, 0, 960, 540))
        self.assertEqual(trimmed.size, frame.size)

    def test_manual_stream_screenshot_removes_call_tiles_and_letterbox(self) -> None:
        random = np.random.default_rng(42)
        canvas = np.zeros((760, 920, 3), dtype=np.uint8)
        canvas[20:590, 55:865] = random.integers(
            25, 230, (570, 810, 3), dtype=np.uint8,
        )
        canvas[590:610] = 2
        for left, right, color in ((20, 295, 72), (310, 600, 108), (615, 900, 145)):
            canvas[620:748, left:right] = color
            canvas[645:720, left + 45:right - 45] = random.integers(
                20, 235, (75, right - left - 90, 3), dtype=np.uint8,
            )

        normalized = normalize_stream_screenshot(Image.fromarray(canvas, "RGB"))

        self.assertLess(normalized.width, 850)
        self.assertGreater(normalized.width, 790)
        self.assertLess(normalized.height, 590)
        self.assertGreater(normalized.height, 550)

    def test_explicit_words_classify_queue_loading_game_scoreboard_and_result(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")
        cases = {
            "正在匹配，预计等待 00:20": "queue",
            "准备阶段，队伍配置": "draft",
            "LOADING": "loading",
            "召唤师技能已就绪": "game",
            "9/7/10  13/4/5  5/6/3  5/7/6  1/6/23": "scoreboard",
            "VICTORY · CONTINUE": "result",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                result = classify_stream_frame(image, text)
                self.assertEqual(result["screen_type"], expected)
                self.assertGreaterEqual(result["confidence"], 0.68)

    def test_busy_animated_lobby_without_shop_hud_does_not_start_game_monitor(self) -> None:
        random = np.random.default_rng(20260815)
        current = Image.fromarray(
            random.integers(18, 225, (720, 1280, 3), dtype=np.uint8),
            "RGB",
        )
        previous = Image.fromarray(
            random.integers(18, 225, (720, 1280, 3), dtype=np.uint8),
            "RGB",
        )

        result = classify_stream_frame(current, "", previous)

        self.assertEqual(result["game_hud_anchor"], [])
        self.assertNotEqual(result["screen_type"], "game")
        self.assertLess(result["scores"]["game"], 0.54)

    def test_state_phrases_cover_every_selectable_language(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")
        phrases = {
            "zh-Hans": {
                "queue": "正在匹配 预计等待", "draft": "准备阶段 队伍配置",
                "loading": "加载中", "game": "召唤师技能 回城", "result": "胜利 继续",
            },
            "zh-CN": {
                "queue": "正在匹配 预计等待", "draft": "准备阶段 队伍配置",
                "loading": "加载中", "game": "召唤师技能 回城", "result": "胜利 继续",
            },
            "zh-Hant": {
                "queue": "配對中 尋找對局", "draft": "選擇英雄 準備階段",
                "loading": "載入中", "game": "召喚師技能 回城", "result": "勝利 繼續",
            },
            "ja": {
                "queue": "マッチング 対戦を検索", "draft": "チャンピオン選択 準備段階",
                "loading": "ロード中", "game": "サモナースペル リコール", "result": "勝利 リザルト",
            },
            "en": {
                "queue": "MATCHING ESTIMATED TIME", "draft": "CHAMPION SELECT PREPARATION PHASE",
                "loading": "LOADING", "game": "RECALL DRAGON", "result": "VICTORY CONTINUE",
            },
        }
        for language, states in phrases.items():
            for expected, text in states.items():
                with self.subTest(language=language, expected=expected, text=text):
                    result = classify_stream_frame(image, text, language=language)
                    self.assertEqual(result["screen_type"], expected)
                    self.assertGreaterEqual(result["confidence"], 0.68)

    def test_corrupted_preparation_text_wins_over_loading_layout(self) -> None:
        random = np.random.default_rng(23)
        image = Image.fromarray(
            random.integers(0, 235, (720, 1280, 3), dtype=np.uint8),
            "RGB",
        )

        # Exact corruption observed in the user's Discord stream: Windows OCR
        # dropped 备 and read 阶 as 骱, producing only “准 骱 段”.
        result = classify_stream_frame(image, "准 骱 段 3")

        self.assertEqual(result["screen_type"], "draft")
        self.assertGreaterEqual(result["confidence"], 0.90)

    def test_current_english_pick_and_ban_titles_are_strong_draft_evidence(self) -> None:
        # The random portrait-heavy texture intentionally resembles the real
        # English selection grid that was previously called a loading screen.
        random = np.random.default_rng(71)
        image = Image.fromarray(
            random.integers(0, 235, (720, 1280, 3), dtype=np.uint8),
            "RGB",
        )
        phrases = (
            "OPPONENTS PICKING 19 AMBESSA ZERI JARVAN IV",
            "YOUR TEAM IS PICKING 12 ZERI SMOLDER JINX XAYAH DRAVEN",
            "BANNING PHASE BARON LANE SUPPORT",
            "YOUR POSITION SUPPORT SWITCH PICK ORDER",
        )

        for text in phrases:
            with self.subTest(text=text):
                result = classify_stream_frame(image, text, language="en")
                self.assertEqual(result["screen_type"], "draft")
                self.assertEqual(result["loading_layout"], "")
                self.assertGreaterEqual(result["confidence"], 0.96)

    def test_live_pick_action_titles_are_strong_in_every_selectable_language(self) -> None:
        random = np.random.default_rng(72)
        image = Image.fromarray(
            random.integers(0, 235, (720, 1280, 3), dtype=np.uint8),
            "RGB",
        )
        phrases = {
            "zh-Hans": "敌方选择英雄 19",
            "zh-CN": "对手正在禁用 19",
            "zh-Hant": "敵方選擇英雄 19",
            "ja": "敵チームがピック中 19",
            "en": "OPPONENTS PICKING 19",
        }

        for language, text in phrases.items():
            with self.subTest(language=language, text=text):
                result = classify_stream_frame(image, text, language=language)
                self.assertEqual(result["screen_type"], "draft")
                self.assertEqual(result["loading_layout"], "")
                self.assertGreaterEqual(result["confidence"], 0.96)

    def test_preparation_titles_beat_loading_like_geometry_in_every_language(self) -> None:
        random = np.random.default_rng(73)
        canvas = np.full((360, 640, 3), 18, dtype=np.uint8)
        # Deliberately paint all ten normalized loading cells with texture. The
        # OCR title still belongs to the currently visible preparation frame
        # and must remain authoritative until stage OCR refreshes.
        for row_top, row_bottom in ((18, 172), (188, 342)):
            for column in range(5):
                left = int((0.055 + column * 0.17) * 640)
                right = int((0.225 + column * 0.17) * 640)
                canvas[row_top:row_bottom, left:right] = random.integers(
                    10, 245, (row_bottom - row_top, right - left, 3), dtype=np.uint8,
                )
        image = Image.fromarray(canvas, "RGB")
        phrases = {
            "zh-Hans": "准备阶段",
            "zh-CN": "队伍配置",
            "zh-Hant": "準備階段",
            "ja": "チャンピオン選択 準備段階",
            "en": "PREPARATION PHASE",
        }

        for language, text in phrases.items():
            with self.subTest(language=language, text=text):
                result = classify_stream_frame(image, text, language=language)
                self.assertEqual(result["screen_type"], "draft")
                self.assertTrue(result["draft_text_strong"])
                self.assertEqual(result["loading_layout"], "")
                self.assertGreaterEqual(result["confidence"], 0.96)

    def test_names_without_two_row_structure_do_not_become_loading(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")

        result = classify_stream_frame(
            image,
            "YUUMI  TestPlayerAlpha  ZERI  TestPlayerBeta  GAREN  AHRI  LEE SIN",
        )

        self.assertNotEqual(result["screen_type"], "loading")
        self.assertLess(result["loading_layout_score"], 0.75)

    def test_roster_names_alone_never_trigger_loading_in_any_selectable_language(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")
        hero_ids = ("Garen", "LeeSin", "Ahri", "Jinx", "Soraka")
        heroes = {hero["english"]: hero for hero in champions()}

        for language in ("zh-Hans", "zh-CN", "zh-Hant", "ja", "en"):
            text = "  ".join(hero_display_name(heroes[hero_id], language) for hero_id in hero_ids)
            with self.subTest(language=language, text=text):
                self.assertEqual(hero_ids_in_text(text, language), set(hero_ids))
                result = classify_stream_frame(image, text, language=language)
                self.assertNotEqual(result["screen_type"], "loading")
                self.assertLess(result["loading_layout_score"], 0.75)

    def test_draft_role_and_ban_labels_override_visible_champion_names(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")

        result = classify_stream_frame(
            image,
            "DRAGON LANE SUPPORT ALLY BANS YUUMI ZERI GAREN AHRI LEE SIN",
        )

        self.assertEqual(result["screen_type"], "draft")
        self.assertEqual(result["loading_layout"], "")
        self.assertGreaterEqual(result["confidence"], 0.92)

    def test_mixed_locale_lane_labels_are_still_draft_evidence(self) -> None:
        text = "巴龙路 飞龙路 打野 玩家2 玩家4 玩家5"

        for selected_language in ("zh-Hans", "zh-CN", "zh-Hant", "ja", "en"):
            with self.subTest(selected_language=selected_language):
                self.assertGreaterEqual(
                    draft_interface_evidence(text, selected_language),
                    2,
                )

    def test_draft_labels_override_roster_names_in_every_selectable_language(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")
        labels = {
            "zh-Hans": "双人路 辅助 我方禁用英雄",
            "zh-CN": "双人路 辅助 我方禁用英雄",
            "zh-Hant": "雙人路 輔助 我方禁用英雄",
            "ja": "ドラゴンレーン サポート 味方のBAN",
            "en": "DRAGON LANE SUPPORT ALLY BANS",
        }
        heroes = {hero["english"]: hero for hero in champions()}

        for language, interface_text in labels.items():
            roster = " ".join(
                hero_display_name(heroes[hero_id], language)
                for hero_id in ("Garen", "LeeSin", "Ahri", "Jinx", "Soraka")
            )
            text = f"{interface_text} {roster}"
            with self.subTest(language=language, text=text):
                self.assertGreaterEqual(draft_interface_evidence(text, language), 2)
                result = classify_stream_frame(image, text, language=language)
                self.assertEqual(result["screen_type"], "draft")
                self.assertEqual(result["loading_layout"], "")
                self.assertGreaterEqual(result["confidence"], 0.92)

    def test_two_champion_names_are_not_enough_to_call_normal_game_loading(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")

        result = classify_stream_frame(image, "YUUMI ZERI")

        self.assertNotEqual(result["screen_type"], "loading")

    def test_recent_draft_requires_two_row_structure_before_promoting_names(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")
        normal = classify_stream_frame(image, "YUUMI ZERI")
        structured = dict(
            normal,
            loading_layout_score=0.48,
            loading_row_balance_score=0.40,
        )

        promoted = promote_loading_after_draft(
            structured,
            "YUUMI TestPlayerAlpha ZERI TestPlayerBeta",
            draft_armed=True,
        )
        unstructured = promote_loading_after_draft(
            normal,
            "YUUMI TestPlayerAlpha ZERI TestPlayerBeta",
            draft_armed=True,
        )
        scoreboard = promote_loading_after_draft(
            normal,
            "YUUMI 3/2/1 ZERI 1/4/5",
            draft_armed=True,
        )

        self.assertEqual(promoted["screen_type"], "loading")
        self.assertEqual(promoted["loading_layout"], "cards")
        self.assertGreaterEqual(promoted["confidence"], 0.78)
        self.assertIs(unstructured, normal)
        self.assertIs(scoreboard, normal)

    def test_balanced_compressed_rows_support_names_below_old_average_gate(self) -> None:
        random = np.random.default_rng(94)
        canvas = np.full((360, 640, 3), 18, dtype=np.uint8)
        # Only two recognisable cards survive in each row. The broad score is
        # 4/10=0.40, below the former hard 0.75 gate, but the evidence is
        # correctly distributed across both loading rows.
        for row_start in (0.02, 0.51):
            for column in range(2):
                left = int((0.075 + column * 0.17) * 640)
                right = int((0.205 + column * 0.17) * 640)
                top = int(row_start * 360)
                bottom = int((row_start + 0.32) * 360)
                canvas[top:bottom, left:right] = random.integers(
                    0,
                    245,
                    (bottom - top, right - left, 3),
                    dtype=np.uint8,
                )
        image = Image.fromarray(canvas, "RGB")

        result = classify_stream_frame(image, "GAREN AHRI JINX", language="en")

        self.assertAlmostEqual(result["loading_layout_score"], 0.40, delta=0.11)
        self.assertGreaterEqual(result["loading_row_balance_score"], 0.40)
        self.assertEqual(result["screen_type"], "loading")

    def test_one_sided_selection_texture_cannot_use_names_as_loading_evidence(self) -> None:
        random = np.random.default_rng(95)
        canvas = np.full((360, 640, 3), 18, dtype=np.uint8)
        # This mirrors the saved false champion-select frame: one textured
        # region in the top loading band and four in the bottom band.
        for row_start, columns in ((0.02, range(1)), (0.51, range(4))):
            for column in columns:
                left = int((0.075 + column * 0.17) * 640)
                right = int((0.205 + column * 0.17) * 640)
                top = int(row_start * 360)
                bottom = int((row_start + 0.32) * 360)
                canvas[top:bottom, left:right] = random.integers(
                    0,
                    245,
                    (bottom - top, right - left, 3),
                    dtype=np.uint8,
                )
        image = Image.fromarray(canvas, "RGB")

        result = classify_stream_frame(image, "GAREN AHRI JINX", language="en")

        self.assertGreaterEqual(result["loading_layout_score"], 0.40)
        self.assertLess(result["loading_row_balance_score"], 0.40)
        self.assertNotEqual(result["screen_type"], "loading")

    def test_central_champion_catalog_with_dark_player_panel_is_draft(self) -> None:
        random = np.random.default_rng(96)
        canvas = np.full((360, 640, 3), 8, dtype=np.uint8)
        # Dense central champion catalog; the right-side opponent slots remain
        # almost empty and dark. This reproduces the structure of both saved
        # live false-loading captures without relying on OCR text.
        canvas[97:349, 173:461] = random.integers(
            0,
            190,
            (252, 288, 3),
            dtype=np.uint8,
        )
        image = Image.fromarray(canvas, "RGB")

        result = classify_stream_frame(
            image,
            "ORIANNA AURELION SOL ZYRA GAREN AHRI",
            language="en",
        )

        self.assertGreaterEqual(draft_selection_visual_score(image), 0.90)
        self.assertEqual(result["screen_type"], "draft")
        self.assertEqual(result["loading_layout"], "")

    def test_balanced_loading_rows_force_refresh_of_stale_draft_ocr(self) -> None:
        stale_loading = {
            "screen_type": "draft",
            "loading_layout_score": 0.60,
            "loading_row_balance_score": 0.40,
        }
        one_sided_selection = {
            "screen_type": "draft",
            "loading_layout_score": 0.50,
            "loading_row_balance_score": 0.20,
        }
        definite_visual_selection = {
            "screen_type": "draft",
            "loading_layout_score": 0.60,
            "loading_row_balance_score": 0.40,
            "draft_visual_score": 0.94,
        }

        self.assertTrue(stage_ocr_needs_refresh(stale_loading, 1.0))
        self.assertFalse(stage_ocr_needs_refresh(stale_loading, 0.25))
        self.assertFalse(stage_ocr_needs_refresh(one_sided_selection, 1.0))
        self.assertFalse(stage_ocr_needs_refresh(definite_visual_selection, 1.0))

    def test_loading_card_grid_requires_bordered_cards_in_both_rows(self) -> None:
        from PIL import ImageDraw

        loading = Image.new("RGB", (1280, 720), "#07111e")
        draw = ImageDraw.Draw(loading)
        for top in (45, 380):
            for column in range(5):
                left = int((0.075 + column * 0.17) * loading.width)
                right = int((0.205 + column * 0.17) * loading.width)
                # Loading classification deliberately requires portrait-like
                # texture as well as borders; empty wireframe rectangles alone
                # are not a real loading screen.
                for stripe_top in range(top + 8, top + 242, 14):
                    shade = 45 + ((stripe_top + column * 31) % 155)
                    draw.rectangle(
                        (left + 7, stripe_top, right - 7, min(top + 244, stripe_top + 7)),
                        fill=(shade, max(8, 180 - shade // 2), 115),
                    )
                draw.rectangle((left, top, right, top + 250), outline="white", width=8)

        draft = Image.new("RGB", (1280, 720), "#07111e")
        draft_draw = ImageDraw.Draw(draft)
        for column in range(5):
            center = int((0.14 + column * 0.17) * draft.width)
            draft_draw.ellipse((center - 55, 260, center + 55, 610), fill="#6e7890")

        self.assertGreaterEqual(_loading_card_grid_score(loading), 0.90)
        self.assertLess(_loading_card_grid_score(draft), 0.34)
        classification = classify_stream_frame(loading, "")
        self.assertEqual(classification["screen_type"], "loading")
        self.assertEqual(classification["loading_layout"], "cards")

    def test_two_surviving_card_borders_per_row_beat_generic_game_texture(self) -> None:
        from PIL import ImageDraw

        image = Image.new("RGB", (1280, 720), "#07111e")
        draw = ImageDraw.Draw(image)
        for top in (45, 380):
            for column in range(5):
                left = int((0.075 + column * 0.17) * image.width)
                right = int((0.205 + column * 0.17) * image.width)
                for stripe_top in range(top + 8, top + 242, 14):
                    shade = 45 + ((stripe_top + column * 31) % 155)
                    draw.rectangle(
                        (left + 7, stripe_top, right - 7, min(top + 244, stripe_top + 7)),
                        fill=(shade, max(8, 180 - shade // 2), 115),
                    )
                if column < 3:
                    draw.rectangle((left, top, right, top + 250), outline="white", width=8)

        self.assertGreaterEqual(_loading_card_grid_score(image), 2 / 3)
        classification = classify_stream_frame(image, "")
        self.assertEqual(classification["screen_type"], "loading")
        self.assertEqual(classification["loading_layout"], "cards")

    def test_dark_repeated_scoreboard_rows_work_without_language_ocr(self) -> None:
        from PIL import ImageDraw

        image = Image.new("RGB", (1280, 720), "#081018")
        draw = ImageDraw.Draw(image)
        for y in (70, 175, 280, 385, 490, 595):
            draw.line((80, y, 1200, y), fill="#607083", width=5)

        classification = classify_stream_frame(image, "")

        self.assertEqual(classification["screen_type"], "scoreboard")
        self.assertGreaterEqual(classification["scores"]["scoreboard"], 0.67)

    def test_selected_stage_ocr_is_started_without_blocking_stream_capture(self) -> None:
        def slow_provider(_image: Image.Image, _language: str) -> str:
            time.sleep(0.12)
            return "VICTORY CONTINUE"

        worker = DiscordStreamWorker(None, "en", stage_ocr_provider=slow_provider)
        frame = Image.new("RGB", (1280, 720), "#081018")
        started_at = time.monotonic()

        self.assertTrue(worker._start_stage_ocr(frame, "en"))
        self.assertLess(time.monotonic() - started_at, 0.06)
        self.assertFalse(worker._start_stage_ocr(frame, "en"))
        deadline = time.monotonic() + 1.0
        result = None
        while result is None and time.monotonic() < deadline:
            time.sleep(0.02)
            result = worker._take_stage_ocr_result()

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result[0], "VICTORY CONTINUE")
        self.assertEqual(result[2], "en")

    def test_ready_skill_message_is_not_mistaken_for_draft(self) -> None:
        image = Image.new("RGB", (1280, 720), "#182132")

        result = classify_stream_frame(image, "召唤师技能已准备就绪")

        self.assertEqual(result["screen_type"], "game")

    def test_definite_ten_card_loading_frame_does_not_need_a_second_frame(self) -> None:
        observation = {
            "screen_type": "loading",
            "confidence": 0.763,
            "loading_layout": "cards",
            "loading_layout_score": 1.0,
            "loading_row_balance_score": 1.0,
            "loading_card_grid_score": 0.667,
            "draft_visual_score": 0.0,
            "draft_text_evidence": 0,
            "draft_text_strong": False,
        }

        self.assertTrue(is_definite_loading_observation(observation))
        self.assertFalse(is_definite_loading_observation({
            **observation,
            "draft_visual_score": 0.94,
        }))
        self.assertFalse(is_definite_loading_observation({
            **observation,
            "loading_card_grid_score": 0.33,
        }))

    def test_uncertain_loading_requires_loading_to_be_best_subthreshold_guess(self) -> None:
        self.assertTrue(is_uncertain_loading_observation({
            "screen_type": "unknown",
            "scores": {"loading": 0.57, "game": 0.31, "draft": 0.18},
        }))
        self.assertFalse(is_uncertain_loading_observation({
            "screen_type": "unknown",
            "scores": {"loading": 0.57, "game": 0.59, "draft": 0.18},
        }))
        self.assertFalse(is_uncertain_loading_observation({
            "screen_type": "loading",
            "scores": {"loading": 0.70, "game": 0.20},
        }))

    def test_borderless_balanced_loading_after_draft_enters_confirmation_path(self) -> None:
        observation = {
            "screen_type": "unknown",
            "scores": {
                "loading": 0.428,
                "game": 0.275,
                "draft": 0.0,
                "scoreboard": 0.12,
            },
            "loading_layout_score": 1.0,
            "loading_row_balance_score": 1.0,
            "loading_card_grid_score": 0.0,
            "draft_visual_score": 0.0,
            "draft_text_evidence": 0,
            "draft_text_strong": False,
            "scoreboard_kda_count": 0,
            "scoreboard_visual_score": 0.18,
            "game_hud_anchor": [],
        }

        self.assertTrue(is_uncertain_loading_observation(
            observation,
            after_draft=True,
        ))
        # A direct connection has no trustworthy lifecycle context, so the same
        # weak frame must retain the original stricter confirmation threshold.
        self.assertFalse(is_uncertain_loading_observation(
            observation,
            after_draft=False,
        ))

    def test_low_loading_confirmation_rejects_draft_scoreboard_and_game_evidence(self) -> None:
        base = {
            "screen_type": "unknown",
            "scores": {
                "loading": 0.428,
                "game": 0.20,
                "draft": 0.0,
                "scoreboard": 0.10,
            },
            "loading_layout_score": 1.0,
            "loading_row_balance_score": 1.0,
            "draft_visual_score": 0.0,
            "draft_text_evidence": 0,
            "draft_text_strong": False,
            "scoreboard_kda_count": 0,
            "scoreboard_visual_score": 0.10,
            "game_hud_anchor": [],
        }

        blocked = (
            {"draft_text_strong": True},
            {"draft_text_evidence": 2},
            {"draft_visual_score": 0.94},
            {"scoreboard_kda_count": 3},
            {
                "scores": {
                    **base["scores"],
                    "scoreboard": 0.56,
                },
            },
            {"game_hud_anchor": [20, 200, 60, 60]},
        )
        for evidence in blocked:
            with self.subTest(evidence=evidence):
                self.assertFalse(is_uncertain_loading_observation(
                    {**base, **evidence},
                    after_draft=True,
                ))

    def test_low_loading_confirmation_requires_two_exceptionally_strong_rows(self) -> None:
        base = {
            "screen_type": "unknown",
            "scores": {"loading": 0.42, "game": 0.25, "draft": 0.10},
            "loading_layout_score": 0.90,
            "loading_row_balance_score": 0.75,
        }

        self.assertTrue(is_uncertain_loading_observation(base, after_draft=True))
        self.assertFalse(is_uncertain_loading_observation(
            {**base, "loading_layout_score": 0.80},
            after_draft=True,
        ))
        self.assertFalse(is_uncertain_loading_observation(
            {**base, "loading_row_balance_score": 0.60},
            after_draft=True,
        ))

    def test_loading_card_rows_are_not_blocked_by_raw_scoreboard_shape(self) -> None:
        # Real loading cards can create many horizontal separators and measured
        # a raw scoreboard-visual value of 0.70.  Only the final scoreboard
        # score/KDA evidence is authoritative; the raw shape alone must not
        # suppress a confirmation for a borderless loading capture.
        observation = {
            "screen_type": "unknown",
            "scores": {
                "loading": 0.428,
                "scoreboard": 0.294,
                "game": 0.25,
                "draft": 0.0,
            },
            "loading_layout_score": 1.0,
            "loading_row_balance_score": 1.0,
            "scoreboard_visual_score": 0.70,
            "scoreboard_kda_count": 0,
        }

        self.assertTrue(is_uncertain_loading_observation(
            observation,
            after_draft=True,
        ))

    def test_replay_action_wins_over_loading_like_result_rows(self) -> None:
        random = np.random.default_rng(29)
        image = Image.fromarray(
            random.integers(0, 235, (720, 1280, 3), dtype=np.uint8),
            "RGB",
        )

        result = classify_stream_frame(image, "积 分 对 战　再 玩 一 次")

        self.assertEqual(result["screen_type"], "result")
        self.assertGreaterEqual(result["confidence"], 0.92)


if __name__ == "__main__":
    unittest.main()
