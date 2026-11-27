from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from cooldown_panel import (
    CooldownPanel,
    HeroPickerDialog,
    SpellIconButton,
    make_spell_icon,
    spell_icon_path,
)
from app import MainWindow, Recognition


class CooldownPanelDynamicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = CooldownPanel()
        self.panel.start_dynamic_mode(clear=True)

    def tearDown(self):
        self.panel.close()

    def event(self, english: str, hero: str, spell: str = "闪现") -> dict:
        return {"english": english, "hero": hero, "spell": spell, "enemy_red": True}

    def test_starts_empty_then_adds_first_recognized_hero(self):
        self.assertEqual(self.panel.enemy_roster, [])
        self.assertTrue(self.panel.handle_event(self.event("Jhin", "烬")))
        self.assertEqual([hero["english"] for hero in self.panel.enemy_roster], ["Jhin"])
        self.assertEqual(self.panel.tracker.remaining_seconds("Jhin", "闪现"), 150)

    def test_second_hero_does_not_reset_first_hero(self):
        self.panel.handle_event(self.event("Jhin", "烬"))
        deadline = self.panel.tracker.deadline("Jhin", "闪现")
        self.panel.handle_event(self.event("Ashe", "艾希", "净化"))
        self.assertEqual(len(self.panel.enemy_roster), 2)
        self.assertEqual(self.panel.tracker.deadline("Jhin", "闪现"), deadline)

    def test_manual_append_uses_same_dynamic_roster(self):
        self.assertTrue(self.panel._append_dynamic_hero({"english": "Jhin", "chinese": "烬"}))
        self.assertTrue(self.panel._append_dynamic_hero({"english": "Ashe", "chinese": "艾希"}))
        self.assertEqual([hero["english"] for hero in self.panel.enemy_roster], ["Jhin", "Ashe"])

    def test_duplicate_hero_does_not_add_duplicate_row(self):
        event = self.event("Jhin", "烬")
        self.assertTrue(self.panel.handle_event(event))
        self.assertFalse(self.panel.handle_event(event))
        self.assertEqual(len(self.panel.enemy_roster), 1)

    def test_dynamic_mode_does_not_add_ally_colored_ping(self):
        event = self.event("Lillia", "莉莉亚")
        event["enemy_red"] = False
        self.assertFalse(self.panel.handle_event(event))
        self.assertEqual(self.panel.enemy_roster, [])

    def test_loaded_enemy_roster_still_rejects_explicit_ally_color(self):
        self.panel.set_enemy_roster([
            {"slot": 0, "english": "Jhin", "chinese": "烬"},
        ])
        event = self.event("Jhin", "烬")
        event["enemy_red"] = False

        self.assertFalse(self.panel.handle_event(event))
        self.assertIsNone(self.panel.tracker.deadline("Jhin", "闪现"))

    def test_dynamic_roster_is_limited_to_five(self):
        heroes = [
            ("Jhin", "烬"),
            ("Ashe", "艾希"),
            ("Garen", "盖伦"),
            ("Ahri", "阿璃"),
            ("Lux", "拉克丝"),
        ]
        for english, chinese in heroes:
            self.assertTrue(self.panel.handle_event(self.event(english, chinese)))
        self.assertFalse(self.panel.handle_event(self.event("Yone", "犽凝")))
        self.assertEqual(len(self.panel.enemy_roster), 5)

    def test_loaded_roster_does_not_add_stranger(self):
        roster = [
            {"slot": index, "english": english, "chinese": chinese}
            for index, (english, chinese) in enumerate([
                ("Jhin", "烬"), ("Ashe", "艾希"), ("Garen", "盖伦"),
                ("Ahri", "阿璃"), ("Lux", "拉克丝"),
                ("Yone", "犽凝"), ("Maokai", "茂凯"), ("Zed", "劫"),
                ("Ezreal", "伊泽瑞尔"), ("Jinx", "吉茵珂丝"),
            ])
        ]
        self.panel.set_full_roster(roster)
        self.assertFalse(self.panel.handle_event(self.event("Jhin", "烬")))
        self.assertEqual(len(self.panel.enemy_roster), 5)

    def test_clear_button_also_clears_loaded_roster(self):
        roster = [
            {"slot": index, "english": english, "chinese": chinese}
            for index, (english, chinese) in enumerate([
                ("Jhin", "烬"), ("Ashe", "艾希"), ("Garen", "盖伦"),
                ("Ahri", "阿璃"), ("Lux", "拉克丝"),
                ("Yone", "犽凝"), ("Maokai", "茂凯"), ("Zed", "劫"),
                ("Ezreal", "伊泽瑞尔"), ("Jinx", "吉茵珂丝"),
            ])
        ]
        self.panel.set_full_roster(roster)
        self.assertTrue(self.panel.clear_dynamic_button.isEnabled())
        self.panel.clear_roster()
        self.assertTrue(self.panel.dynamic_mode)
        self.assertEqual(self.panel.enemy_roster, [])

    def test_scoreboard_roster_is_already_the_enemy_five(self):
        roster = [
            {"slot": index, "english": english, "chinese": chinese}
            for index, (english, chinese) in enumerate([
                ("Viego", "维尔戈"), ("LeeSin", "李星"), ("Zed", "劫"),
                ("Corki", "库奇"), ("Yuumi", "悠咪"),
            ])
        ]
        self.panel.set_enemy_roster(roster)
        self.assertFalse(self.panel.dynamic_mode)
        self.assertEqual(self.panel.enemy_side, "scoreboard")
        self.assertEqual([hero["english"] for hero in self.panel.enemy_roster], [
            "Viego", "LeeSin", "Zed", "Corki", "Yuumi",
        ])

    def test_picker_contains_all_heroes_and_disables_existing_one(self):
        dialog = HeroPickerDialog({"Jhin"})
        self.assertEqual(len(dialog.buttons), 140)
        jhin_index = next(index for index, hero in enumerate(dialog.items) if hero["english"] == "Jhin")
        self.assertFalse(dialog.buttons[jhin_index].isEnabled())
        dialog.close()

    def test_picker_supports_multi_select_with_remaining_limit(self):
        dialog = HeroPickerDialog(set(), 2)
        dialog.buttons[0].setChecked(True)
        dialog.buttons[1].setChecked(True)
        dialog.buttons[2].setChecked(True)
        self.assertEqual(len(dialog.selected), 2)
        self.assertTrue(dialog.add_button.isEnabled())
        self.assertFalse(dialog.buttons[2].isChecked())
        dialog.close()

    def test_panel_exposes_loading_and_scoreboard_capture_actions(self):
        emitted = []
        self.panel.loading_capture_requested.connect(lambda: emitted.append(("loading", None)))
        self.panel.scoreboard_capture_requested.connect(
            lambda side: emitted.append(("scoreboard", side))
        )
        self.panel.loading_capture_button.click()
        self.panel.set_scoreboard_enemy_side("left")
        self.panel.scoreboard_capture_button.click()
        self.assertEqual(emitted, [("loading", None), ("scoreboard", "left")])
        self.assertIn("加载界面", self.panel.loading_capture_button.text())
        self.assertIn("游戏计分板", self.panel.scoreboard_capture_button.text())

    def test_capture_controls_can_be_disabled_during_recognition(self):
        self.panel.set_capture_controls_enabled(False)
        self.assertFalse(self.panel.loading_capture_button.isEnabled())
        self.assertFalse(self.panel.scoreboard_capture_button.isEnabled())
        self.assertFalse(self.panel.scoreboard_enemy_side_combo.isEnabled())
        self.panel.set_capture_controls_enabled(True)
        self.assertTrue(self.panel.loading_capture_button.isEnabled())

    def test_standard_spells_have_real_wild_rift_panel_icons(self):
        standard_spells = ("闪现", "幽灵疾步", "治疗术", "屏障", "虚弱", "点燃", "惩戒")
        if not any(spell_icon_path(spell) is not None for spell in standard_spells):
            self.skipTest("画像を同梱していないため")
        for spell in standard_spells:
            with self.subTest(spell=spell):
                path = spell_icon_path(spell)
                self.assertIsNotNone(path)
                self.assertTrue(path.exists())
                self.assertIn("__wr_zilliongamer", path.name)
                self.assertFalse(make_spell_icon(spell, 48).isNull())

    def test_spell_button_uses_icon_and_only_overlays_countdown(self):
        self.assertTrue(self.panel._append_dynamic_hero({"english": "Jhin", "chinese": "烬"}))
        self.panel.assign_spell("Jhin", 1, "闪现")
        button = self.panel.slot_buttons[("Jhin", 1)]
        self.assertIsInstance(button, SpellIconButton)
        self.assertEqual(button.toolButtonStyle(), Qt.ToolButtonIconOnly)
        self.assertFalse(button.icon().isNull())
        self.assertEqual(button.text(), "")
        self.assertEqual(button.overlay_text, "")
        self.assertIn("闪现", button.toolTip())

        self.assertTrue(self.panel.handle_event(self.event("Jhin", "烬", "闪现")))
        self.assertRegex(button.overlay_text, r"^\d+:\d{2}$")
        self.assertNotIn("闪现", button.text())

    def test_smite_icon_keeps_charge_and_recharge_visible(self):
        self.assertTrue(self.panel._append_dynamic_hero({"english": "LeeSin", "chinese": "李星"}))
        self.assertTrue(self.panel.handle_event(self.event("LeeSin", "李星", "惩戒")))
        button = self.panel.slot_buttons[("LeeSin", 0)]
        self.assertFalse(button.icon().isNull())
        self.assertIn("/2", button.overlay_text)
        self.assertIn("惩戒", button.toolTip())
        self.assertEqual(button.text(), "")


class MainWindowResponsiveLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_default_window_keeps_result_table_visible(self):
        with patch.object(MainWindow, "_start_ocr_warmup", lambda _self: None):
            window = MainWindow()
        try:
            window.resize(1180, 820)
            window.show()
            self.app.processEvents()
            table_bottom = window.table.mapTo(
                window.centralWidget(), window.table.rect().bottomLeft()
            ).y()
            self.assertGreaterEqual(window.table.height(), 170)
            self.assertLess(table_bottom, window.centralWidget().height())
            self.assertEqual(window.main_splitter.count(), 2)
            self.assertEqual(window.details_splitter.count(), 2)
        finally:
            window.close()
            self.app.processEvents()

    def test_ai_spell_fills_empty_slot_without_overwriting_second_template_slot(self):
        with patch.object(MainWindow, "_start_ocr_warmup", lambda _self: None):
            window = MainWindow()
        try:
            window.cooldown_panel.set_enemy_roster([
                {"slot": 0, "english": "Jhin", "chinese": "\u70ec"},
            ])
            result = Recognition(
                slot=0,
                chinese="\u70ec",
                english="Jhin",
                raw="",
                confidence=1.0,
                box=(0, 0, 1, 1),
                portrait_box=(0, 0, 1, 1),
                summoner_spells=[{
                    "name": "\u95ea\u73b0",
                    "confidence": 0.91,
                    "source": "opencv_icon_template",
                    "slot_index": 1,
                }, {
                    "name": "\u60e9\u6212",
                    "confidence": 0.95,
                    "source": "local_ai_fallback",
                }],
            )

            window._apply_recognized_spells_to_panel([result])

            self.assertEqual(
                window.cooldown_panel.slot_assignments["Jhin"],
                ["\u60e9\u6212", "\u95ea\u73b0"],
            )
        finally:
            window.close()
            self.app.processEvents()

    def test_unavailable_local_ai_is_logged_once_and_suppresses_more_workers(self):
        with patch.object(MainWindow, "_start_ocr_warmup", lambda _self: None):
            window = MainWindow()
        try:
            payload = {
                "status": "endpoint_unreachable",
                "message": "无法连接本地 Ollama 服务",
                "detail": {},
                "debug_suffix": "",
            }
            window.on_chat_ai_unavailable(payload)
            window.on_chat_ai_unavailable(payload)

            self.assertEqual(
                window.ocr_output.toPlainText().count("[本地AI已暂停]"),
                1,
            )
            with patch("app.ChatAIWorker") as worker_class:
                window.on_chat_ai_fallback_requested({"image": b"unused"})
            worker_class.assert_not_called()
        finally:
            window.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
