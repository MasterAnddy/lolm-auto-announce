from __future__ import annotations

import unittest

from cooldown_tracker import CooldownTracker
from hero_data import champions, hero_display_name
from spell_parser import parse_spell_text


class FakeClock:
    def __init__(self, value: float = 1000.0):
        self.value = value

    def __call__(self) -> float:
        return self.value


class CooldownTrackerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.tracker = CooldownTracker(self.clock)
        self.tracker.set_roster([
            {"english": "Jhin", "chinese": "烬"},
            {"english": "Renekton", "chinese": "雷尼克顿"},
        ])

    def test_flash_uses_absolute_150_second_deadline(self):
        self.assertTrue(self.tracker.trigger("Jhin", "闪现"))
        self.assertEqual(self.tracker.deadline("Jhin", "闪现"), 1150.0)
        self.assertEqual(self.tracker.remaining_seconds("Jhin", "闪现"), 150)
        self.clock.value = 1090.0
        self.assertEqual(self.tracker.remaining_seconds("Jhin", "闪现"), 60)
        self.clock.value = 1150.0
        self.assertEqual(self.tracker.status_text("Jhin", "闪现"), "就绪")

    def test_duplicate_ocr_does_not_extend_active_cooldown(self):
        self.assertTrue(self.tracker.trigger("Jhin", "闪现"))
        deadline = self.tracker.deadline("Jhin", "闪现")
        self.clock.value += 7
        self.assertFalse(self.tracker.trigger("Jhin", "闪现"))
        self.assertEqual(self.tracker.deadline("Jhin", "闪现"), deadline)

    def test_manual_restart_and_ready(self):
        self.tracker.trigger("Jhin", "点燃")
        self.clock.value += 40
        self.assertTrue(self.tracker.restart("Jhin", "点燃"))
        self.assertEqual(self.tracker.remaining_seconds("Jhin", "点燃"), 100)
        self.assertTrue(self.tracker.mark_ready("Jhin", "点燃"))
        self.assertEqual(self.tracker.remaining_seconds("Jhin", "点燃"), 0)

    def test_unknown_or_non_enemy_hero_is_ignored(self):
        self.assertFalse(self.tracker.trigger("", "闪现"))
        self.assertFalse(self.tracker.trigger("Ashe", "闪现"))
        self.assertFalse(self.tracker.trigger("Jhin", "不存在的技能"))
        self.assertEqual(self.tracker.deadlines, {})

    def test_dynamic_add_does_not_clear_existing_cooldown(self):
        self.tracker.trigger("Jhin", "闪现")
        deadline = self.tracker.deadline("Jhin", "闪现")
        self.assertTrue(self.tracker.add_hero({"english": "Ashe", "chinese": "艾希"}))
        self.assertEqual(self.tracker.deadline("Jhin", "闪现"), deadline)
        self.assertTrue(self.tracker.trigger("Ashe", "净化"))

    def test_smite_tracks_lock_and_charge(self):
        self.assertTrue(self.tracker.trigger("Renekton", "惩戒"))
        self.assertEqual(self.tracker.status_text("Renekton", "惩戒"), "锁 10s · 1/2")
        self.clock.value += 10
        self.assertIn("可用 1/2", self.tracker.status_text("Renekton", "惩戒"))
        self.assertTrue(self.tracker.trigger("Renekton", "惩戒"))
        self.assertIn("0/2", self.tracker.status_text("Renekton", "惩戒"))


class SpellParserRegressionTests(unittest.TestCase):
    def test_right_to_left_international_name(self):
        parsed = parse_spell_text("玩家（伊芙琳） 烬－闪现")
        self.assertEqual((parsed["english"], parsed["spell"]), ("Jhin", "闪现"))

    def test_cn_alias_maps_to_international_display(self):
        parsed = parse_spell_text("玩家（瑟提） 雷克顿－闪现")
        self.assertEqual(parsed["english"], "Renekton")
        self.assertEqual(parsed["hero"], "雷尼克顿")

    def test_two_simplified_profiles_share_aliases_but_keep_selected_display_name(self):
        international = parse_spell_text("玩家（阿璃） 犽凝－闪现", "zh-Hans")
        tencent = parse_spell_text("玩家（阿狸） 永恩－闪现", "zh-CN")
        self.assertEqual(
            (international["english"], international["hero"]), ("Yone", "犽凝")
        )
        self.assertEqual((tencent["english"], tencent["hero"]), ("Yone", "永恩"))
        cross_profile = parse_spell_text("永恩－闪现", "zh-Hans")
        reverse_profile = parse_spell_text("犽凝－闪现", "zh-CN")
        self.assertEqual(
            (cross_profile["english"], cross_profile["hero"]),
            ("Yone", "犽凝"),
        )
        self.assertEqual(
            (reverse_profile["english"], reverse_profile["hero"]),
            ("Yone", "永恩"),
        )

    def test_english_hero_and_spell_ping(self):
        parsed = parse_spell_text("Player (Evelynn) Jhin - Flash")
        self.assertEqual((parsed["english"], parsed["spell"]), ("Jhin", "闪现"))

    def test_multiword_english_hero_and_spell_ping(self):
        parsed = parse_spell_text("Player (Ahri) Lee Sin — Ignite")
        self.assertEqual((parsed["english"], parsed["spell"]), ("LeeSin", "点燃"))

    def test_english_ping_survives_a_missing_hyphen(self):
        parsed = parse_spell_text("Player (Zeri) Vladimir Flash", "en")
        fuzzy = parse_spell_text("Player (Zeri) Vladimir Flasn", "en")

        self.assertEqual((parsed["english"], parsed["spell"]), ("Vladimir", "闪现"))
        self.assertEqual((fuzzy["english"], fuzzy["spell"]), ("Vladimir", "闪现"))

    def test_japanese_hero_and_spell_ping(self):
        parsed = parse_spell_text("プレイヤー（イブリン） ジン－フラッシュ")
        self.assertEqual((parsed["english"], parsed["spell"]), ("Jhin", "闪现"))

    def test_traditional_chinese_hero_and_spell_ping(self):
        parsed = parse_spell_text("玩家（伊芙琳） 燼－閃現")
        self.assertEqual((parsed["english"], parsed["spell"]), ("Jhin", "闪现"))

    def test_all_standard_english_spell_names_are_supported(self):
        expected = {
            "Flash": "闪现", "Ghost": "幽灵疾步", "Heal": "治疗术",
            "Barrier": "屏障", "Exhaust": "虚弱", "Cleanse": "净化",
            "Ignite": "点燃", "Smite": "惩戒", "Teleport": "传送",
        }
        for english_spell, chinese_spell in expected.items():
            with self.subTest(spell=english_spell):
                parsed = parse_spell_text(f"Jhin - {english_spell}")
                self.assertIsNotNone(parsed)
                self.assertEqual((parsed["english"], parsed["spell"]), ("Jhin", chinese_spell))

    def test_all_standard_spells_parse_in_every_supported_language(self):
        spell_names = {
            "zh-Hans": {
                "闪现": "闪现", "幽灵疾步": "幽灵疾步", "治疗术": "治疗术",
                "屏障": "屏障", "虚弱": "虚弱", "净化": "净化",
                "点燃": "点燃", "惩戒": "惩戒", "传送": "传送",
            },
            "zh-CN": {
                "闪现": "闪现", "幽灵疾步": "疾跑", "治疗术": "治疗",
                "屏障": "护盾", "虚弱": "虚弱", "净化": "净化",
                "点燃": "引燃", "惩戒": "惩戒", "传送": "传送",
            },
            "zh-Hant": {
                "闪现": "閃現", "幽灵疾步": "幽靈疾步", "治疗术": "治療術",
                "屏障": "屏障", "虚弱": "虛弱", "净化": "淨化",
                "点燃": "點燃", "惩戒": "懲戒", "传送": "傳送",
            },
            "ja": {
                "闪现": "フラッシュ", "幽灵疾步": "ゴースト", "治疗术": "ヒール",
                "屏障": "バリア", "虚弱": "イグゾースト", "净化": "クレンズ",
                "点燃": "イグナイト", "惩戒": "スマイト", "传送": "テレポート",
            },
            "en": {
                "闪现": "Flash", "幽灵疾步": "Ghost", "治疗术": "Heal",
                "屏障": "Barrier", "虚弱": "Exhaust", "净化": "Cleanse",
                "点燃": "Ignite", "惩戒": "Smite", "传送": "Teleport",
            },
        }
        jhin = next(hero for hero in champions() if hero["english"] == "Jhin")
        for language, localized_spells in spell_names.items():
            hero_name = hero_display_name(jhin, language)
            for canonical, localized_spell in localized_spells.items():
                with self.subTest(language=language, spell=canonical):
                    parsed = parse_spell_text(
                        f"{hero_name} - {localized_spell}",
                        language,
                    )
                    self.assertIsNotNone(parsed)
                    self.assertEqual(parsed["english"], "Jhin")
                    self.assertEqual(parsed["spell"], canonical)

    def test_english_spell_name_inside_scoreboard_player_id_is_rejected(self):
        self.assertIsNone(parse_spell_text("TestIDghost"))
        self.assertIsNone(parse_spell_text("TestIDghos"))

    def test_shop_item_zeal_is_not_fuzzy_matched_as_heal(self):
        self.assertIsNone(parse_spell_text("Zeal", "en"))

    def test_unrelated_single_char_suffixes_are_not_spells(self):
        for text in (
            "传送门",
            "传送门已出现",
            "傳送門",
            "敌方队伍获得了一个战略目标",
            "300TTTT",
            "+45魔法攻击",
            "测试队·假名甲（阿卡丽）：蔚-终极技",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_spell_text(text))


if __name__ == "__main__":
    unittest.main()
