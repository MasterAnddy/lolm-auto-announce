from __future__ import annotations

import unittest

from hero_data import champions, hero_display_name, hero_recognition_aliases


class HeroLocaleDataTests(unittest.TestCase):
    def test_every_hero_has_japanese_and_traditional_names(self):
        heroes = champions()
        self.assertEqual(len(heroes), 140)
        self.assertTrue(all(hero.get("japanese") for hero in heroes))
        self.assertTrue(all(hero.get("traditional_chinese") for hero in heroes))

    def test_locale_names_are_matching_aliases(self):
        jhin = next(hero for hero in champions() if hero["english"] == "Jhin")
        self.assertIn("ジン", jhin["aliases"])
        self.assertIn("燼", jhin["aliases"])

    def test_two_simplified_chinese_catalogs_are_complete_and_distinct(self):
        heroes = champions()
        self.assertTrue(all(hero.get("chinese") for hero in heroes))
        self.assertTrue(all(hero.get("cn_chinese") for hero in heroes))
        self.assertEqual(len({hero["chinese"] for hero in heroes}), 140)
        self.assertEqual(len({hero["cn_chinese"] for hero in heroes}), 140)
        self.assertGreater(
            sum(hero["chinese"] != hero["cn_chinese"] for hero in heroes),
            90,
        )

    def test_yone_and_aurora_follow_selected_simplified_version(self):
        by_id = {hero["english"]: hero for hero in champions()}
        self.assertEqual(hero_display_name(by_id["Yone"], "zh-Hans"), "犽凝")
        self.assertEqual(hero_display_name(by_id["Yone"], "zh-CN"), "永恩")
        self.assertEqual(hero_display_name(by_id["Aurora"], "zh-Hans"), "极光")
        self.assertEqual(hero_display_name(by_id["Aurora"], "zh-CN"), "阿萝拉")

    def test_simplified_profiles_do_not_share_official_names(self):
        yone = next(hero for hero in champions() if hero["english"] == "Yone")
        self.assertIn("犽凝", hero_recognition_aliases(yone, "zh-Hans"))
        self.assertNotIn("永恩", hero_recognition_aliases(yone, "zh-Hans"))
        self.assertIn("永恩", hero_recognition_aliases(yone, "zh-CN"))
        self.assertNotIn("犽凝", hero_recognition_aliases(yone, "zh-CN"))


if __name__ == "__main__":
    unittest.main()
