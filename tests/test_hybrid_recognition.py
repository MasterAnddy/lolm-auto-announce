from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import app as app_module
from hero_data import champions
from hybrid_recognition import (
    AI_EXISTING_KEEP_CONFIDENCE,
    AI_HERO_MIN_CONFIDENCE,
    AI_RESULT_MIN_CONFIDENCE,
    LANES,
    automatic_loading_result_is_safe,
    assign_lanes,
    build_result,
    merge_chat_ai_candidate,
    merge_local_ai_result,
    prepare_local_ai_image,
)
from local_vision_ai import LocalAIError, LocalVisionAIClient


HEROES = {hero["english"]: hero for hero in champions()}


class AutomaticLoadingSafetyTests(unittest.TestCase):
    @staticmethod
    def payload(side_confidence: float, screen_type: str = "loading_screen") -> dict:
        return {"hybrid": {
            "screen_type": screen_type,
            "enemy_side": "bottom",
            "enemy_side_confidence": side_confidence,
        }}

    def test_rejects_five_heroes_when_enemy_row_is_uncertain(self) -> None:
        self.assertFalse(automatic_loading_result_is_safe(self.payload(0.49), 5))

    def test_accepts_majority_only_with_reliable_enemy_row(self) -> None:
        self.assertTrue(automatic_loading_result_is_safe(self.payload(0.78), 5))
        self.assertTrue(automatic_loading_result_is_safe(self.payload(0.78), 3))
        self.assertFalse(automatic_loading_result_is_safe(self.payload(0.78), 2))

    def test_rejects_result_from_wrong_screen_type(self) -> None:
        self.assertFalse(automatic_loading_result_is_safe(self.payload(0.95, "chat_roi"), 5))


class SimplifiedProfileHybridTests(unittest.TestCase):
    def test_accepted_template_spells_preserve_original_slot_index(self):
        spells = app_module._accepted_template_spells([
            {"name": None, "confidence": 0.51},
            {"name": "\u95ea\u73b0", "confidence": 0.91},
        ])

        self.assertEqual(len(spells), 1)
        self.assertEqual(spells[0]["name"], "\u95ea\u73b0")
        self.assertEqual(spells[0]["slot_index"], 1)

    def test_build_result_localizes_same_internal_hero_id(self):
        entry = {
            "hero_id": "Yone",
            "confidence": 0.95,
            "source": "paddleocr",
            "row_index": 0,
            "summoner_spells": [],
        }
        international = build_result(
            screen_type="loading_screen",
            enemy_side="bottom",
            entries=[entry],
            language="zh-Hans",
        )
        tencent = build_result(
            screen_type="loading_screen",
            enemy_side="bottom",
            entries=[entry],
            language="zh-CN",
        )
        self.assertEqual(international["lanes"]["TOP"]["hero"], "犽凝")
        self.assertEqual(tencent["lanes"]["TOP"]["hero"], "永恩")
        self.assertEqual(tencent["hero_language"], "zh-CN")


def _empty_lane() -> dict:
    return {
        "hero": None,
        "hero_english": "",
        "hero_confidence": 0.0,
        "hero_source": "unrecognized",
        "summoner_spells": [],
        "row_index": None,
    }


def _base_result(
    heroes: dict[str, tuple[str, float, str]] | None = None,
    spells: dict[str, list[dict]] | None = None,
) -> dict:
    heroes = heroes or {}
    spells = spells or {}
    lanes = {lane: _empty_lane() for lane in LANES}
    for lane, (hero_id, confidence, source) in heroes.items():
        hero = HEROES[hero_id]
        lanes[lane] = {
            "hero": hero["chinese"],
            "hero_english": hero_id,
            "hero_confidence": confidence,
            "hero_source": source,
            "summoner_spells": list(spells.get(lane, ())),
            "row_index": LANES.index(lane),
        }
    missing = [lane for lane in LANES if not lanes[lane]["hero"]]
    return {
        "ok": not missing,
        "screen_type": "in_game_scoreboard",
        "enemy_side": "right",
        "recognition_source": "paddleocr_opencv",
        "lanes": lanes,
        "missing_lanes": missing,
        "message": "传统识别完成",
        "debug_dir": None,
    }


def _ai_lane(
    hero_id: str | None,
    confidence: float,
    spells: list[dict] | None = None,
    *,
    chinese: str | None = None,
) -> dict:
    hero = None
    if hero_id:
        known = HEROES.get(hero_id)
        hero = {
            "english": hero_id,
            "chinese": chinese or (known["chinese"] if known else "不存在英雄"),
        }
    return {
        "hero": hero,
        "hero_confidence": confidence,
        "summoner_spells": list(spells or ()),
    }


def _ai_result(
    lane_values: dict[str, dict],
    *,
    confidence: float = 0.95,
) -> dict:
    lanes = {
        lane: lane_values.get(lane, _ai_lane(None, 0.0))
        for lane in LANES
    }
    return {
        "screen_type": "in_game_scoreboard",
        "enemy_side": "right",
        "confidence": confidence,
        "lanes": lanes,
        "explanation": "test candidate",
    }


class HybridAIMergeThresholdTests(unittest.TestCase):
    def test_ai_overall_confidence_must_reach_threshold(self) -> None:
        base = _base_result()
        ai = _ai_result(
            {
                "TOP": _ai_lane("Garen", 0.97),
                "JG": _ai_lane("LeeSin", 0.97),
                "MID": _ai_lane("Ahri", 0.97),
            },
            confidence=AI_RESULT_MIN_CONFIDENCE - 0.001,
        )

        self.assertEqual(merge_local_ai_result(base, ai), base)

    def test_ai_hero_below_threshold_is_not_applied(self) -> None:
        base = _base_result()
        ai = _ai_result({
            "TOP": _ai_lane("Garen", 0.97),
            "JG": _ai_lane("LeeSin", 0.96),
            "MID": _ai_lane("Ahri", 0.95),
            "ADC": _ai_lane("Jinx", AI_HERO_MIN_CONFIDENCE - 0.001),
        })

        merged = merge_local_ai_result(base, ai)

        self.assertEqual(merged["lanes"]["TOP"]["hero_english"], "Garen")
        self.assertEqual(merged["lanes"]["JG"]["hero_english"], "LeeSin")
        self.assertEqual(merged["lanes"]["MID"]["hero_english"], "Ahri")
        self.assertEqual(merged["lanes"]["ADC"]["hero_english"], "")

    def test_ai_requires_at_least_three_reliable_lanes(self) -> None:
        base = _base_result()
        ai = _ai_result({
            "TOP": _ai_lane("Garen", 0.99),
            "JG": _ai_lane("LeeSin", 0.99),
        })

        self.assertEqual(merge_local_ai_result(base, ai), base)

    def test_existing_traditional_result_at_keep_threshold_is_protected(self) -> None:
        base = _base_result({
            "TOP": ("Garen", AI_EXISTING_KEEP_CONFIDENCE, "paddleocr"),
        })
        ai = _ai_result({
            "TOP": _ai_lane("Malphite", 0.99),
            "JG": _ai_lane("LeeSin", 0.98),
            "MID": _ai_lane("Ahri", 0.97),
        })

        merged = merge_local_ai_result(base, ai)

        self.assertEqual(merged["lanes"]["TOP"]["hero_english"], "Garen")
        self.assertEqual(
            merged["lanes"]["TOP"]["hero_confidence"],
            AI_EXISTING_KEEP_CONFIDENCE,
        )


class HybridAIValidationTests(unittest.TestCase):
    def test_duplicate_hero_is_not_assigned_to_two_lanes(self) -> None:
        base = _base_result()
        ai = _ai_result({
            "TOP": _ai_lane("Garen", 0.99),
            "JG": _ai_lane("Garen", 0.98),
            "MID": _ai_lane("Ahri", 0.97),
            "ADC": _ai_lane("Jinx", 0.96),
        })

        merged = merge_local_ai_result(base, ai)
        assigned = [
            lane_data["hero_english"]
            for lane_data in merged["lanes"].values()
            if lane_data["hero_english"]
        ]

        self.assertEqual(assigned.count("Garen"), 1)

    def test_duplicate_only_lanes_do_not_satisfy_three_reliable_heroes(self) -> None:
        base = _base_result()
        ai = _ai_result({
            "TOP": _ai_lane("Garen", 0.99),
            "JG": _ai_lane("Garen", 0.98),
            "MID": _ai_lane("Garen", 0.97),
        })

        self.assertEqual(merge_local_ai_result(base, ai), base)

    def test_merge_rejects_unknown_hero_even_if_candidate_claims_high_confidence(self) -> None:
        base = _base_result()
        ai = _ai_result({
            "TOP": _ai_lane("DefinitelyNotAWildRiftHero", 0.99),
            "JG": _ai_lane("LeeSin", 0.98),
            "MID": _ai_lane("Ahri", 0.97),
        })

        merged = merge_local_ai_result(base, ai)

        self.assertEqual(merged["lanes"]["TOP"]["hero_english"], "")
        self.assertNotIn(
            "DefinitelyNotAWildRiftHero",
            {lane["hero_english"] for lane in merged["lanes"].values()},
        )

    def test_local_ai_validator_turns_unknown_hero_into_null(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = LocalVisionAIClient(Path(temporary) / "local_ai.json")
            validated = client._validate_match_result({
                "screen_type": "in_game_scoreboard",
                "enemy_side": "right",
                "confidence": 0.99,
                "lanes": {
                    "TOP": {
                        "hero": "DefinitelyNotAWildRiftHero",
                        "hero_confidence": 0.99,
                        "summoner_spells": [],
                    }
                },
            })

        self.assertIsNone(validated["lanes"]["TOP"]["hero"])
        self.assertEqual(validated["lanes"]["TOP"]["hero_confidence"], 0.0)

    def test_ai_only_adds_jungle_smite_and_discards_other_ai_spells(self) -> None:
        base = _base_result({
            "TOP": ("Garen", 0.95, "opencv_template"),
            "JG": ("LeeSin", 0.95, "opencv_template"),
            "MID": ("Ahri", 0.95, "paddleocr"),
            "ADC": ("Jinx", 0.95, "opencv_template"),
            "SUP": ("Soraka", 0.95, "opencv_template"),
        })
        ai = _ai_result({
            "TOP": _ai_lane("Garen", 0.97, [
                {"name": "惩戒", "confidence": 0.99},
                {"name": "闪现", "confidence": 0.99},
            ]),
            "JG": _ai_lane("LeeSin", 0.98, [
                {"name": "闪现", "confidence": 0.99},
                {"name": "点燃", "confidence": 0.99},
                {"name": "惩戒", "confidence": 0.95},
            ]),
            "MID": _ai_lane("Ahri", 0.96, [
                {"name": "屏障", "confidence": 0.99},
            ]),
        })

        merged = merge_local_ai_result(base, ai)

        self.assertEqual(
            merged["lanes"]["JG"]["summoner_spells"],
            [{"name": "惩戒", "confidence": 0.95, "source": "local_ai_fallback"}],
        )
        self.assertEqual(merged["lanes"]["TOP"]["summoner_spells"], [])
        self.assertEqual(merged["lanes"]["MID"]["summoner_spells"], [])


class HybridAIFailureTests(unittest.TestCase):
    def test_empty_ai_result_keeps_traditional_result(self) -> None:
        base = _base_result({
            "TOP": ("Garen", 0.72, "paddleocr"),
        })

        self.assertEqual(merge_local_ai_result(base, {}), base)

    def test_ai_exception_keeps_traditional_result(self) -> None:
        base = _base_result()

        class FailingClient:
            def analyze_match_image(self, *_args, **_kwargs):
                raise TimeoutError("mock timeout")

        with patch.object(app_module, "LOCAL_AI_CLIENT", FailingClient()):
            final, ai_raw, ai_image = app_module._run_optional_local_ai(
                Image.new("RGB", (900, 500), "navy"),
                base,
                enemy_box=None,
                already_single_team=True,
            )

        self.assertEqual(final, base)
        self.assertIn("TimeoutError", ai_raw["error"])
        self.assertEqual(ai_raw["input_mode"], "single_team_input")
        self.assertEqual(ai_image.size, (900, 500))

    def test_ai_availability_failure_is_reported_without_losing_traditional_result(self) -> None:
        base = _base_result()

        class UnavailableClient:
            def analyze_match_image(self, *_args, **_kwargs):
                raise LocalAIError(
                    "无法连接本地 Ollama 服务",
                    status="endpoint_unreachable",
                )

        with patch.object(app_module, "LOCAL_AI_CLIENT", UnavailableClient()):
            final, ai_raw, _ai_image = app_module._run_optional_local_ai(
                Image.new("RGB", (900, 500), "navy"),
                base,
                enemy_box=None,
                already_single_team=True,
            )

        self.assertEqual(final["lanes"], base["lanes"])
        self.assertEqual(final["local_ai_status"], "endpoint_unreachable")
        self.assertIn("已保留传统识别结果", final["message"])
        self.assertIn("LocalAIError", ai_raw["error"])


class ChatAICandidateMergeTests(unittest.TestCase):
    @staticmethod
    def _candidate(
        hero_id: str,
        *,
        overall: float = 0.95,
        hero_confidence: float = 0.95,
        spell: str = "惩戒",
        spell_confidence: float = 0.95,
    ) -> dict:
        hero = HEROES.get(hero_id)
        return {
            "hero": {
                "english": hero_id,
                "chinese": hero["chinese"] if hero else "不存在英雄",
            },
            "hero_confidence": hero_confidence,
            "spell": spell,
            "spell_confidence": spell_confidence,
            "confidence": overall,
        }

    def test_chat_ai_overall_confidence_below_point_seven_is_rejected(self) -> None:
        event = merge_chat_ai_candidate(
            [],
            self._candidate(
                "LeeSin",
                overall=AI_RESULT_MIN_CONFIDENCE - 0.001,
            ),
            known_jg_hero_id="LeeSin",
        )

        self.assertIsNone(event)

    def test_chat_ai_hero_confidence_below_point_eight_six_is_rejected(self) -> None:
        event = merge_chat_ai_candidate(
            [],
            self._candidate(
                "LeeSin",
                hero_confidence=AI_HERO_MIN_CONFIDENCE - 0.001,
            ),
            known_jg_hero_id="LeeSin",
        )

        self.assertIsNone(event)

    def test_existing_traditional_hero_at_point_five_five_is_not_overwritten(self) -> None:
        base_event = {
            "hero": HEROES["Garen"]["chinese"],
            "english": "Garen",
            "spell": "闪现",
            "hero_score": AI_EXISTING_KEEP_CONFIDENCE,
            "spell_score": 0.93,
            "confidence": AI_EXISTING_KEEP_CONFIDENCE,
            "source": "paddleocr",
        }

        event = merge_chat_ai_candidate(
            [base_event],
            self._candidate("Malphite", spell="闪现"),
        )

        self.assertEqual(event, base_event)
        self.assertEqual(event["english"], "Garen")
        self.assertEqual(event["source"], "paddleocr")

    def test_ai_can_fill_legal_hero_when_paddle_has_spell_but_no_hero(self) -> None:
        base_event = {
            "hero": "未确定英雄",
            "english": "",
            "spell": "闪现",
            "spell_score": 0.88,
            "confidence": 0.88,
            "source": "paddleocr",
        }

        event = merge_chat_ai_candidate(
            [base_event],
            self._candidate(
                "LeeSin",
                hero_confidence=0.93,
                # Paddle 的技能文字是证据；AI 返回什么普通技能不应覆盖它。
                spell="点燃",
                spell_confidence=0.99,
            ),
        )

        self.assertIsNotNone(event)
        self.assertEqual(event["hero"], HEROES["LeeSin"]["chinese"])
        self.assertEqual(event["english"], "LeeSin")
        self.assertEqual(event["spell"], "闪现")
        self.assertEqual(event["hero_score"], 0.93)
        self.assertEqual(event["confidence"], 0.88)
        self.assertEqual(event["source"], "paddleocr+local_ai_hero_candidate")
        self.assertTrue(event["requires_manual_review"])

    def test_chat_ai_cannot_use_parenthesized_signal_sender_as_target(self) -> None:
        base_event = {
            "hero": "未确定英雄",
            "english": "",
            "spell": "闪现",
            "spell_score": 1.0,
            "raw": "测试玩家乙（弗拉迪米尔）：烟炎-闪现",
        }
        candidate = self._candidate("Vladimir", spell="闪现")
        candidate["raw_text"] = "测试玩家乙（弗拉迪米尔）：烟炎-闪现"

        self.assertIsNone(merge_chat_ai_candidate([base_event], candidate))

    def test_chat_ai_target_must_belong_to_known_enemy_roster(self) -> None:
        base_event = {
            "hero": "未确定英雄",
            "english": "",
            "spell": "闪现",
            "spell_score": 1.0,
            "raw": "烟炎-闪现",
        }

        self.assertIsNone(merge_chat_ai_candidate(
            [base_event],
            self._candidate("Vladimir", spell="闪现"),
            known_enemy_hero_ids=("Smolder", "Soraka"),
        ))

    def test_without_paddle_event_known_jungle_smite_can_be_emitted(self) -> None:
        event = merge_chat_ai_candidate(
            [],
            self._candidate(
                "LeeSin",
                spell="惩戒",
                spell_confidence=0.90,
            ),
            known_jg_hero_id="LeeSin",
        )

        self.assertIsNotNone(event)
        self.assertEqual(event["english"], "LeeSin")
        self.assertEqual(event["spell"], "惩戒")
        self.assertEqual(event["spell_score"], 0.90)
        self.assertEqual(event["source"], "local_ai_fallback_candidate")

    def test_without_paddle_event_smite_for_non_jungle_hero_is_rejected(self) -> None:
        event = merge_chat_ai_candidate(
            [],
            self._candidate("Garen", spell="惩戒", spell_confidence=0.99),
            known_jg_hero_id="LeeSin",
        )

        self.assertIsNone(event)

    def test_ai_normal_spell_without_paddle_requires_confirmed_enemy_roster(self) -> None:
        rejected = merge_chat_ai_candidate(
            [],
            self._candidate("LeeSin", spell="闪现", spell_confidence=0.99),
            known_jg_hero_id="LeeSin",
        )
        accepted = merge_chat_ai_candidate(
            [],
            self._candidate("LeeSin", spell="闪现", spell_confidence=0.99),
            known_enemy_hero_ids=("LeeSin", "Garen"),
        )

        self.assertIsNone(rejected)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted["english"], "LeeSin")
        self.assertEqual(accepted["spell"], "闪现")
        self.assertTrue(accepted["enemy_red"])

    def test_ai_normal_spell_without_paddle_needs_high_spell_confidence(self) -> None:
        event = merge_chat_ai_candidate(
            [],
            self._candidate("LeeSin", spell="闪现", spell_confidence=0.91),
            known_enemy_hero_ids=("LeeSin",),
        )
        self.assertIsNone(event)

    def test_clear_ai_spell_with_unreadable_hero_becomes_manual_review(self) -> None:
        candidate = self._candidate(
            "DefinitelyNotAWildRiftHero",
            spell="闪现",
            spell_confidence=0.97,
        )
        candidate["hero"] = None
        candidate["hero_confidence"] = 0.0

        event = merge_chat_ai_candidate([], candidate)

        self.assertIsNotNone(event)
        self.assertEqual(event["english"], "")
        self.assertEqual(event["spell"], "闪现")
        self.assertTrue(event["enemy_red"])
        self.assertTrue(event["requires_manual_review"])

    def test_unknown_ai_hero_is_rejected_for_chat(self) -> None:
        event = merge_chat_ai_candidate(
            [{
                "hero": "未确定英雄",
                "english": "",
                "spell": "闪现",
                "spell_score": 0.96,
                "confidence": 0.96,
            }],
            self._candidate("DefinitelyNotAWildRiftHero", spell="闪现"),
        )

        self.assertIsNone(event)


class LocalAIImageCropTests(unittest.TestCase):
    def test_already_single_team_is_not_cropped_again(self) -> None:
        image = Image.new("RGB", (1000, 500), "purple")

        prepared, mode = prepare_local_ai_image(
            image,
            screen_type="in_game_scoreboard",
            enemy_side="right",
            already_single_team=True,
        )

        self.assertEqual(mode, "single_team_input")
        self.assertEqual(prepared.size, image.size)
        self.assertIsNot(prepared, image)

    def test_scoreboard_left_and_right_crop_the_configured_side(self) -> None:
        image = Image.new("RGB", (1000, 500), "red")
        image.paste(Image.new("RGB", (500, 500), "blue"), (500, 0))

        left, left_mode = prepare_local_ai_image(
            image,
            screen_type="in_game_scoreboard",
            enemy_side="left",
        )
        right, right_mode = prepare_local_ai_image(
            image,
            screen_type="in_game_scoreboard",
            enemy_side="right",
        )

        self.assertEqual(left_mode, "scoreboard_left")
        self.assertEqual(right_mode, "scoreboard_right")
        self.assertEqual(left.size, (520, 500))
        self.assertEqual(right.size, (520, 500))
        self.assertEqual(left.getpixel((left.width // 2, 250)), (255, 0, 0))
        self.assertEqual(right.getpixel((right.width // 2, 250)), (0, 0, 255))


class LaneAssignmentTests(unittest.TestCase):
    @staticmethod
    def _entries(*, garen_has_smite: bool) -> list[dict]:
        hero_ids = ("Ahri", "Jinx", "Soraka", "Malphite", "Garen")
        entries = []
        for index, hero_id in enumerate(hero_ids):
            spells = []
            if garen_has_smite and hero_id == "Garen":
                spells = [{
                    "name": "惩戒",
                    "confidence": 0.96,
                    "source": "opencv_icon_template",
                }]
            entries.append({
                "hero_id": hero_id,
                "confidence": 0.90,
                "source": "opencv_template",
                "summoner_spells": spells,
                "row_index": index,
            })
        return entries

    def test_smite_icon_evidence_changes_assignment_to_jungle(self) -> None:
        without_smite = assign_lanes(self._entries(garen_has_smite=False))
        with_smite = assign_lanes(self._entries(garen_has_smite=True))

        self.assertNotEqual(without_smite["JG"]["hero_english"], "Garen")
        self.assertEqual(with_smite["JG"]["hero_english"], "Garen")
        self.assertEqual(
            with_smite["JG"]["summoner_spells"][0]["source"],
            "opencv_icon_template",
        )


if __name__ == "__main__":
    unittest.main()
