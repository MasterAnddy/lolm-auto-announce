"""传统 OCR/OpenCV 结果融合、分路和本地 AI 保守补充。"""

from __future__ import annotations

import itertools
import json
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from hero_data import champions, hero_display_name
from spell_parser import match_hero_fragment
from summoner_data import SPELL_DATA


ROOT = Path(__file__).resolve().parent
LANES = ("TOP", "JG", "MID", "ADC", "SUP")
AI_RESULT_MIN_CONFIDENCE = 0.70
AI_HERO_MIN_CONFIDENCE = 0.86
AI_EXISTING_KEEP_CONFIDENCE = 0.55
AI_MIN_RELIABLE_LANES = 3
AI_SMITE_MIN_CONFIDENCE = 0.90
AUTOMATIC_LOADING_SIDE_MIN_CONFIDENCE = 0.60


def automatic_loading_result_is_safe(payload: dict[str, Any], recognized_count: int) -> bool:
    """Only allow automatic roster writes when the enemy row is reliable."""

    result = payload.get("hybrid")
    if not isinstance(result, dict):
        result = payload
    try:
        side_confidence = float(result.get("enemy_side_confidence") or 0.0)
    except (TypeError, ValueError):
        side_confidence = 0.0
    return (
        recognized_count >= 3
        and result.get("screen_type") == "loading_screen"
        and result.get("enemy_side") in {"top", "bottom"}
        and side_confidence >= AUTOMATIC_LOADING_SIDE_MIN_CONFIDENCE
    )


def _load_role_catalog() -> dict[str, tuple[str, ...]]:
    try:
        payload = json.loads((ROOT / "data" / "hero_data.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    roles = {}
    if isinstance(payload, dict):
        for info in payload.values():
            if not isinstance(info, dict):
                continue
            hero_id = Path(str(info.get("icon", ""))).stem
            if hero_id:
                roles[hero_id] = tuple(str(role).upper() for role in info.get("roles", ()))
    return roles


HERO_ROLES = _load_role_catalog()
HERO_BY_ID = {hero["english"]: hero for hero in champions()}


def _empty_lane() -> dict[str, Any]:
    return {
        "hero": None,
        "hero_english": "",
        "hero_confidence": 0.0,
        "hero_source": "unrecognized",
        "summoner_spells": [],
        "row_index": None,
    }


def fuse_hero(
    ocr_hero_id: str,
    ocr_confidence: float,
    template_result: dict[str, Any] | None,
    ocr_source: str = "paddleocr",
) -> dict[str, Any]:
    template_result = template_result or {}
    template_id = str(template_result.get("name") or "")
    template_confidence = float(template_result.get("confidence") or 0.0)
    candidates = list(template_result.get("candidates") or [])
    top_candidate = candidates[0] if candidates else {}
    auxiliary_agreement = (
        ocr_hero_id
        and str(top_candidate.get("name") or "") == ocr_hero_id
        and float(top_candidate.get("confidence") or 0.0) >= 0.40
        and float(template_result.get("margin") or 0.0) >= 0.03
    )
    ocr_confidence = max(0.0, min(1.0, float(ocr_confidence or 0.0)))
    if ocr_hero_id and ocr_source in {"learned_manual", "manual"}:
        return {
            "hero_id": ocr_hero_id,
            "confidence": ocr_confidence,
            "source": "learned_manual",
        }
    if (template_id and template_id == ocr_hero_id) or auxiliary_agreement:
        agreed_id = template_id or ocr_hero_id
        supporting_confidence = max(
            template_confidence,
            float(top_candidate.get("confidence") or 0.0),
        )
        confidence = min(0.99, max(supporting_confidence, ocr_confidence) + 0.05)
        return {"hero_id": agreed_id, "confidence": confidence, "source": "opencv_template+paddleocr"}
    if template_id and (not ocr_hero_id or template_confidence >= ocr_confidence + 0.08):
        return {"hero_id": template_id, "confidence": template_confidence, "source": "opencv_template"}
    if ocr_hero_id:
        source = ocr_source or "paddleocr"
        confidence = ocr_confidence
        if template_id and template_id != ocr_hero_id:
            source = f"{source}_template_disagreement"
            confidence = min(confidence, 0.69)
        return {"hero_id": ocr_hero_id, "confidence": confidence, "source": source}
    return {"hero_id": "", "confidence": 0.0, "source": "unrecognized"}


def _assignment_score(entry: dict[str, Any], lane: str, position: int) -> float:
    score = 0.0
    if position == LANES.index(lane):
        score += 0.58
    hero_id = str(entry.get("hero_id") or "")
    if lane in HERO_ROLES.get(hero_id, ()):
        score += 0.34
    spells = {spell.get("name") for spell in entry.get("summoner_spells", ())}
    if "惩戒" in spells:
        score += 1.25 if lane == "JG" else -1.25
    elif lane == "JG" and HERO_ROLES.get(hero_id) == ("JG",):
        score += 0.16
    return score


def assign_lanes(
    entries: list[dict[str, Any]],
    language: str = "zh-Hans",
) -> dict[str, dict[str, Any]]:
    entries = [dict(entry) for entry in entries[:5]]
    if not entries:
        return {lane: _empty_lane() for lane in LANES}
    occurrences: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        hero_id = str(entry.get("hero_id") or "")
        if hero_id:
            occurrences.setdefault(hero_id, []).append(index)
    for duplicate_indices in occurrences.values():
        if len(duplicate_indices) < 2:
            continue
        keep = max(duplicate_indices, key=lambda index: float(entries[index].get("confidence", 0.0)))
        for index in duplicate_indices:
            if index != keep:
                entries[index].update({
                    "hero_id": "",
                    "confidence": 0.0,
                    "source": "duplicate_rejected",
                })
    best: tuple[float, tuple[str, ...]] | None = None
    for lane_order in itertools.permutations(LANES, len(entries)):
        score = sum(
            _assignment_score(entry, lane, index)
            for index, (entry, lane) in enumerate(zip(entries, lane_order))
        )
        if best is None or score > best[0]:
            best = (score, lane_order)
    lanes = {lane: _empty_lane() for lane in LANES}
    for entry, lane in zip(entries, best[1] if best else LANES):
        hero_id = str(entry.get("hero_id") or "")
        hero = HERO_BY_ID.get(hero_id)
        lanes[lane] = {
            "hero": hero_display_name(hero, language) if hero else None,
            "hero_english": hero_id if hero else "",
            "hero_confidence": float(entry.get("confidence") or 0.0),
            "hero_source": str(entry.get("source") or "unrecognized"),
            "summoner_spells": list(entry.get("summoner_spells") or []),
            "row_index": entry.get("row_index"),
        }
    return lanes


def build_result(
    *,
    screen_type: str,
    enemy_side: str,
    entries: list[dict[str, Any]],
    message: str = "传统识别完成",
    language: str = "zh-Hans",
) -> dict[str, Any]:
    lanes = assign_lanes(entries, language)
    missing = [lane for lane in LANES if not lanes[lane]["hero"]]
    sources = {
        lane_data["hero_source"]
        for lane_data in lanes.values()
        if lane_data["hero"]
    }
    recognition_source = "paddleocr_opencv"
    if sources == {"opencv_template"}:
        recognition_source = "opencv_template"
    elif sources == {"paddleocr"}:
        recognition_source = "paddleocr"
    return {
        "ok": not missing,
        "screen_type": screen_type,
        "enemy_side": enemy_side,
        "recognition_source": recognition_source,
        "lanes": lanes,
        "missing_lanes": missing,
        "message": message,
        "hero_language": language,
        "debug_dir": None,
    }


def screenshot_needs_local_ai(result: dict[str, Any]) -> bool:
    lanes = result.get("lanes", {})
    recognized = [data for data in lanes.values() if data.get("hero")]
    if len(recognized) < 5:
        return True
    if any(float(data.get("hero_confidence", 0.0)) < 0.70 for data in recognized):
        return True
    if result.get("screen_type") not in {"loading_screen", "in_game_scoreboard"}:
        return True
    if result.get("screen_type") == "in_game_scoreboard" and result.get("enemy_side") not in {"left", "right"}:
        return True
    # 载入界面的敌我上下排是传统算法推断出来的。即便五名英雄都读到了，
    # 低可信的上下排也必须让视觉模型只检查候选敌方排，避免把己方写入面板。
    if (
        result.get("screen_type") == "loading_screen"
        and float(result.get("enemy_side_confidence", 1.0)) < 0.60
    ):
        return True
    jg_spells = {spell.get("name") for spell in lanes.get("JG", {}).get("summoner_spells", ())}
    return "惩戒" not in jg_spells


def merge_chat_ai_candidate(
    base_events: list[dict[str, Any]],
    ai_candidate: dict[str, Any],
    *,
    known_jg_hero_id: str = "",
    known_enemy_hero_ids: tuple[str, ...] = (),
    language: str = "zh-Hans",
) -> dict[str, Any] | None:
    """把聊天 ROI 的 AI 候选保守合入 PaddleOCR 事件，不触碰任何 GUI/计时器。"""
    if float(ai_candidate.get("confidence", 0.0)) < AI_RESULT_MIN_CONFIDENCE:
        return None
    hero = ai_candidate.get("hero") or {}
    hero_id = hero.get("english") if isinstance(hero, dict) else ""
    hero_confidence = float(ai_candidate.get("hero_confidence", 0.0))
    spell = str(ai_candidate.get("spell") or "")
    spell_confidence = float(ai_candidate.get("spell_confidence", 0.0))
    # A visually clear spell with an unreadable target still needs a manual
    # confirmation task. The live worker calls this only for a frame with a
    # strong enemy-red text-line score, and the outer bridge requires
    # ``enemy_red=True`` before exposing the review.
    if hero_id not in HERO_BY_ID or hero_confidence < AI_HERO_MIN_CONFIDENCE:
        if (
            not base_events
            and not hero_id
            and spell in SPELL_DATA
            and spell_confidence >= 0.94
        ):
            return {
                "hero": "未确定英雄",
                "english": "",
                "spell": spell,
                "hero_score": 0.0,
                "spell_score": spell_confidence,
                "confidence": spell_confidence,
                "source": "local_ai_spell_candidate_needs_review",
                "enemy_red": True,
                "requires_manual_review": True,
            }
        return None

    allowed_enemy_ids = {str(value) for value in known_enemy_hero_ids if str(value)}
    if allowed_enemy_ids and hero_id not in allowed_enemy_ids:
        return None

    # In Wild Rift ping text, the hero inside parentheses belongs to the player
    # who sent the signal. The cooldown target appears after the closing
    # parenthesis. Local vision models occasionally select that very clear
    # parenthesized sender instead of the smaller target name; never allow such
    # a candidate to enter the enemy timer.
    candidate_texts = [str(ai_candidate.get("raw_text") or "")]
    candidate_texts.extend(str(event.get("raw") or "") for event in base_events)
    for text in candidate_texts:
        for sender_fragment in re.findall(r"[（(]([^）)]{1,32})[）)]", text):
            sender = match_hero_fragment(sender_fragment, minimum=0.72, language=language)
            if sender and str(sender.get("english") or "") == hero_id:
                return None

    base_event = next((event for event in base_events if event.get("spell")), None)
    if base_event is not None:
        existing_id = str(base_event.get("english") or "")
        existing_confidence = float(
            base_event.get("hero_score", base_event.get("confidence", 0.0)) or 0.0
        )
        if existing_id and (
            existing_confidence >= AI_EXISTING_KEEP_CONFIDENCE
            or str(base_event.get("source") or "") in {"manual", "learned_manual"}
        ):
            return dict(base_event)
        merged = dict(base_event)
        spell_confidence = float(
            base_event.get("spell_score", base_event.get("score", 0.0)) or 0.0
        )
        merged.update({
            "hero": hero_display_name(HERO_BY_ID[hero_id], language),
            "english": hero_id,
            "hero_score": hero_confidence,
            "confidence": min(hero_confidence, spell_confidence),
            "source": "paddleocr+local_ai_hero_candidate",
        })
        if not allowed_enemy_ids:
            # With no loading/scoreboard roster, the model's hero is only a
            # suggestion. It must be confirmed locally or in Discord instead
            # of creating an enemy row and timer by itself.
            merged["requires_manual_review"] = True
        return merged

    # With no traditional text event, a visual-model candidate is allowed only
    # when it points to an already confirmed enemy roster member. The caller
    # invokes this path only after the frame itself contains an enemy-red,
    # text-like notification row. This recovers a brief Flash/Ghost ping that
    # disappeared before OCR without letting ordinary game icons create a CD.
    if spell not in SPELL_DATA:
        return None
    required_spell_confidence = AI_SMITE_MIN_CONFIDENCE if spell == "惩戒" else 0.92
    if spell_confidence < required_spell_confidence:
        return None
    if allowed_enemy_ids:
        if hero_id not in allowed_enemy_ids:
            return None
    elif hero_id != known_jg_hero_id or spell != "惩戒":
        return None
    return {
        "hero": hero_display_name(HERO_BY_ID[hero_id], language),
        "english": hero_id,
        "spell": spell,
        "hero_score": hero_confidence,
        "spell_score": spell_confidence,
        "confidence": min(hero_confidence, spell_confidence),
        "source": "local_ai_fallback_candidate",
        "enemy_red": True,
    }


def prepare_local_ai_image(
    image: Image.Image,
    *,
    screen_type: str,
    enemy_side: str,
    enemy_box: tuple[int, int, int, int] | None = None,
    already_single_team: bool = False,
) -> tuple[Image.Image, str]:
    if already_single_team:
        return image.copy(), "single_team_input"
    if enemy_box:
        x1, y1, x2, y2 = enemy_box
        crop = image.crop((x1, y1, x2, y2))
        if crop.width > 0 and crop.height > 0:
            return crop, "traditional_enemy_roi"
    if screen_type == "in_game_scoreboard" and image.width >= image.height * 1.3:
        if enemy_side == "left":
            return image.crop((int(image.width * 0.02), 0, int(image.width * 0.54), image.height)), "scoreboard_left"
        return image.crop((int(image.width * 0.46), 0, int(image.width * 0.98), image.height)), "scoreboard_right"
    return image.copy(), "single_team_input"


def merge_local_ai_result(
    base: dict[str, Any],
    ai_result: dict[str, Any],
) -> dict[str, Any]:
    if float(ai_result.get("confidence", 0.0)) < AI_RESULT_MIN_CONFIDENCE:
        return deepcopy(base)
    base_screen = str(base.get("screen_type") or "unknown")
    ai_screen = str(ai_result.get("screen_type") or "unknown")
    if base_screen != "unknown" and ai_screen not in {"unknown", base_screen}:
        return deepcopy(base)
    base_side = str(base.get("enemy_side") or "unknown")
    ai_side = str(ai_result.get("enemy_side") or "unknown")
    if base_side != "unknown" and ai_side not in {"unknown", "single_team", base_side}:
        return deepcopy(base)
    # merge 是最后一道信任边界：即使调用方绕过了 LocalVisionAIClient 的
    # JSON 校验，也不能让未知英雄或同一英雄伪造出的“三路”通过门槛。
    reliable_ai_ids = {
        str(data.get("hero", {}).get("english") or "")
        for data in ai_result.get("lanes", {}).values()
        if isinstance(data, dict)
        and isinstance(data.get("hero"), dict)
        and str(data.get("hero", {}).get("english") or "") in HERO_BY_ID
        and float(data.get("hero_confidence", 0.0)) >= AI_HERO_MIN_CONFIDENCE
    }
    if len(reliable_ai_ids) < AI_MIN_RELIABLE_LANES:
        return deepcopy(base)

    merged = deepcopy(base)
    used_ids = {
        data.get("hero_english")
        for data in merged.get("lanes", {}).values()
        if data.get("hero_english")
        and (
            float(data.get("hero_confidence", 0.0)) >= AI_EXISTING_KEEP_CONFIDENCE
            or str(data.get("hero_source") or "") in {"manual", "learned_manual"}
        )
    }
    added_heroes = []
    for lane in LANES:
        ai_lane = ai_result.get("lanes", {}).get(lane, {})
        hero = ai_lane.get("hero") or {}
        hero_id = hero.get("english") if isinstance(hero, dict) else ""
        hero_confidence = float(ai_lane.get("hero_confidence", 0.0))
        if (
            not hero_id
            or hero_id not in HERO_BY_ID
            or hero_confidence < AI_HERO_MIN_CONFIDENCE
            or hero_id in used_ids
        ):
            continue
        existing = merged["lanes"].get(lane, _empty_lane())
        if existing.get("hero") and (
            float(existing.get("hero_confidence", 0.0)) >= AI_EXISTING_KEEP_CONFIDENCE
            or str(existing.get("hero_source") or "") in {"manual", "learned_manual"}
        ):
            continue
        merged["lanes"][lane] = {
            **existing,
            "hero": hero_display_name(
                HERO_BY_ID[hero_id], str(merged.get("hero_language") or "zh-Hans")
            ),
            "hero_english": hero_id,
            "hero_confidence": hero_confidence,
            "hero_source": "local_ai_fallback",
        }
        used_ids.add(hero_id)
        added_heroes.append(lane)

    added_smite = False
    ai_jg = ai_result.get("lanes", {}).get("JG", {})
    merged_jg = merged.get("lanes", {}).get("JG", {})
    ai_jg_hero = ai_jg.get("hero") or {}
    if (
        merged_jg.get("hero_english")
        and ai_jg_hero.get("english") == merged_jg.get("hero_english")
        and float(ai_jg.get("hero_confidence", 0.0)) >= AI_HERO_MIN_CONFIDENCE
    ):
        spells = list(merged_jg.get("summoner_spells", ()))
        if not any(spell.get("name") == "惩戒" for spell in spells):
            smite = next((
                spell for spell in ai_jg.get("summoner_spells", ())
                if spell.get("name") == "惩戒"
                and float(spell.get("confidence", 0.0)) >= AI_SMITE_MIN_CONFIDENCE
            ), None)
            if smite:
                spells.append({
                    "name": "惩戒",
                    "confidence": float(smite["confidence"]),
                    "source": "local_ai_fallback",
                })
                merged_jg["summoner_spells"] = spells[:2]
                added_smite = True

    merged["missing_lanes"] = [lane for lane in LANES if not merged["lanes"][lane].get("hero")]
    merged["ok"] = not merged["missing_lanes"]
    if added_heroes or added_smite:
        merged["recognition_source"] = "paddleocr_opencv_with_local_ai_fallback"
        details = []
        if added_heroes:
            details.append(f"AI 补充 {len(added_heroes)} 路英雄")
        if added_smite:
            details.append("JG 惩戒")
        merged["message"] = "传统识别完成，" + "和".join(details)
    return merged


def save_debug_bundle(
    image: Image.Image,
    traditional: dict[str, Any],
    ai_raw: dict[str, Any] | None,
    final: dict[str, Any],
    ai_image: Image.Image | None = None,
) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory = ROOT / "debug_recognition" / timestamp
    directory.mkdir(parents=True, exist_ok=True)
    image.save(directory / "input.png")
    if ai_image is not None:
        ai_image.save(directory / "local_ai_input.jpg", quality=90)
    for filename, payload in (
        ("traditional_result.json", traditional),
        ("local_ai_raw_result.json", ai_raw or {"called": False}),
        ("final_result.json", final),
    ):
        (directory / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    return str(directory)
