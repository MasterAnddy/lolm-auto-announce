"""召唤师技能提示的右到左解析和多帧投票。"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache

from hero_data import champions, hero_display_name, hero_recognition_aliases
from summoner_data import spell_alias_map


SPELL_ALIASES = spell_alias_map(include_aram=True)

# 彩色单字在低分辨率画面中出现过的形近 OCR 结果。
TARGET_OCR_ALIASES = {"Jhin": ["烬", "尽", "下", "伊", "辶"]}


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "").replace("(", "（").replace(")", "）").lower()


def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right).ratio()


def best_suffix(text: str, candidates: list[str]):
    return _best_suffix_above(text, candidates, 0.0)


def _best_suffix_above(text: str, candidates, floor: float):
    """Return the first (score, candidate, fragment) whose score beats ``floor``.

    Same result as scoring every suffix with :func:`similarity` and keeping the
    first strictly higher score, but much cheaper: ``real_quick_ratio`` and
    ``quick_ratio`` are exact upper bounds of ``ratio`` (same denominator), so
    a pair whose bound cannot beat the current best is skipped without the
    expensive matching-block search. The matcher is reused per candidate
    because ``SequenceMatcher`` caches its analysis of the second sequence.
    """
    best = (floor, "", "")
    matcher = SequenceMatcher(None)
    text_length = len(text)
    for candidate in candidates:
        matcher.set_seq2(candidate)
        previous = None
        for size in range(max(1, len(candidate) - 1), len(candidate) + 2):
            fragment = text[-size:] if text_length >= size else text
            if fragment == previous:
                # A short text repeats the same fragment; an equal score can
                # never be strictly higher than the one already considered.
                continue
            previous = fragment
            matcher.set_seq1(fragment)
            if matcher.real_quick_ratio() <= best[0] or matcher.quick_ratio() <= best[0]:
                continue
            score = matcher.ratio()
            if score > best[0]:
                best = (score, candidate, fragment)
    return best


@lru_cache(maxsize=None)
def _hero_alias_table(language: str | None) -> tuple[tuple[dict, tuple[str, ...]], ...]:
    """Normalized OCR aliases per hero; the champion catalog is static data."""
    table = []
    for hero in champions():
        aliases = [
            *hero_recognition_aliases(hero, language),
            *TARGET_OCR_ALIASES.get(hero["english"], []),
        ]
        table.append((hero, tuple(normalize(alias) for alias in aliases)))
    return tuple(table)


def _best_hero_match(compact: str, language: str | None) -> tuple[float, dict | None, str, str]:
    """Best (score, hero, fragment, alias); the first hero wins a tie."""
    best = (0.0, None, "", "")
    for hero, aliases in _hero_alias_table(language):
        # Only a strictly better hero can replace the current best, so the
        # current best score is a safe pruning floor for this hero.
        score, matched_alias, fragment = _best_suffix_above(compact, aliases, best[0])
        if score > best[0]:
            best = (score, hero, fragment, matched_alias)
    return best


def match_hero_fragment(
    text: str,
    minimum: float = 0.60,
    language: str | None = None,
) -> dict | None:
    """优先用所选语言匹配英雄，失败后才使用全语言兜底。

    用户选择的语言必须参与准确率决策，而不只是控制显示名称。因此先
    使用该语言的正式名和 OCR 纠错别名；只有没有达到接受门槛时，才允许
    其他语言的名字作为兼容混合直播文本的回退。
    """
    # “一/丨”是低分辨率下最常见的连接符误识别，不应算进英雄名。
    compact = normalize(text).strip("-—－_·.。:：一丨")
    def best_match(*, all_languages: bool) -> tuple[float, dict | None, str, str]:
        return _best_hero_match(compact, None if all_languages else language)

    passes_threshold = lambda value: (
        value[1] is not None
        and value[0] >= (1.0 if len(value[3]) <= 2 else minimum)
    )
    selected = best_match(all_languages=(language is None))
    best = selected
    if language is not None and not passes_threshold(selected):
        best = best_match(all_languages=True)
    score, hero, fragment, matched_alias = best
    if not passes_threshold(best):
        return None
    return {
        "hero": hero_display_name(hero, language or "zh-Hans"),
        "english": hero["english"],
        "hero_score": score,
        "hero_ocr": fragment,
    }


def parse_spell_text(text: str, language: str | None = None) -> dict | None:
    """忽略标记者信息，从最右侧解析“目标英雄－技能”。"""
    original = str(text or "")
    compact = normalize(original)
    if not compact:
        return None
    # “传送门” is a map/environment object, not the Teleport summoner spell.
    # Its three-character form can also fuzzy-match the alias “传送术” at 2/3,
    # so an end-boundary check alone is insufficient.
    if any(phrase in compact for phrase in (
        "传送门", "傳送門", "teleportportal", "teleportgate",
    )):
        return None

    spell_matches = []
    # Paddle commonly returns the English target and spell as separate OCR
    # boxes. Their grouping used to erase the gap, and even a normal OCR line
    # such as ``Vladimir Flash`` became ``vladimirflash`` before the word-
    # boundary check. Preserve evidence from the final original ASCII token so
    # a dropped hyphen/space is recoverable without accepting IDs like
    # ``TestIDghost`` or shop text such as ``Zeal``.
    ascii_tail_match = re.search(r"([A-Za-z0-9]+)[^A-Za-z0-9]*$", original)
    ascii_tail = normalize(ascii_tail_match.group(1)) if ascii_tail_match else ""
    for canonical, aliases in SPELL_ALIASES.items():
        for alias in aliases:
            alias = normalize(alias)
            if re.fullmatch(r"[a-z0-9]+", alias) and ascii_tail:
                minimum_spell_score = 0.86 if len(alias) <= 4 else 0.80
                if abs(len(ascii_tail) - len(alias)) <= 1:
                    token_score = similarity(ascii_tail, alias)
                    if token_score >= minimum_spell_score:
                        spell_matches.append((
                            token_score,
                            len(compact) - len(ascii_tail),
                            canonical,
                            ascii_tail,
                        ))
            # 技能位于最右侧，只在末尾附近匹配并允许一个 OCR 错字。
            tail = compact[-max(8, len(alias) + 3):]
            for start in range(max(0, len(tail) - len(alias) - 2), len(tail)):
                fragment = tail[start:start + len(alias)]
                # 不允许用末尾一个字符去模糊命中两字技能，例如 T→TP、现→闪现。
                if len(fragment) != len(alias):
                    continue
                absolute_start = len(compact) - len(tail) + start
                absolute_end = absolute_start + len(alias)
                # A spell token must end the notification (apart from harmless
                # punctuation).  Environment messages such as “传送门” used to
                # match the inner “传送” substring and create a fake Teleport
                # event.  The same boundary also rejects grouped OCR text that
                # has another word appended after a spell name.
                trailing = compact[absolute_end:]
                if any(character.isalnum() for character in trailing):
                    continue
                # 英文技能名必须是独立词。否则计分板玩家 ID ``TestIDghost``
                # 或 OCR 少一个字母后的 ``TestIDghos`` 会被高分误判成幽灵疾步。
                if re.fullmatch(r"[a-z0-9]+", alias):
                    before = compact[absolute_start - 1] if absolute_start > 0 else ""
                    after = compact[absolute_end] if absolute_end < len(compact) else ""
                    if (before and before.isascii() and before.isalnum()) or (
                        after and after.isascii() and after.isalnum()
                    ):
                        continue
                score = similarity(fragment, alias)
                # Short English item/UI words are especially dangerous fuzzy
                # matches: the shop item ``Zeal`` previously became ``Heal``
                # at 0.75 and could start a completely fictitious cooldown.
                # Keep one-character OCR tolerance for longer spell names, but
                # require short English spell tokens to be effectively exact.
                if re.fullmatch(r"[a-z0-9]+", alias):
                    minimum_spell_score = 0.86 if len(alias) <= 4 else 0.80
                else:
                    minimum_spell_score = 0.66
                if score >= minimum_spell_score:
                    spell_matches.append((score, absolute_start, canonical, fragment))
    if not spell_matches:
        return None
    spell_score, spell_start, spell, spell_ocr = max(spell_matches, key=lambda item: (item[0], item[1]))

    prefix = compact[:spell_start].rstrip("-—－_·.。:：一丨")
    # 括号内属于标记者英雄，连同更左侧玩家 ID 全部丢弃。
    if "）" in prefix:
        prefix = prefix.rsplit("）", 1)[1]
    prefix = prefix.rstrip("-—－_·.。:：一丨")

    hero_match = match_hero_fragment(prefix, language=language)
    if hero_match is None:
        return {"hero": "未确定英雄", "english": "", "spell": spell, "score": spell_score, "raw": text}
    return {
        "hero": hero_match["hero"],
        "english": hero_match["english"],
        "spell": spell,
        "score": min(spell_score, hero_match["hero_score"]),
        "hero_score": hero_match["hero_score"],
        "spell_score": spell_score,
        "hero_ocr": hero_match["hero_ocr"],
        "spell_ocr": spell_ocr,
        "raw": text,
    }


def vote_results(results: list[dict], total_frames: int | None = None) -> dict | None:
    valid = [result for result in results if result and result.get("hero") != "未确定英雄"]
    if not valid:
        return None
    counts = Counter((result["hero"], result["english"], result["spell"]) for result in valid)
    (hero, english, spell), votes = counts.most_common(1)[0]
    denominator = total_frames or len(results) or 1
    return {
        "hero": hero,
        "english": english,
        "spell": spell,
        "votes": votes,
        "frames": denominator,
        "confidence": votes / denominator,
    }


def vote_all_results(
    frame_results: list[list[dict]],
    total_frames: int | None = None,
    minimum_ratio: float = 0.40,
) -> list[dict]:
    """对每个“英雄＋技能”分别投票，同一帧中的重复识别只计一票。"""
    counts: Counter = Counter()
    for results in frame_results:
        unique = {
            (result["hero"], result.get("english", ""), result["spell"])
            for result in results
            if result and result.get("hero") != "未确定英雄"
        }
        counts.update(unique)
    denominator = total_frames or len(frame_results) or 1
    minimum_votes = max(1, int(denominator * minimum_ratio + 0.999))
    voted = []
    for (hero, english, spell), votes in counts.most_common():
        if votes < minimum_votes:
            continue
        voted.append({
            "hero": hero,
            "english": english,
            "spell": spell,
            "votes": votes,
            "frames": denominator,
            "confidence": votes / denominator,
        })
    return voted
