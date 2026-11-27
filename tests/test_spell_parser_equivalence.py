"""The pruned fuzzy matcher must return exactly what brute force returns.

``spell_parser`` skips suffix comparisons whose upper bound cannot beat the
current best score. These tests compare it with the plain "score every pair"
search on noisy OCR-like text, so a future speed change cannot silently change
which hero or spell is recognized.
"""

from __future__ import annotations

import random
import unittest
from difflib import SequenceMatcher

import spell_parser
from hero_data import champions, hero_recognition_aliases

LANGUAGES = (None, "zh-Hans", "zh-CN", "zh-Hant", "ja", "en")


def brute_force_best_suffix(text: str, candidates) -> tuple[float, str, str]:
    best = (0.0, "", "")
    for candidate in candidates:
        for size in range(max(1, len(candidate) - 1), len(candidate) + 2):
            fragment = text[-size:] if len(text) >= size else text
            score = SequenceMatcher(None, fragment, candidate).ratio()
            if score > best[0]:
                best = (score, candidate, fragment)
    return best


def brute_force_best_hero(compact: str, language: str | None):
    best = (0.0, None, "", "")
    for hero in champions():
        aliases = [
            *hero_recognition_aliases(hero, language),
            *spell_parser.TARGET_OCR_ALIASES.get(hero["english"], []),
        ]
        aliases = [spell_parser.normalize(alias) for alias in aliases]
        score, alias, fragment = brute_force_best_suffix(compact, aliases)
        if score > best[0]:
            best = (score, hero["english"], fragment, alias)
    return best


def noisy_corpus(seed: int, size: int) -> list[str]:
    """Hero and spell names with OCR-style drops, swaps and extra characters."""
    rng = random.Random(seed)
    names = sorted({
        value
        for hero in champions()
        for value in (*hero["aliases"], hero["english"], hero["english_name"])
        if value
    })
    spells = sorted({alias for aliases in spell_parser.SPELL_ALIASES.values() for alias in aliases})
    alphabet = "".join(sorted(set("".join(names + spells)))) + "-—－ （）·丨一"

    def noisy(text: str, rate: float) -> str:
        out = []
        for character in text:
            roll = rng.random()
            if roll < rate / 3:
                continue
            if roll < 2 * rate / 3:
                out.append(rng.choice(alphabet))
                continue
            out.append(character)
            if roll < rate:
                out.append(rng.choice(alphabet))
        return "".join(out)

    corpus = ["", "—", "Zeal", "TestIDghost", "传送门", "烬－闪现"]
    while len(corpus) < size:
        hero, spell = rng.choice(names), rng.choice(spells)
        corpus.append(rng.choice((
            f"{noisy(hero, 0.15)}－{noisy(spell, 0.15)}",
            f"玩家（{rng.choice(names)}）{noisy(hero, 0.2)}-{spell}",
            noisy(hero, 0.4),
            "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 12))),
        )))
    return corpus


class PrunedMatcherEquivalenceTests(unittest.TestCase):
    def test_best_suffix_matches_brute_force(self):
        spells = [spell_parser.normalize(alias) for aliases in spell_parser.SPELL_ALIASES.values() for alias in aliases]
        heroes = [spell_parser.normalize(hero["english_name"]) for hero in champions()][:60]
        for text in noisy_corpus(seed=7, size=300):
            compact = spell_parser.normalize(text)
            for candidates in (spells, heroes):
                with self.subTest(text=text):
                    self.assertEqual(
                        spell_parser.best_suffix(compact, candidates),
                        brute_force_best_suffix(compact, candidates),
                    )

    def test_best_hero_matches_brute_force_in_every_language(self):
        for text in noisy_corpus(seed=11, size=36):
            compact = spell_parser.normalize(text)
            for language in LANGUAGES:
                with self.subTest(text=text, language=language):
                    score, hero, fragment, alias = spell_parser._best_hero_match(compact, language)
                    self.assertEqual(
                        (score, hero["english"] if hero else None, fragment, alias),
                        brute_force_best_hero(compact, language),
                    )


if __name__ == "__main__":
    unittest.main()
