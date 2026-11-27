from __future__ import annotations

from collections import Counter
import unittest

try:
    from opencv_templates import SPELL_FILES, SPELL_TEMPLATE_DIR, TemplateMatcher
except ModuleNotFoundError as exc:
    if exc.name == "cv2":
        SPELL_FILES = {}
        SPELL_TEMPLATE_DIR = None
        TemplateMatcher = None
    else:
        raise


@unittest.skipIf(TemplateMatcher is None, "OpenCV is installed in the OCR environment only")
class OpenCVTemplateTests(unittest.TestCase):
    def test_each_supported_wild_rift_spell_has_multiple_artwork_variants(self):
        has_spell_images = SPELL_TEMPLATE_DIR is not None and any(
            path.stem.split("__", 1)[0] in SPELL_FILES
            for path in SPELL_TEMPLATE_DIR.glob("*.png")
        )
        if not has_spell_images:
            self.skipTest("画像を同梱していないため")
        matcher = TemplateMatcher.__new__(TemplateMatcher)
        counts = Counter(template.name for template in matcher._load_spells())
        expected = {
            "闪现", "点燃", "治疗术", "屏障", "虚弱", "幽灵疾步", "惩戒",
        }
        self.assertEqual(set(counts), expected)
        self.assertTrue(all(counts[name] >= 2 for name in expected), counts)

    def test_artwork_variants_are_collapsed_before_margin_is_calculated(self):
        decision = TemplateMatcher._decision(
            [("闪现", 0.91), ("闪现", 0.90), ("点燃", 0.70)],
            minimum=0.80,
            margin_minimum=0.10,
            source="opencv_icon_template",
        )
        self.assertEqual(decision["name"], "闪现")
        self.assertAlmostEqual(decision["margin"], 0.21)
        self.assertEqual([item["name"] for item in decision["candidates"]], ["闪现", "点燃"])


if __name__ == "__main__":
    unittest.main()
