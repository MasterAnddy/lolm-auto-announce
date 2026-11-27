import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from stage_classifier import (
    BACKBONE_PATH,
    CURRENT_MODEL_DIR,
    LearnedStageClassifier,
    StagePrediction,
    StageSampleCollector,
    apply_learned_loading_gate,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURE_FIXTURE = ROOT / "tests" / "fixtures" / "stage_classifier_features.npz"


class StageClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = LearnedStageClassifier()
        cls.features = np.load(FEATURE_FIXTURE, allow_pickle=False)

    def test_portable_model_files_are_present(self) -> None:
        self.assertTrue(BACKBONE_PATH.is_file())
        self.assertTrue((CURRENT_MODEL_DIR / "stage_head.npz").is_file())
        self.assertTrue((CURRENT_MODEL_DIR / "stage_meta.json").is_file())
        self.assertTrue(self.model.available, self.model.error)
        # Exercise the packaged ONNX backbone without retaining a real stream
        # screenshot in the source handoff.
        prediction = self.model.predict(Image.new("RGB", (640, 360), "#182132"))
        self.assertTrue(prediction.available, prediction.error)

    def predict_fixture(self, name: str):
        return self.model.predict_feature(self.features[name])

    def test_current_champion_select_false_positive_is_vetoed(self) -> None:
        prediction = self.predict_fixture("champion_select_false_positive")
        self.assertEqual(prediction.label, "not_loading")
        self.assertLess(prediction.loading_probability, 0.10)
        classification = {
            "screen_type": "loading",
            "screen_label": "加载界面",
            "confidence": 0.76,
            "scores": {"loading": 0.76, "draft": 0.30, "game": 0.20},
            "loading_layout": "cards",
        }
        gated = apply_learned_loading_gate(
            classification,
            prediction,
            loading_threshold=self.model.loading_auto_threshold,
            margin_threshold=self.model.loading_margin_threshold,
        )
        self.assertNotEqual(gated["screen_type"], "loading")
        self.assertTrue(gated["learned_loading_veto"])

    def test_current_result_false_positive_is_vetoed(self) -> None:
        prediction = self.predict_fixture("result_false_positive")
        self.assertEqual(prediction.label, "not_loading")
        self.assertLess(prediction.loading_probability, 0.10)

    def test_real_loading_screen_passes_learned_gate(self) -> None:
        prediction = self.predict_fixture("real_loading")
        self.assertEqual(prediction.label, "loading")
        self.assertGreater(prediction.loading_probability, 0.90)
        classification = {
            "screen_type": "loading",
            "screen_label": "加载界面",
            "confidence": 0.91,
            "scores": {"loading": 0.91, "draft": 0.10, "game": 0.20},
            "loading_layout": "cards",
        }
        gated = apply_learned_loading_gate(
            classification,
            prediction,
            loading_threshold=self.model.loading_auto_threshold,
            margin_threshold=self.model.loading_margin_threshold,
        )
        self.assertEqual(gated["screen_type"], "loading")
        self.assertFalse(gated["learned_loading_veto"])

    def test_missing_model_preserves_rule_result(self) -> None:
        classification = {
            "screen_type": "loading", "screen_label": "加载界面",
            "confidence": 0.8, "scores": {"loading": 0.8},
            "loading_layout": "cards",
        }
        gated = apply_learned_loading_gate(
            classification, StagePrediction(False, error="missing")
        )
        self.assertEqual(gated["screen_type"], "loading")
        self.assertFalse(gated["learned_loading_veto"])

    def test_collector_deduplicates_difficult_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            collector = StageSampleCollector(Path(directory))
            image = Image.new("RGB", (640, 360), "#182132")
            prediction = {
                "available": True, "label": "not_loading",
                "confidence": 0.55, "margin": 0.10,
            }
            rules = {"screen_type": "loading", "rule_screen_type": "loading"}
            first = collector.maybe_save(
                image, prediction=prediction, rule_result=rules, min_interval=0
            )
            second = collector.maybe_save(
                image, prediction=prediction, rule_result=rules, min_interval=0
            )
            self.assertIsNotNone(first)
            self.assertIsNone(second)


if __name__ == "__main__":
    unittest.main()
