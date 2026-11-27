"""Portable learned gate for deciding whether a frame is a real loading screen.

The ImageNet backbone stays frozen and is shared by every trained head.  Only a
small NumPy ridge head is trained locally, so target computers need ONNX
Runtime for inference but never need PyTorch, CUDA, or the training images.
"""

from __future__ import annotations

import io
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models" / "stage_classifier"
BACKBONE_PATH = MODEL_ROOT / "mobilenetv2-12.onnx"
CURRENT_MODEL_DIR = MODEL_ROOT / "current"
LABELS_PATH = MODEL_ROOT / "labels.json"
INBOX_DIR = ROOT / "data" / "stage_training" / "inbox"
DEFAULT_CLASSES = ("loading", "not_loading")


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponent = np.exp(np.clip(shifted, -60.0, 60.0))
    return exponent / np.maximum(exponent.sum(axis=-1, keepdims=True), 1e-12)


def _letterbox(image: Image.Image, size: int = 224) -> Image.Image:
    source = image.convert("RGB")
    source.thumbnail((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (10, 14, 21))
    x = (size - source.width) // 2
    y = (size - source.height) // 2
    canvas.paste(source, (x, y))
    return canvas


def preprocess_images(images: Iterable[Image.Image]) -> np.ndarray:
    """Convert PIL frames to MobileNetV2's NCHW ImageNet input."""
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    rows: list[np.ndarray] = []
    for image in images:
        array = np.asarray(_letterbox(image), dtype=np.float32) / 255.0
        array = (array - mean) / std
        rows.append(np.transpose(array, (2, 0, 1)))
    if not rows:
        return np.empty((0, 3, 224, 224), dtype=np.float32)
    return np.stack(rows).astype(np.float32, copy=False)


class MobileNetFeatureExtractor:
    """Lazy ONNX feature extractor safe to call from the capture thread."""

    def __init__(self, model_path: Path = BACKBONE_PATH) -> None:
        self.model_path = Path(model_path)
        self._session: Any = None
        self._input_name = ""
        self._output_name = ""
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到画面模型骨干：{self.model_path}")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        return self._session

    def extract(self, images: Iterable[Image.Image], batch_size: int = 16) -> np.ndarray:
        array = preprocess_images(images)
        if not len(array):
            return np.empty((0, 1000), dtype=np.float32)
        outputs: list[np.ndarray] = []
        with self._lock:
            session = self._ensure_session()
            for start in range(0, len(array), batch_size):
                batch = array[start:start + batch_size]
                value = session.run(
                    [self._output_name], {self._input_name: batch}
                )[0]
                outputs.append(np.asarray(value, dtype=np.float32).reshape(len(batch), -1))
        return np.concatenate(outputs, axis=0)


@dataclass(frozen=True)
class StagePrediction:
    available: bool
    label: str = "unknown"
    confidence: float = 0.0
    margin: float = 0.0
    loading_probability: float = 0.0
    probabilities: dict[str, float] | None = None
    model_version: str = ""
    elapsed_ms: float = 0.0
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "loading_probability": round(self.loading_probability, 4),
            "probabilities": {
                key: round(value, 4)
                for key, value in (self.probabilities or {}).items()
            },
            "model_version": self.model_version,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "error": self.error,
        }


class LearnedStageClassifier:
    """Load a frozen backbone and the currently activated tiny classifier head."""

    def __init__(
        self,
        model_dir: Path = CURRENT_MODEL_DIR,
        extractor: MobileNetFeatureExtractor | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.extractor = extractor or MobileNetFeatureExtractor()
        self.classes: tuple[str, ...] = ()
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.temperature = 1.0
        self.meta: dict[str, Any] = {}
        self.error = ""
        self._load()

    def _load(self) -> None:
        head_path = self.model_dir / "stage_head.npz"
        meta_path = self.model_dir / "stage_meta.json"
        if not self.extractor.available or not head_path.is_file() or not meta_path.is_file():
            self.error = "学习型画面模型尚未训练或未激活"
            return
        try:
            payload = np.load(head_path, allow_pickle=False)
            self.feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32)
            self.feature_std = np.asarray(payload["feature_std"], dtype=np.float32)
            self.weights = np.asarray(payload["weights"], dtype=np.float32)
            self.bias = np.asarray(payload["bias"], dtype=np.float32)
            self.temperature = max(0.05, float(payload["temperature"]))
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.classes = tuple(str(value) for value in self.meta["classes"])
            if self.weights.shape != (self.feature_mean.size, len(self.classes)):
                raise ValueError("分类头维度与类别配置不一致")
        except Exception as exc:
            self.error = f"画面分类头加载失败：{type(exc).__name__}: {exc}"
            self.classes = ()

    @property
    def available(self) -> bool:
        return bool(
            self.classes and self.weights is not None and self.bias is not None
            and self.feature_mean is not None and self.feature_std is not None
        )

    def _prediction_from_feature(
        self,
        feature: np.ndarray,
        *,
        started: float,
    ) -> StagePrediction:
        if not self.available:
            return StagePrediction(False, error=self.error)
        try:
            feature = np.asarray(feature, dtype=np.float32).reshape(-1)
            if self.feature_mean is None or feature.size != self.feature_mean.size:
                raise ValueError(
                    f"特征维度不匹配：期望 {0 if self.feature_mean is None else self.feature_mean.size}，"
                    f"实际 {feature.size}"
                )
            normalized = (feature - self.feature_mean) / self.feature_std
            scores = normalized @ self.weights + self.bias
            probabilities_array = _softmax(scores / self.temperature)
            order = np.argsort(probabilities_array)[::-1]
            top = int(order[0])
            second = int(order[1]) if len(order) > 1 else top
            probabilities = {
                label: float(probabilities_array[index])
                for index, label in enumerate(self.classes)
            }
            return StagePrediction(
                True,
                label=self.classes[top],
                confidence=float(probabilities_array[top]),
                margin=float(probabilities_array[top] - probabilities_array[second]),
                loading_probability=float(probabilities.get("loading", 0.0)),
                probabilities=probabilities,
                model_version=str(self.meta.get("version") or ""),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:
            return StagePrediction(
                False,
                error=f"画面模型推理失败：{type(exc).__name__}: {exc}",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )

    def predict_feature(self, feature: np.ndarray) -> StagePrediction:
        """Classify a precomputed backbone feature without retaining its frame.

        This is useful for privacy-safe regression fixtures and for evaluating
        candidate heads: the 1000 floating-point logits produced by the frozen
        ImageNet backbone contain no original screenshot pixels or OCR text.
        Normal runtime capture continues to call :meth:`predict`.
        """

        return self._prediction_from_feature(
            feature,
            started=time.perf_counter(),
        )

    def predict(self, image: Image.Image) -> StagePrediction:
        started = time.perf_counter()
        if not self.available:
            return StagePrediction(False, error=self.error)
        try:
            feature = self.extractor.extract([image])[0]
        except Exception as exc:
            return StagePrediction(
                False,
                error=f"画面模型推理失败：{type(exc).__name__}: {exc}",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        return self._prediction_from_feature(feature, started=started)

    @property
    def loading_auto_threshold(self) -> float:
        return float(self.meta.get("loading_auto_threshold", 0.90))

    @property
    def loading_margin_threshold(self) -> float:
        return float(self.meta.get("loading_margin_threshold", 0.20))


def apply_learned_loading_gate(
    classification: dict[str, Any],
    prediction: StagePrediction,
    *,
    loading_threshold: float = 0.90,
    margin_threshold: float = 0.20,
) -> dict[str, Any]:
    """Let the learned model veto rule-based false loading decisions.

    The first binary model is intentionally a safety gate, not a replacement
    for queue/draft/game/scoreboard/result classification.  It never promotes
    an unknown frame into loading; it only decides whether an existing loading
    proposal is allowed to survive.  Missing/broken models preserve the old
    behavior exactly.
    """
    result = dict(classification)
    learned = prediction.as_dict()
    result["learned_stage"] = learned
    result["learned_loading_veto"] = False
    result["rule_screen_type"] = str(classification.get("screen_type") or "unknown")
    if not prediction.available:
        return result
    is_confident_loading = bool(
        prediction.label == "loading"
        and prediction.loading_probability >= loading_threshold
        and prediction.margin >= margin_threshold
    )
    if result["rule_screen_type"] != "loading" or is_confident_loading:
        return result

    scores = {
        str(key): float(value)
        for key, value in dict(result.get("scores") or {}).items()
    }
    result["rule_loading_score"] = round(scores.get("loading", 0.0), 4)
    scores["loading"] = min(scores.get("loading", 0.0), 0.38)
    thresholds = {
        "queue": 0.50,
        "draft": 0.62,
        "loading": 0.62,
        "scoreboard": 0.67,
        "game": 0.54,
        "result": 0.50,
    }
    alternatives = {
        key: value for key, value in scores.items() if key != "loading"
    }
    state, confidence = max(alternatives.items(), key=lambda item: item[1])
    if confidence < thresholds.get(state, 1.0):
        state, confidence = "unknown", max(0.20, confidence)
    result.update({
        "screen_type": state,
        "screen_label": {
            "unknown": "尚未检测", "queue": "排队界面", "draft": "选人准备界面",
            "loading": "加载界面", "game": "游戏中", "scoreboard": "游戏计分板",
            "result": "结算界面",
        }.get(state, "尚未检测"),
        "confidence": round(float(confidence), 3),
        "scores": {key: round(float(value), 3) for key, value in scores.items()},
        "loading_layout": "",
        "learned_loading_veto": True,
    })
    return result


def augmented_variants(image: Image.Image, seed: int, count: int = 5) -> list[Image.Image]:
    """Deterministic in-memory stream/compression augmentations for training."""
    source = image.convert("RGB")
    rng = np.random.default_rng(seed)
    variants = [source]
    for _ in range(max(0, count - 1)):
        candidate = source.copy()
        width, height = candidate.size
        crop_fraction = float(rng.uniform(0.0, 0.035))
        crop_x = int(width * crop_fraction)
        crop_y = int(height * crop_fraction * 0.6)
        if crop_x or crop_y:
            candidate = candidate.crop((
                crop_x, crop_y, max(crop_x + 1, width - crop_x),
                max(crop_y + 1, height - crop_y),
            ))
        candidate = ImageEnhance.Brightness(candidate).enhance(float(rng.uniform(0.78, 1.20)))
        candidate = ImageEnhance.Contrast(candidate).enhance(float(rng.uniform(0.82, 1.18)))
        if rng.random() < 0.55:
            candidate = candidate.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 1.2))))
        if rng.random() < 0.80:
            buffer = io.BytesIO()
            candidate.save(buffer, "JPEG", quality=int(rng.integers(36, 86)))
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                candidate = compressed.convert("RGB").copy()
        variants.append(candidate)
    return variants


def frame_dhash(image: Image.Image) -> int:
    sample = np.asarray(
        image.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
    )
    bits = (sample[:, 1:] > sample[:, :-1]).reshape(-1)
    return sum(int(value) << index for index, value in enumerate(bits))


class StageSampleCollector:
    """Save only sparse, materially different difficult frames for later review."""

    def __init__(self, inbox_dir: Path = INBOX_DIR) -> None:
        self.inbox_dir = Path(inbox_dir)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.last_saved_at = 0.0
        self.recent_hashes: list[int] = []

    def maybe_save(
        self,
        image: Image.Image,
        *,
        prediction: dict[str, Any],
        rule_result: dict[str, Any],
        min_interval: float = 8.0,
    ) -> Path | None:
        now = time.monotonic()
        if now - self.last_saved_at < min_interval:
            return None
        confidence = float(prediction.get("confidence") or 0.0)
        margin = float(prediction.get("margin") or 0.0)
        model_label = str(prediction.get("label") or "unknown")
        rule_loading = str(
            rule_result.get("rule_screen_type")
            or rule_result.get("screen_type")
            or ""
        ) == "loading"
        disagreement = (model_label == "loading") != rule_loading
        difficult = bool(
            not prediction.get("available")
            or confidence < 0.78
            or margin < 0.22
            or disagreement
        )
        if not difficult:
            return None
        value = frame_dhash(image)
        if any((value ^ prior).bit_count() <= 10 for prior in self.recent_hashes):
            return None
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.inbox_dir / f"{stamp}-{value & 0xFFFFFF:06x}.jpg"
        image.convert("RGB").save(path, "JPEG", quality=88, optimize=True)
        metadata = {
            "image": path.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": prediction,
            "rules": {
                key: value
                for key, value in rule_result.items()
                if key not in {"preview_jpeg", "frame_jpeg"}
            },
            "label": "",
            "label_source": "pending_review",
        }
        path.with_suffix(".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.last_saved_at = now
        self.recent_hashes.append(value)
        self.recent_hashes = self.recent_hashes[-40:]
        return path
