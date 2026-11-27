"""Train and optionally activate the portable loading-vs-not-loading head."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage_classifier import (  # noqa: E402
    BACKBONE_PATH,
    CURRENT_MODEL_DIR,
    DEFAULT_CLASSES,
    LABELS_PATH,
    MODEL_ROOT,
    MobileNetFeatureExtractor,
    augmented_variants,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--augment", type=int, default=6)
    parser.add_argument("--ridge", type=float, nargs="*", default=[0.1, 1.0, 10.0, 40.0])
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--allow-small", action="store_true")
    return parser.parse_args()


def resolve_image(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_labels(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("标签文件必须包含 samples 数组")
    result: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label") or "")
        if label not in DEFAULT_CLASSES:
            continue
        image = resolve_image(str(row.get("path") or ""))
        if not image.is_file():
            print(f"跳过不存在的图片: {image}")
            continue
        split = str(row.get("split") or "train")
        if split not in {"train", "validation", "test"}:
            split = "train"
        result.append({**row, "label": label, "split": split, "image": image})
    return result


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    shifted = scores / max(0.05, temperature)
    shifted -= shifted.max(axis=1, keepdims=True)
    values = np.exp(np.clip(shifted, -60.0, 60.0))
    return values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)


def fit_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    ones = np.ones((len(x), 1), dtype=np.float32)
    design = np.concatenate((x, ones), axis=1)
    targets = np.eye(len(DEFAULT_CLASSES), dtype=np.float32)[y]
    gram = design @ design.T
    gram.flat[:: len(gram) + 1] += float(ridge)
    coefficients = design.T @ np.linalg.solve(gram, targets)
    return coefficients[:-1].astype(np.float32), coefficients[-1].astype(np.float32)


def metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    predicted = probabilities.argmax(axis=1)
    loading_index = DEFAULT_CLASSES.index("loading")
    negative_index = DEFAULT_CLASSES.index("not_loading")
    true_loading = labels == loading_index
    true_negative = labels == negative_index
    false_loading = int(np.sum((predicted == loading_index) & true_negative))
    missed_loading = int(np.sum((predicted != loading_index) & true_loading))
    return {
        "count": int(len(labels)),
        "accuracy": float(np.mean(predicted == labels)) if len(labels) else 0.0,
        "loading_recall": (
            float(np.mean(predicted[true_loading] == loading_index))
            if np.any(true_loading) else 0.0
        ),
        "not_loading_recall": (
            float(np.mean(predicted[true_negative] == negative_index))
            if np.any(true_negative) else 0.0
        ),
        "false_loading": false_loading,
        "missed_loading": missed_loading,
        "confusion": [
            [int(np.sum((labels == actual) & (predicted == guess))) for guess in range(2)]
            for actual in range(2)
        ],
    }


def nll(probabilities: np.ndarray, labels: np.ndarray) -> float:
    if not len(labels):
        return 999.0
    selected = probabilities[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.maximum(selected, 1e-8))))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_activate(candidate: Path) -> None:
    previous = MODEL_ROOT / "previous"
    if previous.exists():
        shutil.rmtree(previous)
    if CURRENT_MODEL_DIR.exists():
        shutil.copytree(CURRENT_MODEL_DIR, previous)
    CURRENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("stage_head.npz", "stage_meta.json", "evaluation.json"):
        shutil.copy2(candidate / name, CURRENT_MODEL_DIR / name)


def main() -> int:
    args = parse_args()
    labels_path = args.labels if args.labels.is_absolute() else ROOT / args.labels
    if not BACKBONE_PATH.is_file():
        raise FileNotFoundError(f"缺少 ONNX 骨干模型: {BACKBONE_PATH}")
    rows = load_labels(labels_path)
    counts = Counter((row["split"], row["label"]) for row in rows)
    print("标签统计:", dict(sorted(counts.items())))
    if not args.allow_small:
        for split in ("train", "validation", "test"):
            for label in DEFAULT_CLASSES:
                minimum = 4 if split == "train" else 1
                if counts[(split, label)] < minimum:
                    raise ValueError(f"{split}/{label} 至少需要 {minimum} 张独立画面")

    extractor = MobileNetFeatureExtractor()
    split_features: dict[str, np.ndarray] = {}
    split_labels: dict[str, np.ndarray] = {}
    split_paths: dict[str, list[str]] = {}
    for split in ("train", "validation", "test"):
        images: list[Image.Image] = []
        targets: list[int] = []
        paths: list[str] = []
        for index, row in enumerate(item for item in rows if item["split"] == split):
            image = open_image(row["image"])
            variants = (
                augmented_variants(image, seed=20260824 + index, count=max(1, args.augment))
                if split == "train" else [image]
            )
            images.extend(variants)
            targets.extend([DEFAULT_CLASSES.index(row["label"])] * len(variants))
            paths.extend([str(row["image"].relative_to(ROOT))] * len(variants))
        print(f"提取 {split} 特征: {len(images)} 张")
        split_features[split] = extractor.extract(images)
        split_labels[split] = np.asarray(targets, dtype=np.int64)
        split_paths[split] = paths

    feature_mean = split_features["train"].mean(axis=0).astype(np.float32)
    feature_std = split_features["train"].std(axis=0).astype(np.float32)
    feature_std[feature_std < 1e-4] = 1.0
    normalized = {
        split: ((values - feature_mean) / feature_std).astype(np.float32)
        for split, values in split_features.items()
    }

    best: dict[str, Any] | None = None
    for ridge in args.ridge:
        weights, bias = fit_ridge(normalized["train"], split_labels["train"], ridge)
        validation_scores = normalized["validation"] @ weights + bias
        for temperature in (0.15, 0.25, 0.40, 0.65, 1.0, 1.5, 2.5):
            probabilities = softmax(validation_scores, temperature)
            current_metrics = metrics(probabilities, split_labels["validation"])
            objective = (
                current_metrics["false_loading"] * 100.0
                + (1.0 - current_metrics["loading_recall"]) * 12.0
                + nll(probabilities, split_labels["validation"])
            )
            candidate = {
                "objective": objective,
                "ridge": float(ridge),
                "temperature": float(temperature),
                "weights": weights,
                "bias": bias,
                "validation": current_metrics,
            }
            if best is None or objective < best["objective"]:
                best = candidate
    assert best is not None

    validation_probabilities = softmax(
        normalized["validation"] @ best["weights"] + best["bias"], best["temperature"]
    )
    test_probabilities = softmax(
        normalized["test"] @ best["weights"] + best["bias"], best["temperature"]
    )
    test_metrics = metrics(test_probabilities, split_labels["test"])
    loading_index = DEFAULT_CLASSES.index("loading")
    negative_probabilities = np.concatenate([
        validation_probabilities[split_labels["validation"] != loading_index, loading_index],
        test_probabilities[split_labels["test"] != loading_index, loading_index],
    ])
    loading_threshold = min(
        0.995,
        max(0.82, float(negative_probabilities.max(initial=0.0)) + 0.04),
    )
    margin_threshold = 0.18

    passed = bool(
        best["validation"]["false_loading"] == 0
        and test_metrics["false_loading"] == 0
        and best["validation"]["loading_recall"] >= 0.80
        and test_metrics["loading_recall"] >= 0.80
    )
    stamp = time.strftime("%Y%m%d-%H%M%S")
    candidate_dir = MODEL_ROOT / "candidates" / stamp
    candidate_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        candidate_dir / "stage_head.npz",
        feature_mean=feature_mean,
        feature_std=feature_std,
        weights=best["weights"],
        bias=best["bias"],
        temperature=np.asarray(best["temperature"], dtype=np.float32),
    )
    meta = {
        "version": stamp,
        "classes": list(DEFAULT_CLASSES),
        "backbone": BACKBONE_PATH.name,
        "backbone_sha256": file_sha256(BACKBONE_PATH),
        "feature_size": int(feature_mean.size),
        "ridge": best["ridge"],
        "temperature": best["temperature"],
        "loading_auto_threshold": loading_threshold,
        "loading_margin_threshold": margin_threshold,
        "labels_file": str(labels_path.relative_to(ROOT)),
        "source_sample_count": len(rows),
        "augmented_train_count": int(len(split_labels["train"])),
        "passed_safety_gate": passed,
    }
    (candidate_dir / "stage_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    evaluation = {
        "passed": passed,
        "classes": list(DEFAULT_CLASSES),
        "validation": best["validation"],
        "test": test_metrics,
        "loading_auto_threshold": loading_threshold,
        "loading_margin_threshold": margin_threshold,
        "test_predictions": [
            {
                "path": path,
                "expected": DEFAULT_CLASSES[int(expected)],
                "predicted": DEFAULT_CLASSES[int(np.argmax(probability))],
                "loading_probability": float(probability[loading_index]),
                "probabilities": {
                    label: float(probability[index])
                    for index, label in enumerate(DEFAULT_CLASSES)
                },
            }
            for path, expected, probability in zip(
                split_paths["test"], split_labels["test"], test_probabilities
            )
        ],
    }
    (candidate_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"candidate": str(candidate_dir), **evaluation}, ensure_ascii=False, indent=2))
    if args.activate:
        if not passed:
            print("候选模型未通过安全门，拒绝激活。")
            return 2
        copy_activate(candidate_dir)
        print(f"已激活模型: {CURRENT_MODEL_DIR}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

