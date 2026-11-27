"""OpenCV 英雄头像与召唤师技能图标模板匹配。

本模块只在 PaddleOCR 后端进程中导入；主 GUI 不需要安装 OpenCV。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
HERO_TEMPLATE_DIR = ROOT / "assets" / "opencv_heroes"
SPELL_TEMPLATE_DIR = ROOT / "assets" / "summoner_spells"
TEMPLATE_SIZE = 64
HERO_MIN_SCORE = 0.55
HERO_MIN_MARGIN = 0.04
SPELL_MIN_SCORE = 0.64
# 下面两项是固定圆形内核的原始相关证据，不是向业务暴露的置信度。
# 它们由两张真实 Wild Rift 计分板校准：旧模板覆盖不到的升级惩戒、
# 新版虚弱/治疗/净化，以及容易混淆的屏障都应保守拒绝。
SPELL_MIN_RAW_SCORE = 0.38
SPELL_MIN_RAW_MARGIN = 0.12
LOADING_SPELL_MIN_SCORE = 0.64
LOADING_SPELL_MIN_MARGIN = 0.08

SPELL_FILES = {
    "SummonerFlash": "闪现",
    "SummonerDot": "点燃",
    "SummonerHeal": "治疗术",
    "SummonerBarrier": "屏障",
    "SummonerExhaust": "虚弱",
    "SummonerHaste": "幽灵疾步",
    "SummonerSmite": "惩戒",
}


def _read_image(path: Path) -> np.ndarray | None:
    try:
        payload = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(payload, cv2.IMREAD_COLOR) if payload.size else None


def _normalized_vector(image: np.ndarray) -> np.ndarray:
    vector = image.astype(np.float32).reshape(-1)
    vector -= float(vector.mean())
    norm = float(np.linalg.norm(vector))
    if norm > 1e-6:
        vector /= norm
    return vector


def _center_crop(image: np.ndarray, ratio: float) -> np.ndarray:
    height, width = image.shape[:2]
    pad = max(0, int(min(height, width) * ratio))
    if pad and height > pad * 2 and width > pad * 2:
        return image[pad:height - pad, pad:width - pad]
    return image


def _vectors(image: np.ndarray, crop_ratio: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    sample = _center_crop(image, crop_ratio)
    resized = cv2.resize(sample, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    return _normalized_vector(gray), _normalized_vector(hsv)


@dataclass
class _Template:
    name: str
    gray: np.ndarray
    hsv: np.ndarray
    gray_image: np.ndarray
    descriptors: np.ndarray | None = None
    inner_bgr: np.ndarray | None = None
    inner_gray: np.ndarray | None = None
    bgr_image: np.ndarray | None = None


def _circular_inner_vectors(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """去掉 Wild Rift 圆形技能槽外框，只比较同一固定几何的图标内核。"""
    resized = cv2.resize(image, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:TEMPLATE_SIZE, :TEMPLATE_SIZE]
    center = (TEMPLATE_SIZE - 1) / 2.0
    radius = TEMPLATE_SIZE * 0.30
    mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius ** 2
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return _normalized_vector(resized[mask]), _normalized_vector(gray[mask])


class TemplateMatcher:
    def __init__(self) -> None:
        self.sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.015)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.heroes = self._load_heroes()
        self.spells = self._load_spells()

    def _load_heroes(self) -> list[_Template]:
        loaded = []
        for path in sorted(HERO_TEMPLATE_DIR.glob("*.png")):
            image = _read_image(path)
            if image is None:
                continue
            gray, hsv = _vectors(image, 0.12)
            gray_image = cv2.cvtColor(
                cv2.resize(image, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            _keypoints, descriptors = self.sift.detectAndCompute(gray_image, None)
            loaded.append(_Template(path.stem, gray, hsv, gray_image, descriptors))
        return loaded

    def _load_spells(self) -> list[_Template]:
        loaded = []
        for path in sorted(SPELL_TEMPLATE_DIR.glob("*.png")):
            # A canonical spell may have several artwork/UI variants.  Keep the
            # original file name as the canonical prefix and append variants as
            # ``SummonerFlash__wild_rift.png``.  The matcher later collapses all
            # variants to one canonical score before calculating the margin.
            canonical_stem = path.stem.split("__", 1)[0]
            name = SPELL_FILES.get(canonical_stem)
            image = _read_image(path)
            if not name or image is None:
                continue
            gray, hsv = _vectors(image)
            gray_image = cv2.cvtColor(
                cv2.resize(image, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            inner_bgr, inner_gray = _circular_inner_vectors(image)
            loaded.append(_Template(
                name, gray, hsv, gray_image,
                inner_bgr=inner_bgr,
                inner_gray=inner_gray,
                bgr_image=image,
            ))
        return loaded

    @staticmethod
    def _clip_box(image: np.ndarray, box: list[int] | tuple[int, ...]) -> np.ndarray | None:
        if len(box) != 4:
            return None
        x1, y1, x2, y2 = (int(value) for value in box)
        height, width = image.shape[:2]
        x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
        y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        return image[y1:y2, x1:x2]

    def match_hero(self, patch: np.ndarray) -> dict[str, Any]:
        if not self.heroes:
            return self._empty("opencv_template")
        vector_pairs = [_vectors(patch, ratio) for ratio in (0.0, 0.08, 0.15, 0.22)]
        patch_gray = cv2.cvtColor(
            cv2.resize(patch, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        _keypoints, patch_descriptors = self.sift.detectAndCompute(patch_gray, None)
        scored = []
        for template in self.heroes:
            correlation = max(
                0.74 * float(template.gray @ gray) + 0.26 * float(template.hsv @ hsv)
                for gray, hsv in vector_pairs
            )
            sift_score = 0.0
            if template.descriptors is not None and patch_descriptors is not None:
                try:
                    pairs = self.bf.knnMatch(template.descriptors, patch_descriptors, k=2)
                    good = sum(1 for pair in pairs if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance)
                    sift_score = min(1.0, good / 10.0)
                except cv2.error:
                    sift_score = 0.0
            score = max(correlation, 0.72 * correlation + 0.28 * sift_score)
            scored.append((template.name, float(score)))
        return self._decision(scored, HERO_MIN_SCORE, HERO_MIN_MARGIN, "opencv_template")

    def _spell_scores(self, patch: np.ndarray) -> list[tuple[str, float]]:
        if not self.spells:
            return []
        patch_bgr, patch_gray = _circular_inner_vectors(patch)
        scored: list[tuple[str, float]] = []
        for template in self.spells:
            if template.inner_bgr is None or template.inner_gray is None:
                continue
            score = (
                0.70 * float(template.inner_bgr @ patch_bgr)
                + 0.30 * float(template.inner_gray @ patch_gray)
            )
            scored.append((template.name, score))
        return self._best_score_per_name(scored)

    def match_spell(self, patch: np.ndarray) -> dict[str, Any]:
        return self._spell_decision(self._spell_scores(patch))

    def match_spell_box(
        self,
        image: np.ndarray,
        box: list[int] | tuple[int, ...],
    ) -> dict[str, Any]:
        if len(box) != 4:
            return self._empty("opencv_icon_template")
        patch = self._clip_box(image, box)
        return self.match_spell(patch) if patch is not None else self._empty("opencv_icon_template")

    def match_loading_spell_slots(
        self,
        image: np.ndarray,
        boxes: list[list[int]],
    ) -> list[dict[str, Any]]:
        """在同一卡片的双技能区域内做固定尺度局部匹配。

        Loading 图标是很小的方形原画，预估框常有十余像素偏移；允许模板平移，
        但每个候选尺度必须让全部模板使用同一几何，避免每个模板自由裁剪造成假高分。
        """
        valid_boxes = [box for box in boxes if len(box) == 4]
        if not valid_boxes or not self.spells:
            return [self._empty("opencv_icon_template") for _ in boxes]
        edges = [max(int(box[2]) - int(box[0]), int(box[3]) - int(box[1])) for box in valid_boxes]
        base_edge = max(14, int(round(sum(edges) / len(edges))))
        pad = int(round(base_edge * 0.25))
        union = (
            min(int(box[0]) for box in valid_boxes) - pad,
            min(int(box[1]) for box in valid_boxes) - pad,
            max(int(box[2]) for box in valid_boxes) + pad,
            max(int(box[3]) for box in valid_boxes) + pad,
        )
        region = self._clip_box(image, union)
        if region is None:
            return [self._empty("opencv_icon_template") for _ in boxes]
        origin_x = max(0, union[0])
        centers = [((int(box[0]) + int(box[2])) / 2.0) - origin_x for box in valid_boxes]
        boundaries = [0.0]
        boundaries.extend((first + second) / 2.0 for first, second in zip(centers, centers[1:]))
        boundaries.append(float(region.shape[1]))
        region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        results = []
        for slot_index in range(len(valid_boxes)):
            best_by_name: dict[str, float] = {}
            # Loading icons can be only 12–18 px after a livestream resize.
            # The 0.74 step is needed for the smallest real 16:9 Flash icon;
            # it increases the Flash-vs-Ignite separation instead of weakening
            # the global score or margin thresholds.
            for scale in (0.74, 0.78, 0.84, 0.90, 0.96):
                edge = max(12, int(round(base_edge * scale)))
                if region.shape[0] < edge or region.shape[1] < edge:
                    continue
                scored = []
                for template in self.spells:
                    if template.bgr_image is None:
                        continue
                    resized = cv2.resize(template.bgr_image, (edge, edge), interpolation=cv2.INTER_AREA)
                    color_map = cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED)
                    gray_template = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    gray_map = cv2.matchTemplate(region_gray, gray_template, cv2.TM_CCOEFF_NORMED)
                    combined = 0.72 * color_map + 0.28 * gray_map
                    yy, xx = np.indices(combined.shape)
                    candidate_centers = xx + edge / 2.0
                    allowed = (
                        (candidate_centers >= boundaries[slot_index])
                        & (candidate_centers < boundaries[slot_index + 1])
                    )
                    score = float(combined[allowed].max()) if np.any(allowed) else -1.0
                    scored.append((template.name, score))
                # Do not let two artwork variants of the same spell become the
                # first and second candidates.  Keep each spell's best score
                # across every variant and scale, then calculate the real
                # inter-spell margin.
                for name, score in self._best_score_per_name(scored):
                    best_by_name[name] = max(best_by_name.get(name, -1.0), score)
            results.append(self._decision(
                list(best_by_name.items()),
                LOADING_SPELL_MIN_SCORE,
                LOADING_SPELL_MIN_MARGIN,
                "opencv_icon_template",
            ))
        return results

    @classmethod
    def _spell_decision(cls, scored: list[tuple[str, float]]) -> dict[str, Any]:
        ranked = sorted(cls._best_score_per_name(scored), key=lambda item: item[1], reverse=True)
        if not ranked:
            return cls._empty("opencv_icon_template")
        best_name, raw_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        raw_margin = raw_score - second_score
        # 原始相关系数不是概率；结合真实图上可分离间隔校准成业务置信度。
        confidence = max(0.0, min(0.99, 0.50 + 0.42 * raw_score + 0.32 * raw_margin))
        minimum_raw_score = 0.68 if best_name == "惩戒" else SPELL_MIN_RAW_SCORE
        accepted = (
            raw_score >= minimum_raw_score
            and raw_margin >= SPELL_MIN_RAW_MARGIN
            and confidence >= SPELL_MIN_SCORE
        )
        return {
            "name": best_name if accepted else None,
            "confidence": confidence,
            "source": "opencv_icon_template",
            "margin": raw_margin,
            "raw_score": raw_score,
            "candidates": [
                {
                    "name": name,
                    "confidence": max(0.0, min(0.99, 0.50 + 0.42 * score)),
                    "raw_score": score,
                }
                for name, score in ranked[:3]
            ],
        }

    @staticmethod
    def _empty(source: str) -> dict[str, Any]:
        return {
            "name": None,
            "confidence": 0.0,
            "source": source,
            "margin": 0.0,
            "candidates": [],
        }

    @classmethod
    def _decision(
        cls,
        scored: list[tuple[str, float]],
        minimum: float,
        margin_minimum: float,
        source: str,
    ) -> dict[str, Any]:
        ranked = sorted(cls._best_score_per_name(scored), key=lambda item: item[1], reverse=True)
        if not ranked:
            return cls._empty(source)
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = best_score - second_score
        accepted = best_score >= minimum and margin >= margin_minimum
        return {
            "name": best_name if accepted else None,
            "confidence": max(0.0, min(1.0, best_score)),
            "source": source,
            "margin": margin,
            "candidates": [
                {"name": name, "confidence": max(0.0, min(1.0, score))}
                for name, score in ranked[:3]
            ],
        }

    @staticmethod
    def _best_score_per_name(scored: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Collapse artwork variants before ranking canonical spell names."""
        best: dict[str, float] = {}
        for name, score in scored:
            if name not in best or score > best[name]:
                best[name] = score
        return list(best.items())

    def match_batch(
        self,
        image: np.ndarray,
        hero_boxes: dict[str, list[int]],
        spell_boxes: dict[str, list[list[int]]],
        screen_type: str = "unknown",
    ) -> dict[str, Any]:
        heroes = {}
        spells = {}
        for key, box in hero_boxes.items():
            patch = self._clip_box(image, box)
            heroes[str(key)] = self.match_hero(patch) if patch is not None else self._empty("opencv_template")
        for key, boxes in spell_boxes.items():
            if screen_type == "loading_screen":
                results = self.match_loading_spell_slots(image, boxes)
            else:
                results = [self.match_spell_box(image, box) for box in boxes]
            spells[str(key)] = results
        return {"heroes": heroes, "spells": spells}


_MATCHER: TemplateMatcher | None = None


def match_templates(
    image_path: str,
    hero_boxes: dict[str, list[int]],
    spell_boxes: dict[str, list[list[int]]],
    screen_type: str = "unknown",
) -> dict[str, Any]:
    global _MATCHER
    if _MATCHER is None:
        _MATCHER = TemplateMatcher()
    image = _read_image(Path(image_path))
    if image is None:
        raise RuntimeError(f"无法打开模板识别图片：{image_path}")
    return _MATCHER.match_batch(image, hero_boxes, spell_boxes, screen_type)
