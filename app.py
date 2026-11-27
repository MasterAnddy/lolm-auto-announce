from __future__ import annotations

# ``app.py`` is the long-standing local entry point.  Keep imports side-effect
# free, but when it is run directly hand control to the restored August UI.
if __name__ == "__main__":
    from 启动新版闪现计时器 import main as _run_restored_local_ui

    raise SystemExit(_run_restored_local_ui())

import atexit
import csv
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageGrab, ImageOps
from PySide6.QtCore import QObject, QRect, QSize, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hero_data import (
    champions,
    hero_by_id,
    hero_display_name,
    hero_recognition_aliases,
)
from cooldown_panel import CooldownPanel
from spell_parser import parse_spell_text
from summoner_data import SPELL_DATA
from hybrid_recognition import (
    build_result,
    fuse_hero,
    merge_local_ai_result,
    prepare_local_ai_image,
    save_debug_bundle,
    screenshot_needs_local_ai,
    merge_chat_ai_candidate,
)
from local_vision_ai import LocalAIError, LocalVisionAIClient
from discord_stream import (
    classify_stream_device_size,
    classify_stream_frame,
    normalize_stream_screenshot,
)


ROOT = Path(__file__).resolve().parent
OCR_SCRIPT = ROOT / "windows_ocr.ps1"
LEARNING_FILE = ROOT / "learned_data.json"
ROSTER_FILE = ROOT / "last_roster.json"
ICON_DIR = ROOT / "assets" / "champions"
EVENT_LOG_FILE = ROOT / "召唤师技能记录.csv"
OCR_LOG_FILE = ROOT / "实时OCR记录.txt"
APP_CONFIG_FILE = ROOT / "app_config.json"

OCR_LANGUAGES = {
    "zh-Hans": {"label": "国际服简体中文", "windows": "zh-Hans", "paddle": "ch"},
    "zh-CN": {"label": "腾讯国服简体中文", "windows": "zh-Hans", "paddle": "ch"},
    "zh-Hant": {"label": "繁體中文", "windows": "zh-Hant", "paddle": "chinese_cht"},
    "en": {"label": "English", "windows": "en", "paddle": "en"},
    "ja": {"label": "日本語", "windows": "ja", "paddle": "japan"},
}

LIVE_EVENT_SINGLE_FRAME_MIN_CONFIDENCE = 0.86
DYNAMIC_ENGLISH_AUTO_MIN_CONFIDENCE = 0.86


def live_event_required_observations(
    event: dict,
    known_enemy_hero_ids: tuple[str, ...] = (),
) -> int:
    """Return how many OCR passes are needed before emitting a live event.

    A confirmed enemy roster is strong independent evidence.  The real English
    notification ``Rtven-Flash`` scored 0.80 for Riven, but requiring a second
    identical OCR result lost it when the next frame wobbled to ``Rten``.  A
    red line that resolves to an existing enemy and contains a clear spell may
    safely emit once; unknown/dynamic heroes retain multi-frame stabilization.
    """
    confidence = float(event.get("confidence", event.get("score", 0.0)) or 0.0)
    known_enemy_ids = {str(value) for value in known_enemy_hero_ids if str(value)}
    if (
        str(event.get("english") or "") in known_enemy_ids
        and event.get("enemy_red") is True
        and float(event.get("hero_score", confidence) or 0.0) >= 0.76
        and float(event.get("spell_score", confidence) or 0.0) >= 0.90
    ):
        return 1
    return 2 if confidence < LIVE_EVENT_SINGLE_FRAME_MIN_CONFIDENCE else 1


def dynamic_english_event_needs_review(
    event: dict,
    *,
    language: str,
    dynamic_mode: bool,
    hero_already_known: bool,
) -> bool:
    """Keep a fuzzy English target from silently becoming a new enemy row."""
    if language != "en" or not dynamic_mode or hero_already_known:
        return False
    if not str(event.get("english") or "") or event.get("enemy_red") is not True:
        return False
    if event.get("requires_manual_review"):
        return True
    confidence = float(event.get("confidence", event.get("score", 0.0)) or 0.0)
    return confidence < DYNAMIC_ENGLISH_AUTO_MIN_CONFIDENCE


def encode_monitor_image(image: Image.Image, *, review_evidence: bool = False) -> bytes:
    """Encode monitor imagery without throwing away small-text legibility."""

    display = image.convert("RGB")
    if review_evidence and display.width < 960:
        scale = min(3.0, 960.0 / max(1, display.width))
        display = display.resize(
            (max(1, round(display.width * scale)), max(1, round(display.height * scale))),
            Image.Resampling.LANCZOS,
        )
        display = ImageEnhance.Sharpness(display).enhance(1.35)
    elif display.width > 1280 or display.height > 800:
        display.thumbnail((1280, 800), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    display.save(
        buffer,
        format="JPEG",
        quality=95 if review_evidence else 91,
        subsampling=0,
    )
    return buffer.getvalue()


def load_app_config() -> dict:
    try:
        payload = json.loads(APP_CONFIG_FILE.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_app_config(**updates) -> None:
    payload = load_app_config()
    payload.update(updates)
    temp = APP_CONFIG_FILE.with_suffix(".tmp")
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(APP_CONFIG_FILE)
    except OSError:
        pass


def windows_ocr_language(language: str) -> str:
    return OCR_LANGUAGES.get(language, OCR_LANGUAGES["zh-Hans"])["windows"]


def paddle_ocr_language(language: str) -> str:
    return OCR_LANGUAGES.get(language, OCR_LANGUAGES["zh-Hans"])["paddle"]


class PaddleBackendClient:
    """让 Paddle 模型在程序运行期间常驻，避免每次点击都重新加载。"""

    def __init__(self):
        self.process = None
        self.lock = threading.RLock()
        self.request_id = 0

    def _start_unlocked(self) -> bool:
        backend_python = ROOT / ".ocr_env" / "Scripts" / "python.exe"
        backend_script = ROOT / "paddle_video_backend.py"
        if not backend_python.exists():
            return False
        if self.process is not None and self.process.poll() is None:
            return True
        self.close()
        self.process = subprocess.Popen(
            [str(backend_python), "-u", str(backend_script), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return True

    def start(self) -> bool:
        with self.lock:
            return self._start_unlocked()

    def request(
        self,
        path: str,
        mode: str,
        language: str = "zh-Hans",
        extra: dict | None = None,
    ) -> dict:
        with self.lock:
            if not self._start_unlocked() or self.process is None:
                raise FileNotFoundError("尚未安装 PaddleOCR 环境")
            self.request_id += 1
            request_id = self.request_id
            request = {
                "request_id": request_id,
                "mode": mode,
                "path": path,
                "language": paddle_ocr_language(language),
                # 两套简中共用 Paddle 的 ch 模型，但英雄词库和显示名不能折叠。
                "hero_language": language,
            }
            if extra:
                request.update(extra)
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
                self.process.stdin.flush()
                while True:
                    line = self.process.stdout.readline()
                    if not line:
                        raise RuntimeError("PaddleOCR 常驻后端意外退出")
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if payload.get("request_id") != request_id:
                        continue
                    if payload.get("error"):
                        raise RuntimeError(payload["error"])
                    return payload
            except Exception:
                self.close()
                raise

    def request_image(self, path: str, language: str = "zh-Hans") -> dict:
        return self.request(path, "image", language)

    def request_region(self, path: str, language: str = "zh-Hans") -> dict:
        return self.request(path, "region", language)

    def request_region_fast(self, path: str, language: str = "zh-Hans") -> dict:
        return self.request(path, "region_fast", language)

    def request_directory(self, path: str, language: str = "zh-Hans") -> dict:
        return self.request(path, "directory", language)

    def request_templates(
        self,
        path: str,
        hero_boxes: dict,
        spell_boxes: dict,
        screen_type: str = "unknown",
    ) -> dict:
        return self.request(
            path,
            "template",
            extra={
                "hero_boxes": hero_boxes,
                "spell_boxes": spell_boxes,
                "screen_type": screen_type,
            },
        )

    def close(self):
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            process.terminate()


PADDLE_CLIENT = PaddleBackendClient()
atexit.register(PADDLE_CLIENT.close)
LOCAL_AI_CLIENT = LocalVisionAIClient()

# 两种载入界面会随画面宽高比改变卡片位置，全部使用相对坐标。
WIDE_LAYOUT = {
    "name": "宽屏",
    "x_ranges": [(0.178, 0.298), (0.309, 0.429), (0.441, 0.560), (0.572, 0.693), (0.702, 0.823)],
    # 底排的神话炫彩副标题会使名称上移，因此分两条窄带识别。
    "ocr_bands": [[(0.290, 0.345)], [(0.775, 0.830), (0.795, 0.845)]],
    "portrait_y": [(0.020, 0.275), (0.500, 0.755)],
    "frame_y": [(0.020, 0.470), (0.500, 0.975)],
    # 卡片左下角的两枚召唤师技能图标，用于实时面板的原图预览。
    "spell_icon_x": [(0.035, 0.145), (0.155, 0.265)],
    "spell_icon_y": [(0.395, 0.450), (0.910, 0.970)],
}

# 16:9 游戏/直播裁片中，十张卡片会比超宽屏布局更靠近画面两侧。
# 这套坐标来自真实 1332×735、1920×1080 类加载界面；不能与 21:9
# 的 WIDE_LAYOUT 共用，否则英雄长文字可能侥幸读到，但十枚小技能图标会全部错位。
SIXTEEN_NINE_LAYOUT = {
    "name": "16:9",
    "x_ranges": [
        (0.086, 0.232), (0.244, 0.389), (0.399, 0.546),
        (0.558, 0.704), (0.718, 0.855),
    ],
    "ocr_bands": [[(0.320, 0.410)], [(0.770, 0.855)]],
    "portrait_y": [(0.005, 0.320), (0.515, 0.835)],
    "frame_y": [(0.005, 0.455), (0.515, 0.970)],
    "spell_icon_x": [(0.060, 0.180), (0.180, 0.300)],
    # 1332×735 直播截图底部还含进度条/黑边；技能行中心约在 y=680，
    # 不能按卡片最底部估算，否则两个小图标会整体向下偏约 9 px。
    "spell_icon_y": [(0.405, 0.450), (0.903, 0.948)],
}

FOUR_THREE_LAYOUT = {
    "name": "4:3",
    "x_ranges": [(0.105, 0.249), (0.258, 0.408), (0.420, 0.568), (0.579, 0.728), (0.739, 0.887)],
    # 实际截图中部分皮肤名称会换行，保留稍高的文字区，但不跨越卡片边界。
    "ocr_bands": [[(0.290, 0.390)], [(0.690, 0.790)]],
    "portrait_y": [(0.135, 0.325), (0.515, 0.705)],
    "frame_y": [(0.135, 0.465), (0.515, 0.900)],
    "spell_icon_x": [(0.065, 0.185), (0.185, 0.305)],
    "spell_icon_y": [(0.420, 0.465), (0.790, 0.850)],
}
X_INSET = 0.004


def select_layout(
    width: int,
    height: int,
    coordinate_profile: str | None = None,
):
    if coordinate_profile not in {"ipad_4_3", "phone_16_9", "phone_ultrawide"}:
        stream_geometry = classify_stream_device_size(width, height)
        coordinate_profile = str(stream_geometry["coordinate_profile"])
    if coordinate_profile == "ipad_4_3":
        return FOUR_THREE_LAYOUT
    if coordinate_profile == "phone_16_9":
        return SIXTEEN_NINE_LAYOUT
    return WIDE_LAYOUT


def normalize(text: str) -> str:
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff]", "", text.lower())


def fuzzy_score(text: str, alias: str) -> float:
    """把短别名与 OCR 长文本的每个窗口比较，允许 1 个错字。"""
    text, alias = normalize(text), normalize(alias)
    if not text or not alias:
        return 0.0
    if alias in text:
        return 1.0
    best = 0.0
    for size in range(max(1, len(alias) - 1), min(len(text), len(alias) + 1) + 1):
        for start in range(0, len(text) - size + 1):
            best = max(best, SequenceMatcher(None, alias, text[start:start + size]).ratio())
    return best


def hero_alias_score(text: str, alias: str) -> float:
    """Score one hero alias while keeping English skin titles out.

    Generic substring matching is useful for CJK OCR, where punctuation and
    player text are often joined.  It is unsafe for English: ``Sion`` is an
    exact suffix of the skin title ``CONFESSION``.  Compare English aliases to
    complete OCR word chunks (and adjacent chunks for names such as Jarvan IV)
    instead.  Wild Rift can visually join a skin title and hero name into
    ``MELODYMEL``; the repeated terminal ``MEL`` is retained as a narrowly
    scoped recovery case.
    """

    if not re.fullmatch(r"[A-Za-z0-9\s'’._&-]+", str(alias or "")):
        return fuzzy_score(text, alias)
    alias_chunks = re.findall(r"[A-Za-z0-9]+", str(alias).lower())
    text_chunks = re.findall(r"[A-Za-z0-9]+", str(text).lower())
    alias_compact = "".join(alias_chunks)
    if not alias_compact or not text_chunks:
        return 0.0
    span_sizes = {max(1, len(alias_chunks) - 1), len(alias_chunks), len(alias_chunks) + 1}
    candidates: list[str] = []
    for size in sorted(span_sizes):
        if size > len(text_chunks):
            continue
        candidates.extend(
            "".join(text_chunks[start:start + size])
            for start in range(len(text_chunks) - size + 1)
        )
    best = 0.0
    for candidate in candidates:
        if candidate == alias_compact:
            best = max(best, 1.0)
            continue
        if candidate.endswith(alias_compact) and candidate.count(alias_compact) >= 2:
            best = max(best, 0.97)
            continue
        if abs(len(candidate) - len(alias_compact)) <= 1:
            best = max(best, SequenceMatcher(None, alias_compact, candidate).ratio())
    return best


def capture_looks_blank(image: Image.Image) -> bool:
    """检测独占全屏/硬件叠加导致的黑屏或纯色抓取。"""
    sample = ImageOps.grayscale(image).resize((64, 64))
    low, high = sample.getextrema()
    return high < 12 or high - low < 4


def frame_difference_score(first: Image.Image, second: Image.Image) -> float:
    """快速比较两个监控帧；提示文字出现时通常会产生明显差异。"""
    left = ImageOps.grayscale(first).resize((128, 64), Image.Resampling.BILINEAR)
    right = ImageOps.grayscale(second).resize((128, 64), Image.Resampling.BILINEAR)
    histogram = ImageChops.difference(left, right).histogram()
    pixels = 128 * 64
    return sum(value * count for value, count in enumerate(histogram)) / pixels


def enemy_notification_visual_score(image: Image.Image) -> float:
    """Estimate whether the small ROI contains enemy-red notification text.

    Summoner-spell pings often remain visible for less time than one PaddleOCR
    pass. The capture thread therefore needs a cheap pixel-only priority score
    before OCR starts. Isolated red particles/portrait borders are rejected by
    requiring several small, text-like components on a common baseline; a
    large solid red block is not considered text evidence.
    """

    array = np.asarray(image.convert("RGB"))
    if array.ndim != 3 or array.shape[0] < 24 or array.shape[1] < 80:
        return 0.0
    red = array[:, :, 0].astype(np.int16)
    green = array[:, :, 1].astype(np.int16)
    blue = array[:, :, 2].astype(np.int16)
    mask = (
        (red > 82) &
        (red - green > 18) &
        (red - blue > 14)
    ).astype(np.uint8)
    height, width = mask.shape
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    components: list[tuple[float, int, int]] = []
    for index in range(1, count):
        x, y, component_width, component_height, area = map(int, stats[index])
        if not (
            2 <= component_width <= max(12, int(width * 0.10)) and
            3 <= component_height <= max(8, int(height * 0.24)) and
            4 <= area <= component_width * component_height
        ):
            continue
        components.append((float(centroids[index][1]), x, component_height))
    if len(components) < 3:
        return 0.0
    tolerance = max(5.0, height * 0.075)
    best_line = 0
    best_span = 0
    best_heights: list[int] = []
    for center_y, _x, _component_height in components:
        line = [component for component in components if abs(component[0] - center_y) <= tolerance]
        if len(line) > best_line:
            best_line = len(line)
            best_span = max(component[1] for component in line) - min(component[1] for component in line)
            best_heights = [component[2] for component in line]
    typical_height = median(best_heights) if best_heights else 0.0
    if (
        best_line < 3
        or best_span < width * 0.035
        or typical_height < max(6.0, height * 0.055)
    ):
        return 0.0
    return min(1.0, 0.18 * best_line + min(0.35, best_span / max(1, width)))


def logical_rect_to_capture_box(screen, rectangle: QRect) -> tuple[int, int, int, int]:
    """把某块屏幕内的 Qt 逻辑像素选区转换成 ImageGrab 物理像素。"""
    geometry = screen.geometry()
    dpr = screen.devicePixelRatio()
    return (
        geometry.x() + round(rectangle.x() * dpr),
        geometry.y() + round(rectangle.y() * dpr),
        round(rectangle.width() * dpr),
        round(rectangle.height() * dpr),
    )


@dataclass
class Recognition:
    slot: int
    chinese: str
    english: str
    raw: str
    confidence: float
    box: tuple[int, int, int, int]
    portrait_box: tuple[int, int, int, int]
    source: str = "paddleocr"
    lane: str = ""
    summoner_spells: list[dict] = field(default_factory=list)


def _pixel_list(image: Image.Image) -> list:
    """Return pixels in row order; ``getdata`` is removed in Pillow 14."""
    flattened = getattr(image, "get_flattened_data", None)
    return list(flattened() if flattened is not None else image.getdata())


def difference_hash(image: Image.Image, size: int = 16) -> str:
    """生成对尺寸和亮度变化不敏感的英雄画面指纹。"""
    gray = ImageOps.grayscale(image).resize((size + 1, size))
    pixels = _pixel_list(gray)
    value = 0
    for y in range(size):
        offset = y * (size + 1)
        for x in range(size):
            value = (value << 1) | int(pixels[offset + x] > pixels[offset + x + 1])
    return f"{value:0{size * size // 4}x}"


def hash_similarity(first: str, second: str) -> float:
    if not first or not second or len(first) != len(second):
        return 0.0
    different = (int(first, 16) ^ int(second, 16)).bit_count()
    return 1.0 - different / (len(first) * 4)


def load_learning_data() -> dict:
    if not LEARNING_FILE.exists():
        return {"version": 1, "examples": []}
    try:
        payload = json.loads(LEARNING_FILE.read_text(encoding="utf-8"))
        if not isinstance(payload.get("examples"), list):
            raise ValueError("examples must be a list")
        return payload
    except Exception:
        return {"version": 1, "examples": []}


def learned_match(raw: str, portrait: Image.Image, learning: dict):
    current_ocr = normalize(raw)
    current_hash = difference_hash(portrait)
    best = None
    for example in learning.get("examples", []):
        visual = hash_similarity(current_hash, example.get("hash", ""))
        learned_ocr = example.get("ocr", "")
        ocr = SequenceMatcher(None, current_ocr, learned_ocr).ratio() if current_ocr and learned_ocr else 0.0
        # 画面非常接近可单独采用；稍低的画面相似度需要 OCR 一起支持。
        accepted = visual >= 0.92 or ocr >= 0.88 or (visual >= 0.84 and ocr >= 0.60)
        score = max(visual, ocr)
        if accepted and (best is None or score > best[0]):
            best = (score, example.get("chinese", ""), example.get("english", ""))
    return best


def save_learning_example(path: str, result: Recognition, hero: dict):
    with Image.open(path) as source:
        portrait = source.convert("RGB").crop(result.portrait_box)
    record = {
        "chinese": hero["chinese"],
        "english": hero["english"],
        "ocr": normalize(result.raw) if result.raw != "（未读到文字）" else "",
        "hash": difference_hash(portrait),
    }
    learning = load_learning_data()
    examples = learning["examples"]
    # 同一画面再次纠正时覆盖旧答案，避免互相冲突。
    examples[:] = [item for item in examples if item.get("hash") != record["hash"]]
    examples.append(record)
    temp_file = LEARNING_FILE.with_suffix(".tmp")
    temp_file.write_text(json.dumps(learning, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_file.replace(LEARNING_FILE)


def save_last_roster(results: list[Recognition]):
    heroes = [
        {
            "slot": result.slot,
            "chinese": result.chinese,
            "english": result.english,
        }
        for result in results
    ]
    ROSTER_FILE.write_text(
        json.dumps({"version": 2, "heroes": heroes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_last_roster() -> list[dict]:
    try:
        data = json.loads(ROSTER_FILE.read_text(encoding="utf-8"))
        heroes = data.get("heroes", [])
        return [
            {**hero, "slot": int(hero.get("slot", index))}
            for index, hero in enumerate(heroes)
        ]
    except Exception:
        return []


def match_hero(raw: str, language: str | None = None):
    best_item = None
    best_score = 0.0
    best_alias_len = 0
    for item in champions():
        aliases = hero_recognition_aliases(item, language)
        if language is None:
            english_aliases = {
                str(item["english"]).lower(),
                str(item.get("english_name", item["english"])).lower(),
            }
            aliases = [alias for alias in aliases if str(alias).lower() not in english_aliases]
        for alias in aliases:
            score = hero_alias_score(raw, alias)
            # 同分时优先更长、更不易误判的名称。
            if score > best_score or (score == best_score and len(alias) > best_alias_len):
                best_item, best_score, best_alias_len = item, score, len(alias)
    # 两字名称若任意放宽一个字会产生大量同分候选，因此使用词库里的形近字别名；
    # 三字以上允许约一个 OCR 错字。
    threshold = 1.0 if best_alias_len <= 2 else 0.64
    if best_item is None or best_score < threshold:
        return "未识别", "", best_score
    return hero_display_name(best_item, language or "zh-Hans"), best_item["english"], best_score


def match_scoreboard_hero(raw: str, language: str | None = None):
    """Match a loading/scoreboard name without skin-title substring traps.

    Exact English hero words must win before fuzzy matching.  On the real
    loading capture ``CONFESSION / MELODY MEL``, the old fuzzy pass selected
    Sion from the tail of ``CONFESSION`` before it ever considered the exact
    standalone ``MEL`` token.
    """
    def exact_english_match():
        for hero in champions():
            display_name = str(hero.get("english_name") or hero["english"])
            chunks = re.findall(r"[A-Za-z0-9]+", display_name)
            if not chunks:
                continue
            pattern = r"(?<![A-Za-z0-9])" + r"[\s'’._&-]*".join(
                re.escape(chunk) for chunk in chunks
            ) + r"(?![A-Za-z0-9])"
            if re.search(pattern, raw, flags=re.IGNORECASE):
                return (
                    hero_display_name(hero, language or "zh-Hans"),
                    hero["english"],
                    1.0,
                )
        return None

    # English is the primary profile only when the operator selected it.
    # Other profiles first use their own localized aliases and reach English
    # names only through the compatibility fallback below.
    if language in {None, "en"}:
        exact = exact_english_match()
        if exact:
            return exact
    chinese, english, confidence = match_hero(raw, language)
    if english:
        return chinese, english, confidence
    if language not in {None, "en"}:
        exact = exact_english_match()
        if exact:
            return exact
    # A stream may change game language without the operator changing the
    # combobox first.  Retry non-English aliases across all supported locales;
    # the selected language still controls only the returned display name.
    _fallback_name, fallback_english, fallback_confidence = match_hero(raw, None)
    if fallback_english:
        hero = hero_by_id(fallback_english)
        return (
            hero_display_name(hero, language or "zh-Hans") if hero else _fallback_name,
            fallback_english,
            fallback_confidence,
        )
    return chinese, english, confidence


def english_display_name(english_id: str) -> str:
    for hero in champions():
        if hero["english"] == english_id:
            return str(hero.get("english_name") or english_id)
    return english_id


def run_windows_ocr_details(directory: Path, language: str = "") -> dict[str, dict]:
    command = [
        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(OCR_SCRIPT), "-Directory", str(directory),
    ]
    if language:
        command.extend(["-Language", language])
    completed = subprocess.run(command, capture_output=True, timeout=60)
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        if not message:
            message = completed.stderr.decode("gb18030", errors="replace").strip()
        raise RuntimeError(message or "Windows OCR 调用失败")
    payload = completed.stdout.decode("utf-8-sig", errors="replace").strip()
    rows = json.loads(payload)
    if isinstance(rows, dict):
        rows = [rows]
    return {row["file"]: row for row in rows}


def run_windows_ocr(directory: Path, language: str = "") -> dict[str, str]:
    return {
        name: row.get("text", "")
        for name, row in run_windows_ocr_details(directory, language).items()
    }


def run_selected_ocr_details(directory: Path, language: str) -> dict[str, dict]:
    """英雄/名称 ROI 优先使用 PP-OCRv5 Mobile，并保留模型置信度。"""
    try:
        payload = PADDLE_CLIENT.request_directory(str(directory), language)
        texts = {
            str(name): str(text)
            for name, text in payload.get("texts", {}).items()
        }
        if texts:
            confidences = payload.get("confidences", {})
            items = payload.get("items", {})
            return {
                name: {
                    "text": text,
                    "confidence": max(0.0, min(1.0, float(confidences.get(name, 0.0)))),
                    "source": "paddleocr",
                    "items": list(items.get(name, [])),
                }
                for name, text in texts.items()
            }
        raise RuntimeError("PaddleOCR 未返回文字")
    except Exception:
        return {
            name: {
                "text": row.get("text", ""),
                "confidence": 0.60 if row.get("text") else 0.0,
                "source": "windows_ocr_fallback",
                "items": [{
                    "text": row.get("text", ""),
                    "confidence": 0.60 if row.get("text") else 0.0,
                }],
            }
            for name, row in run_windows_ocr_details(
                directory, windows_ocr_language(language)
            ).items()
        }


def run_selected_ocr(directory: Path, language: str) -> dict[str, str]:
    return {
        name: str(detail.get("text", ""))
        for name, detail in run_selected_ocr_details(directory, language).items()
    }


def ocr_detail_versions(detail: dict) -> list[tuple[str, float, str]]:
    """保留每个 Paddle 文本框的分数，避免玩家 ID 高分掩盖低分英雄名。"""
    source = str(detail.get("source") or "paddleocr")
    versions: list[tuple[str, float, str]] = []
    for item in detail.get("items", []):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if text and text not in {value[0] for value in versions}:
            versions.append((
                text,
                max(0.0, min(1.0, float(item.get("confidence", 0.0)))),
                source,
            ))
    full_text = str(detail.get("text", "")).strip()
    if full_text and full_text not in {value[0] for value in versions}:
        item_scores = [value[1] for value in versions]
        confidence = sum(item_scores) / len(item_scores) if item_scores else float(
            detail.get("confidence", 0.0)
        )
        versions.append((full_text, confidence, source))
    return versions


def _spell_event(parsed: dict, line_y: float | None = None) -> dict:
    return {
        "spell": parsed["spell"],
        "confidence": parsed.get("spell_score", parsed.get("score", 0.0)),
        "owner": parsed.get("hero", "未确定英雄"),
        "owner_english": parsed.get("english", ""),
        "owner_confidence": parsed.get("hero_score", 0.0),
        "target_ocr": parsed.get("hero_ocr", ""),
        "raw": parsed.get("raw", ""),
        "line_y": parsed.get("line_y", line_y),
        "source": parsed.get("source", "paddleocr"),
        "enemy_red": parsed.get("enemy_red"),
    }


def spell_event_needs_manual_review(event: dict) -> bool:
    """Only unresolved notifications with positive enemy-color evidence need review.

    Ally pings use the same summoner-spell words as enemy pings. Asking the
    operator to identify every unresolved line therefore turns ordinary ally
    notifications into false enemy reviews. A missing/false ``enemy_red`` is
    deliberately treated as non-enemy evidence; a recognized hero can still be
    accepted separately when it belongs to the already known enemy roster.
    """
    return not str(event.get("english") or "").strip() and event.get("enemy_red") is True


def _run_paddle_spell_image(path: str, language: str = "zh-Hans") -> dict:
    payload = PADDLE_CLIENT.request_image(path, language)
    return {
        "events": [_spell_event(event) for event in payload.get("events", [])],
        "raw": payload.get("raw", "（未读到文字）"),
        "box": tuple(payload["box"]),
        "backend": "PaddleOCR",
    }


def _windows_word_lines(words: list[dict]) -> list[tuple[str, float]]:
    groups: list[list[dict]] = []
    for word in sorted(words, key=lambda item: (
        item.get("y", 0) + item.get("height", 0) / 2,
        item.get("x", 0),
    )):
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        center_y = word.get("y", 0) + word.get("height", 0) / 2
        height = max(1, word.get("height", 0))
        nearest = None
        for group in groups:
            group_y = sum(item["center_y"] for item in group) / len(group)
            group_height = max(item["height"] for item in group)
            distance = abs(center_y - group_y)
            if distance <= max(12, 0.65 * max(height, group_height)) and (nearest is None or distance < nearest[0]):
                nearest = (distance, group)
        wrapped = {"text": text, "x": word.get("x", 0), "center_y": center_y, "height": height}
        if nearest is None:
            groups.append([wrapped])
        else:
            nearest[1].append(wrapped)
    return [
        ("".join(item["text"] for item in sorted(group, key=lambda item: item["x"])),
         sum(item["center_y"] for item in group) / len(group))
        for group in groups
    ]


def _run_windows_spell_image(path: str, language: str = "zh-Hans") -> dict:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    box = (0, int(height * 0.28), int(width * 0.48), int(height * 0.57))
    region = image.crop(box)
    gray = ImageOps.grayscale(region)
    with tempfile.TemporaryDirectory(prefix="spell_ocr_") as temp:
        temp_path = Path(temp)
        variants = {
            "color1": region,
            "color2": region.resize((region.width * 2, region.height * 2)),
            "contrast2": ImageEnhance.Contrast(gray).enhance(3.0).resize((gray.width * 2, gray.height * 2)),
        }
        for name, variant in variants.items():
            variant.save(temp_path / f"{name}.png")
        details = run_windows_ocr_details(temp_path, windows_ocr_language(language))

    raw_versions = list(dict.fromkeys(
        row.get("text", "").strip() for row in details.values() if row.get("text", "").strip()
    ))
    candidates = []
    for filename, row in details.items():
        words = row.get("words", [])
        if isinstance(words, dict):
            words = [words]
        scale = 2.0 if filename.startswith(("color2", "contrast2")) else 1.0
        candidates.extend((text, line_y / scale) for text, line_y in _windows_word_lines(words))
    # 某些 Windows OCR 版本不返回词坐标，保留整段文字作为最后回退。
    candidates.extend((text, None) for text in raw_versions)

    parsed_events = []
    for text, line_y in candidates:
        parsed = parse_spell_text(text, language)
        if parsed:
            parsed["source"] = "windows_ocr_fallback"
            parsed_events.append(_spell_event(parsed, line_y))
    events = []
    for event in sorted(parsed_events, key=lambda item: item["line_y"] if item["line_y"] is not None else 10**9):
        duplicate = next((
            old for old in events
            if old["spell"] == event["spell"]
            and old["owner"] == event["owner"]
            and (
                old["line_y"] is None or event["line_y"] is None
                or abs(old["line_y"] - event["line_y"]) <= 30
            )
        ), None)
        if duplicate is None:
            events.append(event)
    return {
        "events": events,
        "raw": " / ".join(raw_versions) or "（未读到文字）",
        "box": box,
        "backend": "Windows OCR 回退",
    }


def recognize_summoner_spells(path: str, language: str = "zh-Hans") -> dict:
    """逐行读取左侧消息；每一行各自生成“目标英雄＋技能”事件。"""
    try:
        return _run_paddle_spell_image(path, language)
    except Exception as paddle_error:
        payload = _run_windows_spell_image(path, language)
        payload["backend_error"] = str(paddle_error)
        return payload


def recognize(
    path: str,
    language: str = "zh-Hans",
    selected_rows: tuple[int, ...] | None = None,
    coordinate_profile: str | None = None,
) -> list[Recognition]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    layout = select_layout(width, height, coordinate_profile)
    x_ranges = layout["x_ranges"]
    ocr_bands = layout["ocr_bands"]
    portrait_y = layout["portrait_y"]
    row_indices = tuple(
        row for row in (selected_rows if selected_rows is not None else range(len(ocr_bands)))
        if 0 <= row < len(ocr_bands)
    )
    learning = load_learning_data()
    with tempfile.TemporaryDirectory(prefix="hero_ocr_") as temp:
        temp_path = Path(temp)
        for row in row_indices:
            bands = ocr_bands[row]
            for col, (card_x1, card_x2) in enumerate(x_ranges):
                slot = row * 5 + col
                x1, x2 = card_x1 + X_INSET, card_x2 - X_INSET
                for band_index, (y1, y2) in enumerate(bands):
                    box = (int(width * x1), int(height * y1), int(width * x2), int(height * y2))
                    gray = ImageOps.grayscale(image.crop(box))
                    # PP-OCRv5 Mobile 在真实 4:3 / 宽屏样本上可直接读取原尺寸灰度 ROI；
                    # 避免四倍放大可把五张卡片的热推理从约 20 秒降到约 4–5 秒。
                    variants = {
                        "gray1": gray,
                    }
                    for variant_name, variant in variants.items():
                        variant = ImageOps.expand(variant, border=32, fill=0)
                        variant.save(temp_path / f"{slot:02d}_band{band_index}_{variant_name}.png")
        ocr_details = run_selected_ocr_details(temp_path, language)
        fallback_path = temp_path / "fallback"
        fallback_path.mkdir(exist_ok=True)
        for row in row_indices:
            bands = ocr_bands[row]
            for col, (card_x1, card_x2) in enumerate(x_ranges):
                slot = row * 5 + col
                primary_texts = [
                    ocr_details.get(
                        f"{slot:02d}_band{band_index}_gray1.png", {}
                    ).get("text", "")
                    for band_index in range(len(bands))
                ]
                if any(match_scoreboard_hero(raw, language)[1] for raw in primary_texts if raw.strip()):
                    continue
                for band_index, (y1, y2) in enumerate(bands):
                    box = (
                        int(width * (card_x1 + X_INSET)), int(height * y1),
                        int(width * (card_x2 - X_INSET)), int(height * y2),
                    )
                    gray = ImageOps.autocontrast(ImageOps.grayscale(image.crop(box)))
                    fallback = ImageEnhance.Contrast(gray).enhance(2.8).resize(
                        (gray.width * 4, gray.height * 4)
                    )
                    fallback = ImageOps.expand(fallback, border=32, fill=0)
                    fallback.save(fallback_path / f"{slot:02d}_band{band_index}_fallback.png")
        if any(fallback_path.glob("*.png")):
            ocr_details.update(run_selected_ocr_details(fallback_path, language))

    results = []
    for row in row_indices:
        bands = ocr_bands[row]
        for col, (card_x1, card_x2) in enumerate(x_ranges):
            slot = row * 5 + col
            candidates = []
            for band_index, (y1, y2) in enumerate(bands):
                box = (
                    int(width * (card_x1 + X_INSET)), int(height * y1),
                    int(width * (card_x2 - X_INSET)), int(height * y2),
                )
                raw_versions = []
                for variant in ("gray1", "fallback"):
                    detail = ocr_details.get(
                        f"{slot:02d}_band{band_index}_{variant}.png", {}
                    )
                    for version in ocr_detail_versions(detail):
                        if version[0] not in {item[0] for item in raw_versions}:
                            raw_versions.append(version)
                if raw_versions:
                    # 分别匹配可避免某个劣质 OCR 结果拖累好结果；合并文本可补回漏字。
                    combined_raw = " / ".join(item[0] for item in raw_versions)
                    match_versions = [
                        *raw_versions,
                        (
                            combined_raw,
                            max(item[1] for item in raw_versions),
                            raw_versions[0][2],
                        ),
                    ]
                else:
                    match_versions = [("", 0.0, "unrecognized")]
                for raw, ocr_confidence, source in match_versions:
                    chinese, english, match_confidence = match_scoreboard_hero(raw, language)
                    confidence = min(match_confidence, ocr_confidence) if english else 0.0
                    candidates.append((
                        confidence, bool(english), raw, chinese, english, box, source
                    ))
            # 优先选择成功匹配的窄带；同为成功或失败时采用置信度更高者。
            confidence, _, raw, chinese, english, box, source = max(
                candidates, key=lambda item: (item[1], item[0], bool(item[2]))
            )
            portrait_box = (
                int(width * card_x1), int(height * portrait_y[row][0]),
                int(width * card_x2), int(height * portrait_y[row][1]),
            )
            learned = learned_match(raw, image.crop(portrait_box), learning)
            if learned and (not english or learned[0] >= 0.90):
                confidence, _learned_name, english = learned
                learned_hero = hero_by_id(english)
                chinese = hero_display_name(learned_hero, language) if learned_hero else _learned_name
                source = "learned_manual"
            results.append(Recognition(
                slot, chinese, english, raw or "（未读到文字）", confidence,
                box, portrait_box, source=source,
            ))
    return results


def _scoreboard_kda_rows(
    words: list[dict],
    width: int,
    height: int,
    enemy_side: str = "right",
) -> list[float]:
    """用敌方五组 K/D/A 定位计分板五行。

    Windows OCR 在较宽的 Discord 扩展画面里经常不把 ``1/3/0`` 的
    两个斜杠作为独立字符返回，而是把它们误读成数字 ``1``，最终得到
    ``11310``。因此这里同时接受三种等价证据：两个独立斜杠、一个完整
    ``K/D/A`` 词，以及这种稳定出现的 ``K1D1A`` 紧凑误读。只在计分板
    固定 K/D/A 列的窄横向范围内使用紧凑形式，避免把金币或玩家 ID 当行。
    """
    slash_ys = []
    compact_kda_ys = []
    for word in words:
        text = str(word.get("text", "")).strip()
        word_x = float(word.get("x", 0))
        on_enemy_side = (
            width * 0.26 <= word_x <= width * 0.43
            if enemy_side == "left"
            else width * 0.62 <= word_x <= width * 0.80
        )
        if not on_enemy_side:
            continue
        center_y = float(word.get("y", 0)) + float(word.get("height", 0)) / 2
        if not height * 0.08 <= center_y <= height * 0.95:
            continue
        if text in {"/", "／", "|", "｜"}:
            slash_ys.append(center_y)
            continue
        normalized = re.sub(r"\s+", "", text).replace("／", "/")
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{1,2}", normalized):
            compact_kda_ys.append(center_y)
            continue
        # Real 1942x910 Discord failure sample: 1/3/0 -> 11310,
        # 1/2/0 -> 11210, 0/2/1 -> 01211.  Each lost slash becomes ``1``.
        if re.fullmatch(r"\d{1,2}1\d{1,2}1\d{1,2}", normalized):
            compact_kda_ys.append(center_y)
    groups: list[list[float]] = []
    for center_y in sorted(slash_ys):
        if groups and abs(center_y - sum(groups[-1]) / len(groups[-1])) <= height * 0.018:
            groups[-1].append(center_y)
        else:
            groups.append([center_y])
    rows = [sum(group) / len(group) for group in groups if len(group) >= 2]
    for center_y in compact_kda_ys:
        if not any(abs(center_y - existing) <= height * 0.018 for existing in rows):
            rows.append(center_y)
    rows.sort()
    if len(rows) == 5:
        return rows
    if 3 <= len(rows) <= 4:
        typical_spacing = height * 0.105
        spacing_samples = []
        for first, second in zip(rows, rows[1:]):
            gap = second - first
            steps = max(1, round(gap / typical_spacing))
            spacing_samples.append(gap / steps)
        spacing = median(spacing_samples) if spacing_samples else typical_spacing
        candidates = []
        for detected in rows:
            for index in range(5):
                start = detected - index * spacing
                grid = [start + offset * spacing for offset in range(5)]
                if grid[0] < height * 0.08 or grid[-1] > height * 0.97:
                    continue
                score = sum(min(abs(value - point) for point in grid) for value in rows)
                candidates.append((score, grid))
        if candidates:
            return min(candidates, key=lambda item: item[0])[1]
    if len(rows) != 5:
        side_label = "左侧" if enemy_side == "left" else "右侧"
        raise RuntimeError(
            f"没有在计分板{side_label}可靠定位五行 K/D/A（当前找到 {len(rows)} 行）。"
            f"请框住完整计分板，并确保{side_label}五名玩家都在画面内。"
        )
    return rows


def recognize_scoreboard(
    path: str,
    language: str = "zh-Hans",
    enemy_side: str = "right",
) -> dict:
    """识别游戏内计分板配置侧的敌方五人，并返回头像/技能图标裁剪位置。"""
    image = Image.open(path).convert("RGB")
    width, height = image.size
    enemy_side = "left" if enemy_side == "left" else "right"
    with tempfile.TemporaryDirectory(prefix="scoreboard_ocr_") as temp:
        temp_path = Path(temp)
        # 只 OCR 计分板敌方 K/D/A 列，不把整张直播/桌面反复交给 OCR。
        if enemy_side == "left":
            layout_box = (
                int(width * 0.15), int(height * 0.12),
                int(width * 0.42), int(height * 0.92),
            )
        else:
            layout_box = (
                int(width * 0.64), int(height * 0.12),
                int(width * 0.92), int(height * 0.92),
            )
        image.crop(layout_box).save(temp_path / "layout_roi.png")
        # The Windows user-profile OCR may split one K/D/A into isolated
        # digits and lose both slashes, especially when the selected UI
        # language pack is unavailable. English OCR recognizes the scoreboard
        # digits much more consistently regardless of the game language. Merge
        # both passes; row grouping below deduplicates their shared glyphs.
        detail_versions: list[dict] = []
        requested_languages = [windows_ocr_language(language), "en", ""]
        for ocr_language in dict.fromkeys(requested_languages):
            try:
                detail_versions.append(
                    run_windows_ocr_details(temp_path, ocr_language)["layout_roi.png"]
                )
            except Exception:
                continue
        if not detail_versions:
            raise RuntimeError("Windows OCR 无法读取计分板 K/D/A 区域。")
        words = []
        for details in detail_versions:
            version_words = details.get("words", [])
            if isinstance(version_words, dict):
                version_words = [version_words]
            words.extend(word for word in version_words if isinstance(word, dict))
        offset_x, offset_y = layout_box[0], layout_box[1]
        words = [
            {
                **word,
                "x": float(word.get("x", 0)) + offset_x,
                "y": float(word.get("y", 0)) + offset_y,
            }
            for word in words
        ]
        row_ys = _scoreboard_kda_rows(words, width, height, enemy_side)
        try:
            (temp_path / "layout_roi.png").unlink()
        except OSError:
            pass

        name_left, name_right = ((0.105, 0.245) if enemy_side == "left" else (0.565, 0.690))

        for index, center_y in enumerate(row_ys):
            box = (
                int(width * name_left), int(center_y - height * 0.012),
                int(width * name_right), int(center_y + height * 0.060),
            )
            crop = image.crop(box)
            variants = {
                "color": crop.resize((crop.width * 3, crop.height * 3)),
            }
            for variant_name, variant in variants.items():
                variant.save(temp_path / f"row_{index}_{variant_name}.png")
        details = run_selected_ocr_details(temp_path, language)
        fallback_path = temp_path / "fallback"
        fallback_path.mkdir(exist_ok=True)
        for index, center_y in enumerate(row_ys):
            primary = details.get(f"row_{index}_color.png", {}).get("text", "")
            if match_scoreboard_hero(primary, language)[1]:
                continue
            box = (
                int(width * name_left), int(center_y - height * 0.012),
                int(width * name_right), int(center_y + height * 0.060),
            )
            gray = ImageOps.autocontrast(ImageOps.grayscale(image.crop(box)))
            fallback = ImageEnhance.Contrast(gray).enhance(2.8).resize(
                (gray.width * 4, gray.height * 4)
            )
            fallback.save(fallback_path / f"row_{index}_fallback.png")
        if any(fallback_path.glob("*.png")):
            details.update(run_selected_ocr_details(fallback_path, language))

    results: list[Recognition] = []
    spell_boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for index, center_y in enumerate(row_ys):
        box = (
            int(width * name_left), int(center_y - height * 0.012),
            int(width * name_right), int(center_y + height * 0.060),
        )
        raw_versions = []
        for variant in ("color", "fallback"):
            detail = details.get(f"row_{index}_{variant}.png", {})
            for version in ocr_detail_versions(detail):
                if version[0] not in {item[0] for item in raw_versions}:
                    raw_versions.append(version)
        candidates = []
        match_versions = list(raw_versions)
        if raw_versions:
            match_versions.append((
                " / ".join(item[0] for item in raw_versions),
                max(item[1] for item in raw_versions),
                raw_versions[0][2],
            ))
        for raw, ocr_confidence, source in match_versions:
            chinese, english, match_confidence = match_scoreboard_hero(raw, language)
            confidence = min(match_confidence, ocr_confidence) if english else 0.0
            candidates.append((bool(english), confidence, raw, chinese, english, source))
        _, confidence, raw, chinese, english, source = max(
            candidates or [(False, 0.0, "", "未识别", "", "unrecognized")],
            key=lambda item: (item[0], item[1], bool(item[2])),
        )
        portrait_center_x = width * (0.080 if enemy_side == "left" else 0.548)
        portrait_center_y = center_y + height * 0.023
        portrait_size = height * 0.061
        portrait_box = (
            int(portrait_center_x - portrait_size / 2), int(portrait_center_y - portrait_size / 2),
            int(portrait_center_x + portrait_size / 2), int(portrait_center_y + portrait_size / 2),
        )
        results.append(Recognition(
            index, chinese, english, raw or "（未读到文字）", confidence,
            box, portrait_box, source=source,
        ))

        # Wild Rift 圆形技能槽按画面宽度缩放；框住完整图标后由 OpenCV
        # 固定圆形内核去掉边框。不要用跨尺度“每模板各取最大”，会把屏障猜成治疗。
        icon_size = max(20, int(min(width * 0.0265, height * 0.0385)))
        icon_center_x = width * (0.0295 if enemy_side == "left" else 0.503)
        centers_y = (
            center_y + icon_size * 0.08,
            center_y + icon_size * 1.16,
        )
        spell_boxes[index] = [
            (
                int(icon_center_x - icon_size / 2), int(icon_y - icon_size / 2),
                int(icon_center_x + icon_size / 2), int(icon_y + icon_size / 2),
            )
            for icon_y in centers_y
        ]
    return {
        "results": results,
        "spell_boxes": spell_boxes,
        "row_ys": row_ys,
        "enemy_side": enemy_side,
    }


def _loading_spell_boxes(
    width: int,
    height: int,
    results: list[Recognition],
    coordinate_profile: str | None = None,
) -> dict[int, list[tuple[int, int, int, int]]]:
    layout = select_layout(width, height, coordinate_profile)
    boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for result in results:
        row = 0 if result.slot < 5 else 1
        card_left_ratio, card_right_ratio = layout["x_ranges"][result.slot % 5]
        card_left = int(card_left_ratio * width)
        card_width = int((card_right_ratio - card_left_ratio) * width)
        y_top_ratio, y_bottom_ratio = layout["spell_icon_y"][row]
        center_y = int((y_top_ratio + y_bottom_ratio) * height / 2)
        slot_boxes = []
        for relative_left, relative_right in layout["spell_icon_x"]:
            x1 = card_left + int(relative_left * card_width)
            edge = max(18, int((relative_right - relative_left) * card_width))
            y1 = max(0, center_y - edge // 2)
            slot_boxes.append((x1, y1, x1 + edge, y1 + edge))
        boxes[result.slot] = slot_boxes
    return boxes


def _accepted_template_spells(raw_spells: list[dict]) -> list[dict]:
    accepted = []
    for slot_index, result in enumerate(raw_spells[:2]):
        name = result.get("name")
        if not name:
            continue
        accepted.append({
            "name": str(name),
            "confidence": float(result.get("confidence") or 0.0),
            "source": "opencv_icon_template",
            "slot_index": slot_index,
        })
    return accepted


def _loading_row_border_redness(
    image: Image.Image,
    row: int,
    coordinate_profile: str | None = None,
) -> float:
    width, height = image.size
    layout = select_layout(width, height, coordinate_profile)
    y_range = layout["frame_y"][row]
    values = []
    for left_ratio, right_ratio in layout["x_ranges"]:
        card_width = max(1, int(width * (right_ratio - left_ratio)))
        expected_x = int(width * right_ratio)
        y1, y2 = int(height * y_range[0]), int(height * y_range[1])
        inset_y = max(2, int((y2 - y1) * 0.025))
        search = max(3, int(card_width * 0.025))
        half_width = max(1, int(card_width * 0.006))
        candidate_scores = []
        for offset in range(-search, search + 1):
            x = expected_x + offset
            strip = image.crop((
                max(0, x - half_width), y1 + inset_y,
                min(width, x + half_width + 1), y2 - inset_y,
            )).convert("RGB").resize((5, 96), Image.Resampling.BILINEAR)
            pixels = _pixel_list(strip)
            red_pixels = sum(
                1 for red, green, blue in pixels
                if red > 75
                and red - green > 22
                and red - blue > 18
                and red > green * 1.18
                and red > blue * 1.12
            )
            candidate_scores.append(red_pixels / max(1, len(pixels)))
        values.append(max(candidate_scores, default=0.0))
    return float(median(values)) if values else 0.0


def detect_loading_enemy_row(
    image: Image.Image,
    coordinate_profile: str | None = None,
) -> tuple[str, float]:
    top = _loading_row_border_redness(image, 0, coordinate_profile)
    bottom = _loading_row_border_redness(image, 1, coordinate_profile)
    difference = abs(top - bottom)
    # Five-card median color evidence is stable even when decorative skins tint
    # both rows red. Real Discord loading captures showed the correct enemy row
    # only 0.05-0.10 redder; the former 0.10 cut-off discarded those frames.
    if difference >= 0.045:
        return ("top" if top > bottom else "bottom"), min(0.99, 0.65 + difference)
    return "bottom", 0.49


def resolve_loading_enemy_row(
    image: Image.Image,
    enemy_side_override: str | None = None,
    coordinate_profile: str | None = None,
) -> tuple[str, float]:
    """Use the operator's explicit enemy row when automatic color evidence is weak."""
    if enemy_side_override in {"top", "bottom"}:
        return str(enemy_side_override), 1.0
    return detect_loading_enemy_row(image, coordinate_profile)


def _apply_hybrid_to_recognitions(
    results: list[Recognition],
    final: dict,
    *,
    slot_offset: int,
    language: str = "zh-Hans",
) -> None:
    by_slot = {result.slot: result for result in results}
    for lane_index, lane in enumerate(("TOP", "JG", "MID", "ADC", "SUP")):
        lane_data = final.get("lanes", {}).get(lane, {})
        row_index = lane_data.get("row_index")
        if not isinstance(row_index, int):
            row_index = lane_index
        result = by_slot.get(slot_offset + row_index)
        hero_id = str(lane_data.get("hero_english") or "")
        hero = next((item for item in champions() if item["english"] == hero_id), None)
        if result is None:
            continue
        if hero is None:
            result.chinese = "未识别"
            result.english = ""
            result.confidence = 0.0
            result.source = str(lane_data.get("hero_source") or "unrecognized")
            result.lane = lane
            result.summoner_spells = []
            continue
        result.chinese = hero_display_name(hero, language)
        result.english = hero_id
        result.confidence = float(lane_data.get("hero_confidence") or 0.0)
        result.source = str(lane_data.get("hero_source") or "unrecognized")
        result.lane = lane
        result.summoner_spells = list(lane_data.get("summoner_spells") or [])


def _run_optional_local_ai(
    image: Image.Image,
    traditional: dict,
    *,
    enemy_box: tuple[int, int, int, int] | None,
    already_single_team: bool = False,
    operator_confirmed: bool = False,
) -> tuple[dict, dict | None, Image.Image | None]:
    if not screenshot_needs_local_ai(traditional):
        return traditional, None, None
    ai_image, input_mode = prepare_local_ai_image(
        image,
        screen_type=traditional["screen_type"],
        enemy_side=traditional["enemy_side"],
        enemy_box=enemy_box,
        already_single_team=already_single_team,
    )
    try:
        ai_result = LOCAL_AI_CLIENT.analyze_match_image(
            ai_image,
            expected_screen_type=traditional["screen_type"],
            enemy_side=traditional["enemy_side"],
            operator_confirmed=operator_confirmed,
        )
        ai_result["input_mode"] = input_mode
        merged = merge_local_ai_result(traditional, ai_result)
        if merged.get("recognition_source") != "paddleocr_opencv_with_local_ai_fallback":
            merged["message"] = "传统识别完成；本地 AI 候选未通过保守合并门槛"
        return merged, ai_result, ai_image
    except Exception as exc:
        fallback = traditional
        if isinstance(exc, LocalAIError):
            fallback = dict(traditional)
            fallback["local_ai_status"] = exc.status or "request_failed"
            fallback["local_ai_message"] = str(exc)
            fallback["message"] = (
                f"{traditional.get('message') or '传统识别完成'}；"
                f"{exc}，已保留传统识别结果"
            )
        return fallback, {
            "error": f"{type(exc).__name__}: {exc}",
            "input_mode": input_mode,
        }, ai_image


def _local_ai_status_suffix(payload: dict) -> str:
    status = str(payload.get("local_ai_status") or "")
    return {
        "disabled": "；本地AI已关闭",
        "endpoint_unreachable": "；本地AI未连接",
        "model_missing": "；AI模型未安装",
    }.get(status, "")


def recognize_loading_hybrid(
    path: str,
    language: str = "zh-Hans",
    *,
    allow_local_ai: bool = True,
    confirmed_loading: bool = False,
    enemy_side_override: str | None = None,
    coordinate_profile: str | None = None,
) -> dict:
    image = Image.open(path).convert("RGB")
    layout = select_layout(image.width, image.height, coordinate_profile)
    applied_coordinate_profile = {
        "4:3": "ipad_4_3",
        "16:9": "phone_16_9",
        "宽屏": "phone_ultrawide",
    }[str(layout["name"])]
    enemy_side, enemy_side_confidence = resolve_loading_enemy_row(
        image,
        enemy_side_override,
        applied_coordinate_profile,
    )
    enemy_row = 0 if enemy_side == "top" else 1
    results = recognize(
        path,
        language,
        selected_rows=(enemy_row,),
        coordinate_profile=applied_coordinate_profile,
    )
    spell_boxes = _loading_spell_boxes(
        image.width,
        image.height,
        results,
        applied_coordinate_profile,
    )
    hero_boxes = {str(result.slot): list(result.portrait_box) for result in results}
    template_payload = PADDLE_CLIENT.request_templates(
        path,
        hero_boxes,
        {str(slot): [list(box) for box in boxes] for slot, boxes in spell_boxes.items()},
        "loading_screen",
    )
    enemy_offset = 0 if enemy_side == "top" else 5
    entries = []
    for result in results:
        template_hero = template_payload.get("heroes", {}).get(str(result.slot), {})
        fused = fuse_hero(
            result.english, result.confidence, template_hero, result.source
        )
        hero_id = fused["hero_id"]
        hero = next((item for item in champions() if item["english"] == hero_id), None)
        if enemy_offset <= result.slot < enemy_offset + 5:
            entries.append({
                **fused,
                "row_index": result.slot - enemy_offset,
                "summoner_spells": _accepted_template_spells(
                    template_payload.get("spells", {}).get(str(result.slot), [])
                ),
            })
        if hero and fused["source"].startswith("opencv"):
            result.chinese = hero_display_name(hero, language)
            result.english = hero_id
            result.confidence = float(fused["confidence"])
            result.source = str(fused["source"])

    traditional = build_result(
        screen_type="loading_screen",
        enemy_side=enemy_side,
        entries=entries,
        language=language,
    )
    traditional["enemy_side_confidence"] = enemy_side_confidence
    traditional["coordinate_profile"] = applied_coordinate_profile
    if enemy_side_override in {"top", "bottom"}:
        traditional["enemy_side_source"] = "operator"
    if enemy_side == "top":
        enemy_box = (0, 0, image.width, int(image.height * 0.50))
    else:
        enemy_box = (0, int(image.height * 0.48), image.width, image.height)
    if allow_local_ai:
        final, ai_raw, ai_image = _run_optional_local_ai(
            image,
            traditional,
            enemy_box=enemy_box,
            operator_confirmed=confirmed_loading,
        )
    else:
        final = dict(traditional)
        final["local_ai_status"] = "stream_fast_path"
        final["message"] = (
            f"{traditional.get('message') or '传统识别完成'}；"
            "Discord 自动识别采用快速路径，未等待慢速本地视觉 AI"
        )
        ai_raw = {"skipped": "discord_stream_fast_path"}
        ai_image = None
    _apply_hybrid_to_recognitions(
        results, final, slot_offset=enemy_offset, language=language
    )
    debug_dir = save_debug_bundle(image, traditional, ai_raw, final, ai_image)
    final["debug_dir"] = debug_dir
    try:
        (Path(debug_dir) / "final_result.json").write_text(
            json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (Path(debug_dir) / "template_candidates.json").write_text(
            json.dumps(template_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass
    return {
        **final,
        "recognitions": results,
        "hybrid": final,
        "template": template_payload,
    }


def recognize_scoreboard_hybrid(
    path: str,
    language: str = "zh-Hans",
    enemy_side: str = "right",
    *,
    allow_local_ai: bool = True,
) -> dict:
    image = Image.open(path).convert("RGB")
    payload = recognize_scoreboard(path, language, enemy_side)
    results: list[Recognition] = payload["results"]
    hero_boxes = {str(result.slot): list(result.portrait_box) for result in results}
    spell_boxes = payload.get("spell_boxes", {})
    template_payload = PADDLE_CLIENT.request_templates(
        path,
        hero_boxes,
        {str(slot): [list(box) for box in boxes] for slot, boxes in spell_boxes.items()},
        "in_game_scoreboard",
    )
    entries = []
    for result in results:
        fused = fuse_hero(
            result.english,
            result.confidence,
            template_payload.get("heroes", {}).get(str(result.slot), {}),
            result.source,
        )
        entries.append({
            **fused,
            "row_index": result.slot,
            "summoner_spells": _accepted_template_spells(
                template_payload.get("spells", {}).get(str(result.slot), [])
            ),
        })
    traditional = build_result(
        screen_type="in_game_scoreboard",
        enemy_side=payload.get("enemy_side", enemy_side),
        entries=entries,
        language=language,
    )
    row_ys = list(payload.get("row_ys") or [])
    enemy_box = None
    if row_ys:
        top = max(0, int(min(row_ys) - image.height * 0.10))
        bottom = min(image.height, int(max(row_ys) + image.height * 0.10))
        if traditional["enemy_side"] == "left":
            enemy_box = (0, top, int(image.width * 0.48), bottom)
        else:
            enemy_box = (int(image.width * 0.48), top, int(image.width * 0.93), bottom)
    if allow_local_ai:
        final, ai_raw, ai_image = _run_optional_local_ai(
            image,
            traditional,
            enemy_box=enemy_box,
            already_single_team=image.width < image.height * 1.3,
        )
    else:
        final = dict(traditional)
        final["local_ai_status"] = "stream_fast_path"
        final["message"] = (
            f"{traditional.get('message') or '传统识别完成'}；"
            "Discord 自动识别采用快速路径，未等待慢速本地视觉 AI"
        )
        ai_raw = {"skipped": "discord_stream_fast_path"}
        ai_image = None
    _apply_hybrid_to_recognitions(results, final, slot_offset=0, language=language)
    debug_dir = save_debug_bundle(image, traditional, ai_raw, final, ai_image)
    final["debug_dir"] = debug_dir
    try:
        (Path(debug_dir) / "final_result.json").write_text(
            json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (Path(debug_dir) / "template_candidates.json").write_text(
            json.dumps(template_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass
    return {
        **payload,
        **final,
        "hybrid": final,
        "template": template_payload,
    }


class LearningDialog(QDialog):
    def __init__(
        self,
        portrait: QPixmap,
        current: Recognition,
        language: str = "zh-Hans",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("纠正并学习")
        self.resize(860, 700)

        preview = QLabel()
        preview.setAlignment(Qt.AlignCenter)
        preview.setPixmap(portrait.scaled(190, 145, Qt.KeepAspectRatio, Qt.SmoothTransformation))

        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索英雄中文名或英文名…")
        self.language = language
        self.items = sorted(champions(), key=lambda item: hero_display_name(item, language))
        self.buttons = []
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setSpacing(8)
        for index, item in enumerate(self.items):
            button = QToolButton()
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(64, 64))
            icon_path = ICON_DIR / f"{item['english']}.jpg"
            if icon_path.exists():
                button.setIcon(QIcon(str(icon_path)))
            display_name = hero_display_name(item, language)
            button.setText(display_name)
            button.setToolTip(f"{display_name} ({item.get('english_name', item['english'])})")
            button.setFixedSize(92, 92)
            button.setProperty(
                "search_text",
                (
                    f"{item['chinese']} {item.get('cn_chinese', '')} "
                    f"{item.get('traditional_chinese', '')} {item.get('japanese', '')} "
                    f"{item.get('english_name', item['english'])} {item['english']}"
                ).lower(),
            )
            button.setStyleSheet("""
                QToolButton { border: 2px solid transparent; border-radius: 8px; padding: 3px; }
                QToolButton:hover { background: #253553; border-color: #4f76b5; }
                QToolButton:checked { background: #173f73; border-color: #38a3ff; color: white; }
            """)
            self.group.addButton(button, index)
            self.buttons.append(button)
            grid.addWidget(button, index // 8, index % 8)
            if current.english and item["english"] == current.english:
                button.setChecked(True)

        self.search.textChanged.connect(self.filter_icons)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(grid_host)

        note = QLabel("点击当前所选版本的正确英雄头像。程序会在本地保存 OCR 特征和画面指纹。")
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存并学习")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(preview)
        layout.addWidget(self.search)
        layout.addWidget(scroll, 1)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def filter_icons(self, text: str):
        needle = text.strip().lower()
        for button in self.buttons:
            button.setVisible(not needle or needle in button.property("search_text"))

    def selected_hero(self):
        selected = self.group.checkedId()
        return self.items[selected] if selected >= 0 else None


class ScreenRegionSelector(QWidget):
    selected = Signal(object)
    cancelled = Signal()

    def __init__(
        self,
        screen,
        instruction: str = "拖拽框住左侧召唤师技能提示区；按 Esc 取消",
    ):
        super().__init__(None)
        self.target_screen = screen
        self.instruction = instruction
        self.drag_start = None
        self.drag_current = None
        self.finished_selection = False
        self.setGeometry(screen.geometry())
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def showEvent(self, event):
        super().showEvent(event)
        self.activateWindow()
        self.setFocus()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_start = event.position().toPoint()
            self.drag_current = self.drag_start
            self.update()

    def mouseMoveEvent(self, event):
        if self.drag_start is not None:
            self.drag_current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or self.drag_start is None:
            return
        self.drag_current = event.position().toPoint()
        rectangle = QRect(self.drag_start, self.drag_current).normalized()
        if rectangle.width() < 40 or rectangle.height() < 25:
            self.drag_start = None
            self.drag_current = None
            self.update()
            return
        # Qt 的选区坐标是逻辑像素，ImageGrab 使用物理像素；按所在屏幕 DPR 转换。
        physical_rectangle = logical_rect_to_capture_box(self.target_screen, rectangle)
        self.finished_selection = True
        self.selected.emit(physical_rectangle)
        self.close()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.finished_selection = True
            self.cancelled.emit()
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if not self.finished_selection:
            self.finished_selection = True
            self.cancelled.emit()
        super().closeEvent(event)

    def close_silently(self):
        self.finished_selection = True
        self.close()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 115))
        if self.drag_start is not None and self.drag_current is not None:
            rectangle = QRect(self.drag_start, self.drag_current).normalized()
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.fillRect(rectangle, Qt.transparent)
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            painter.setPen(QPen(QColor("#38ef7d"), 3))
            painter.drawRect(rectangle)
            size_text = f"{rectangle.width()} × {rectangle.height()}"
            painter.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
            painter.drawText(rectangle.adjusted(8, 8, -8, -8), Qt.AlignTop | Qt.AlignLeft, size_text)
        painter.setPen(QColor("white"))
        painter.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        painter.drawText(
            self.rect().adjusted(24, 18, -24, -18),
            Qt.AlignTop | Qt.AlignHCenter,
            self.instruction,
        )
        painter.end()


class MultiScreenRegionSelector(QObject):
    """每块显示器使用独立遮罩，避免高 DPI/多屏坐标错位。"""

    selected = Signal(object)
    cancelled = Signal()

    def __init__(self, instruction: str):
        super().__init__()
        self.finished = False
        self.overlays = [
            ScreenRegionSelector(screen, instruction)
            for screen in QApplication.screens()
        ]
        for overlay in self.overlays:
            overlay.selected.connect(self._on_selected)
            overlay.cancelled.connect(self._on_cancelled)

    def show(self):
        for overlay in self.overlays:
            overlay.show()

    def _close_all(self):
        for overlay in self.overlays:
            overlay.close_silently()

    def _on_selected(self, box):
        if self.finished:
            return
        self.finished = True
        self._close_all()
        self.selected.emit(box)

    def _on_cancelled(self):
        if self.finished:
            return
        self.finished = True
        self._close_all()
        self.cancelled.emit()


class LiveMonitorWorker(QThread):
    event_detected = Signal(object)
    frame_observed = Signal(object)
    ocr_observed = Signal(object)
    status_changed = Signal(str)
    failed = Signal(str)
    ai_fallback_requested = Signal(object)

    def __init__(
        self,
        region_box: tuple[int, int, int, int],
        interval_ms: int = 250,
        language: str = "zh-Hans",
        capture_provider=None,
        known_enemy_hero_ids: tuple[str, ...] = (),
    ):
        super().__init__()
        self.region_box = region_box
        self.interval_ms = interval_ms
        self.language = language
        self.capture_provider = capture_provider
        self.known_enemy_hero_ids = tuple(
            str(value) for value in known_enemy_hero_ids if str(value)
        )

    def run(self):
        x, y, width, height = self.region_box
        active_misses: dict[tuple[str, str], int] = {}
        last_emitted: dict[tuple[str, str], float] = {}
        low_confidence_hits: dict[tuple[str, str], int] = {}
        low_confidence_misses: dict[tuple[str, str], int] = {}
        frame_buffer: deque = deque(maxlen=24)
        frame_lock = threading.Lock()
        capture_stop = threading.Event()
        capture_state = {"count": 0, "error": None, "misses": 0}
        scan_count = 0
        blank_count = 0
        last_raw = None
        last_ai_request = 0.0

        def capture_loop():
            while not capture_stop.is_set() and not self.isInterruptionRequested():
                try:
                    if callable(self.capture_provider):
                        try:
                            frame = self.capture_provider()
                            if frame is None:
                                raise RuntimeError("Discord 直播画面暂时无法读取")
                            frame = frame.convert("RGB")
                        except Exception as exc:
                            with frame_lock:
                                capture_state["misses"] += 1
                                misses = capture_state["misses"]
                            if misses == 1 or misses % 40 == 0:
                                self.status_changed.emit(
                                    f"Discord 直播画面暂时无法读取，正在后台等待恢复（连续 {misses} 帧）"
                                )
                            capture_stop.wait(self.interval_ms / 1000.0)
                            continue
                        with frame_lock:
                            recovered_misses = capture_state["misses"]
                            capture_state["misses"] = 0
                        if recovered_misses:
                            self.status_changed.emit("Discord 直播画面已恢复，继续实时监控")
                    else:
                        frame = ImageGrab.grab(
                            bbox=(x, y, x + width, y + height),
                            all_screens=True,
                        ).convert("RGB")
                    with frame_lock:
                        capture_state["count"] += 1
                        frame_buffer.append((capture_state["count"], time.monotonic(), frame))
                except Exception as exc:
                    with frame_lock:
                        capture_state["error"] = exc
                    capture_stop.set()
                    return
                capture_stop.wait(self.interval_ms / 1000.0)

        producer = threading.Thread(
            target=capture_loop,
            name="wildrift-screen-capture",
            daemon=True,
        )
        try:
            with tempfile.TemporaryDirectory(prefix="summoner_live_") as temp:
                frame_path = Path(temp) / "region.png"
                producer.start()
                last_processed_frame = None
                while not self.isInterruptionRequested():
                    candidates = []
                    capture_error = None
                    while not candidates and not self.isInterruptionRequested():
                        with frame_lock:
                            if frame_buffer:
                                candidates = list(frame_buffer)
                                frame_buffer.clear()
                            capture_error = capture_state["error"]
                        if capture_error is not None:
                            raise capture_error
                        if not candidates:
                            capture_stop.wait(0.03)
                    if not candidates:
                        break

                    if last_processed_frame is not None and len(candidates) > 1:
                        attempt_count, _captured_at, frame = max(
                            candidates,
                            # A short enemy spell ping can disappear while the
                            # previous OCR request is still running. Prefer the
                            # buffered frame that actually contains a row of
                            # enemy-red text; only use motion as the tie-breaker.
                            key=lambda item: (
                                enemy_notification_visual_score(item[2]),
                                frame_difference_score(last_processed_frame, item[2]),
                            ),
                        )
                    else:
                        attempt_count, _captured_at, frame = candidates[-1]
                    last_processed_frame = frame

                    # Keep the native ROI resolution. The previous forced
                    # 360x180 / quality-72 thumbnail made confirmation text
                    # visibly blurrier than the captured Discord pixels.
                    self.frame_observed.emit(encode_monitor_image(frame))
                    if capture_looks_blank(frame):
                        blank_count += 1
                        raw = "（抓取画面接近全黑/纯色，未执行 OCR）"
                        self.ocr_observed.emit({
                            "detected_at": datetime.now().strftime("%H:%M:%S"),
                            "attempt_count": attempt_count,
                            "scan_count": scan_count,
                            "raw": raw,
                            "changed": raw != last_raw,
                        })
                        last_raw = raw
                        self.status_changed.emit(
                            f"连续 {blank_count} 次抓取接近全黑/纯色；请改用窗口化或无边框全屏，必要时关闭硬件加速"
                        )
                        self.msleep(max(500, self.interval_ms))
                        continue
                    blank_count = 0
                    frame.save(frame_path, format="PNG")
                    payload = PADDLE_CLIENT.request_region_fast(str(frame_path), self.language)
                    scan_count += 1
                    raw = str(payload.get("raw") or "（未读到文字）")
                    raw_changed = raw != last_raw
                    self.ocr_observed.emit({
                        "detected_at": datetime.now().strftime("%H:%M:%S"),
                        "attempt_count": attempt_count,
                        "scan_count": scan_count,
                        "raw": raw,
                        "changed": raw_changed,
                    })
                    last_raw = raw
                    kda_count = len(re.findall(
                        r"(?<!\d)\d{1,2}\s*[/／]\s*\d{1,2}\s*[/／]\s*\d{1,2}(?!\d)",
                        raw,
                    ))
                    if kda_count >= 3:
                        # The scoreboard overlay is roster evidence, not a
                        # summoner-spell notification. Suppress events here as
                        # an immediate guard while the outer Discord state
                        # worker switches to the dedicated five-row recognizer.
                        self.status_changed.emit(
                            f"检测到游戏计分板（{kda_count} 行 K/D/A），已暂停本帧技能解析"
                        )
                        continue
                    recognized = [
                        event for event in payload.get("events", [])
                        if event.get("spell") in SPELL_DATA
                    ]
                    notification_score = enemy_notification_visual_score(frame)
                    needs_ai = (
                        (
                            raw not in {"", "（未读到文字）"}
                            or notification_score >= 0.70
                        )
                        and (
                            not recognized
                            or any(
                                not event.get("english")
                                or float(event.get("hero_score", 0.0)) < 0.70
                                for event in recognized
                            )
                        )
                    )
                    now_for_ai = time.monotonic()
                    evidence_jpeg = b""
                    if recognized:
                        evidence_buffer = io.BytesIO()
                        frame.save(evidence_buffer, format="JPEG", quality=88)
                        evidence_jpeg = evidence_buffer.getvalue()
                    if (
                        needs_ai
                        and (raw_changed or notification_score >= 0.70)
                        and now_for_ai - last_ai_request >= 10.0
                    ):
                        if not evidence_jpeg:
                            evidence_buffer = io.BytesIO()
                            frame.save(evidence_buffer, format="JPEG", quality=88)
                            evidence_jpeg = evidence_buffer.getvalue()
                        self.ai_fallback_requested.emit({
                            "image": evidence_jpeg,
                            "events": [dict(event) for event in recognized],
                            "raw": raw,
                        })
                        last_ai_request = now_for_ai
                    current_keys = set()
                    review_evidence_jpeg = b""
                    for event in recognized:
                        if event.get("english"):
                            identity = event["english"]
                        else:
                            try:
                                line_bucket = int(float(event.get("line_y", 0)) // 24)
                            except (TypeError, ValueError):
                                line_bucket = 0
                            identity = f"unknown:{line_bucket}"
                        key = (identity, event["spell"])
                        current_keys.add(key)
                        event = dict(event)
                        spell_confidence = event.get("spell_score", event.get("score", 0.0))
                        hero_confidence = event.get("hero_score", event.get("score", 0.0))
                        event["confidence"] = (
                            min(hero_confidence, spell_confidence)
                            if event.get("english") else spell_confidence
                        )
                        required_observations = live_event_required_observations(
                            event,
                            self.known_enemy_hero_ids,
                        )
                        if required_observations > 1:
                            low_confidence_hits[key] = low_confidence_hits.get(key, 0) + 1
                            low_confidence_misses[key] = 0
                            if low_confidence_hits[key] < required_observations:
                                # A single fuzzy OCR frame is evidence for a
                                # retry, not permission to add a new hero or
                                # start a timer. Real notifications normally
                                # survive long enough for the next OCR pass.
                                continue
                        else:
                            low_confidence_hits.pop(key, None)
                            low_confidence_misses.pop(key, None)
                        if key in active_misses:
                            active_misses[key] = 0
                            continue
                        now = time.monotonic()
                        if now - last_emitted.get(key, -10_000.0) < 6.0:
                            active_misses[key] = 0
                            continue
                        event["detected_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        # OCR and the local AI use the untouched native frame.
                        # Only the user-facing confirmation image is enlarged
                        # and mildly sharpened so the small text stays legible.
                        if not review_evidence_jpeg:
                            review_evidence_jpeg = encode_monitor_image(
                                frame,
                                review_evidence=True,
                            )
                        event["evidence_jpeg"] = review_evidence_jpeg
                        self.event_detected.emit(event)
                        active_misses[key] = 0
                        last_emitted[key] = now

                    for key in list(active_misses):
                        if key in current_keys:
                            continue
                        active_misses[key] += 1
                        if active_misses[key] >= 2:
                            del active_misses[key]
                    for key in list(low_confidence_hits):
                        if key in current_keys:
                            continue
                        low_confidence_misses[key] = low_confidence_misses.get(key, 0) + 1
                        if low_confidence_misses[key] >= 2:
                            del low_confidence_hits[key]
                            del low_confidence_misses[key]
                    self.status_changed.emit(
                        f"实时监控中：高频抓帧 {capture_state['count']} 次 / OCR {scan_count} 次，"
                        f"本帧识别 {len(recognized)} 条技能标记"
                    )
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
        finally:
            capture_stop.set()
            if producer.is_alive():
                producer.join(timeout=2.0)


class Worker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        path: str,
        language: str = "zh-Hans",
        *,
        allow_local_ai: bool = True,
        confirmed_loading: bool = False,
        enemy_side_override: str | None = None,
        coordinate_profile: str | None = None,
    ):
        super().__init__()
        self.path = path
        self.language = language
        self.allow_local_ai = allow_local_ai
        self.confirmed_loading = confirmed_loading
        self.enemy_side_override = enemy_side_override
        self.coordinate_profile = coordinate_profile

    def run(self):
        try:
            self.succeeded.emit(recognize_loading_hybrid(
                self.path,
                self.language,
                allow_local_ai=self.allow_local_ai,
                confirmed_loading=self.confirmed_loading,
                enemy_side_override=self.enemy_side_override,
                coordinate_profile=self.coordinate_profile,
            ))
        except Exception as exc:
            self.failed.emit(str(exc))


class OCRWarmupWorker(QThread):
    """在 GUI 后台真正加载 PP-OCRv5 Mobile，而不只启动空后端进程。"""

    def __init__(self, language: str = "zh-Hans"):
        super().__init__()
        self.language = language

    def run(self):
        try:
            PADDLE_CLIENT.request("", "warmup", self.language)
        except Exception:
            # 缺少环境时由用户实际启动识别时显示原有错误，不打断 GUI 启动。
            pass


class ScoreboardWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        path: str,
        language: str = "zh-Hans",
        enemy_side: str = "right",
        *,
        allow_local_ai: bool = True,
    ):
        super().__init__()
        self.path = path
        self.language = language
        self.enemy_side = enemy_side
        self.allow_local_ai = allow_local_ai

    def run(self):
        try:
            self.succeeded.emit(
                recognize_scoreboard_hybrid(
                    self.path,
                    self.language,
                    self.enemy_side,
                    allow_local_ai=self.allow_local_ai,
                )
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class SpellWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, path: str, language: str = "zh-Hans"):
        super().__init__()
        self.path = path
        self.language = language

    def run(self):
        try:
            self.succeeded.emit(recognize_summoner_spells(self.path, self.language))
        except Exception as exc:
            self.failed.emit(str(exc))


class ChatAIWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    availability_failed = Signal(object)

    def __init__(self, request: dict):
        super().__init__()
        self.request = dict(request)

    def run(self):
        image = None
        try:
            image = Image.open(io.BytesIO(self.request["image"])).convert("RGB")
            candidate = LOCAL_AI_CLIENT.analyze_chat_image(image)
            self.succeeded.emit({"candidate": candidate, "base": self.request})
        except Exception as exc:
            debug_suffix = ""
            if image is not None:
                try:
                    debug_dir = save_debug_bundle(
                        image,
                        {
                            "screen_type": "chat_roi",
                            "events": list(self.request.get("events") or []),
                            "raw": self.request.get("raw", ""),
                        },
                        {"error": f"{type(exc).__name__}: {exc}"},
                        {"screen_type": "chat_roi", "merged_event": None},
                    )
                    debug_suffix = f"；调试：{debug_dir}"
                except OSError:
                    pass
            if (
                isinstance(exc, LocalAIError)
                and exc.status in {
                    "disabled",
                    "endpoint_unreachable",
                    "model_missing",
                }
            ):
                self.availability_failed.emit({
                    "status": exc.status,
                    "message": str(exc),
                    "detail": exc.detail,
                    "debug_suffix": debug_suffix,
                })
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}{debug_suffix}")


class VideoSpellWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, video_path: str, language: str = "zh-Hans"):
        super().__init__()
        self.video_path = video_path
        self.language = language

    def run(self):
        backend_python = ROOT / ".ocr_env" / "Scripts" / "python.exe"
        if not backend_python.exists():
            self.failed.emit("尚未安装视频识别环境。请先双击“安装视频识别环境.bat”。")
            return
        command = [
            str(backend_python), str(ROOT / "paddle_video_backend.py"), self.video_path,
            "--lang", paddle_ocr_language(self.language),
            "--hero-lang", self.language,
        ]
        try:
            completed = subprocess.run(command, capture_output=True, timeout=3600)
            output = completed.stdout.decode("utf-8", errors="replace").strip().splitlines()
            if not output:
                raise RuntimeError(completed.stderr.decode("utf-8", errors="replace") or "视频后端没有返回结果")
            payload = json.loads(output[-1])
            if completed.returncode != 0 or payload.get("error"):
                raise RuntimeError(payload.get("error") or "视频识别失败")
            self.succeeded.emit(payload)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_path = ""
        self.original = QPixmap()
        self.annotated = QPixmap()
        self.worker = None
        self.live_worker = None
        self.chat_ai_worker = None
        self.chat_ai_unavailable_for_monitor = None
        self.ocr_warmup_worker = None
        self.region_selector = None
        self.monitor_box = None
        # The restored local UI can provide frames from a Discord window even
        # when the normal desktop crop is not the correct capture source.
        self.monitor_capture_provider = None
        self.capture_temp_dir = tempfile.TemporaryDirectory(prefix="wildrift_roster_")
        self.selector_panel_was_visible = False
        self.selector_main_state = Qt.WindowNoState
        self.results = []
        self.roster_results = []
        self.last_hybrid_result = {}
        self.has_current_roster = False
        self.cooldown_panel = CooldownPanel()
        self.cooldown_panel.loading_capture_requested.connect(
            self.capture_roster_from_screen
        )
        self.cooldown_panel.scoreboard_capture_requested.connect(
            self.capture_scoreboard_from_panel
        )
        self.setWindowTitle("英雄名称识别器")
        self.resize(1180, 820)

        self.preview = QLabel("请在下方选择语言，然后使用“截图识别阵容”或“截图识别计分板”")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(180)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setStyleSheet("border: 2px dashed #52607a; border-radius: 12px; color: #aeb9cf;")
        self.preview.setAcceptDrops(False)

        self.open_button = QPushButton("选择图片")
        self.open_button.clicked.connect(self.choose_image)
        self.run_button = QPushButton("开始识别")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.start_recognition)
        self.scoreboard_button = QPushButton("识别游戏计分板")
        self.scoreboard_button.setEnabled(False)
        self.scoreboard_button.clicked.connect(self.start_scoreboard_recognition)
        self.spell_button = QPushButton("识别召唤师技能")
        self.spell_button.setEnabled(False)
        self.spell_button.clicked.connect(self.start_spell_recognition)
        self.video_button = QPushButton("识别视频")
        self.video_button.clicked.connect(self.choose_video)
        self.save_button = QPushButton("保存标注图")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_annotated)
        self.learn_button = QPushButton("纠正 / 学习")
        self.learn_button.setEnabled(False)
        self.learn_button.clicked.connect(self.learn_selected)
        self.panel_button = QPushButton("打开实时 CD 面板")
        self.panel_button.clicked.connect(self.open_cooldown_panel)
        self.capture_roster_button = QPushButton("截图识别阵容")
        self.capture_roster_button.clicked.connect(self.capture_roster_from_screen)
        self.capture_scoreboard_button = QPushButton("截图识别计分板")
        self.capture_scoreboard_button.clicked.connect(self.capture_scoreboard_from_screen)
        self.language_combo = QComboBox()
        for key, config in OCR_LANGUAGES.items():
            self.language_combo.addItem(config["label"], key)
        saved_language = str(load_app_config().get("recognition_language") or "zh-Hans")
        saved_index = self.language_combo.findData(saved_language)
        self.language_combo.setCurrentIndex(saved_index if saved_index >= 0 else 0)
        self.language_combo.setToolTip("选择当前比赛画面使用的文字语言")
        self.language_combo.currentIndexChanged.connect(self.on_language_changed)
        self.cooldown_panel.set_display_language(
            str(self.language_combo.currentData() or "zh-Hans")
        )
        self.scoreboard_side_combo = QComboBox()
        self.scoreboard_side_combo.addItem("计分板敌方：右侧", "right")
        self.scoreboard_side_combo.addItem("计分板敌方：左侧", "left")
        self.scoreboard_side_combo.currentIndexChanged.connect(
            self.on_scoreboard_side_changed
        )
        self.status = QLabel("就绪")

        self.select_region_button = QPushButton("选择监控范围")
        self.select_region_button.clicked.connect(self.choose_monitor_region)
        self.start_monitor_button = QPushButton("开始监控技能")
        self.start_monitor_button.setEnabled(False)
        self.start_monitor_button.clicked.connect(self.start_live_monitor)
        self.stop_monitor_button = QPushButton("停止监控")
        self.stop_monitor_button.setEnabled(False)
        self.stop_monitor_button.clicked.connect(self.stop_live_monitor)
        self.monitor_status = QLabel("实时监控：尚未选择范围")
        self.ocr_output = QPlainTextEdit()
        self.ocr_output.setReadOnly(True)
        self.ocr_output.setMinimumHeight(80)
        self.ocr_output.setMaximumHeight(115)
        self.ocr_output.setPlaceholderText("开始监控后，这里会显示每次 OCR 读取到的原文…")
        self.ocr_output.document().setMaximumBlockCount(250)
        self.monitor_preview = QLabel("当前监控画面预览")
        self.monitor_preview.setAlignment(Qt.AlignCenter)
        self.monitor_preview.setFixedWidth(230)
        self.monitor_preview.setMinimumHeight(80)
        self.monitor_preview.setMaximumHeight(115)
        self.monitor_preview.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.monitor_preview.setStyleSheet("border: 1px solid #31405a; border-radius: 6px; color: #7f8ca3;")
        self.last_ocr_text = QLabel("最近一次读到的文字：暂无")
        self.last_ocr_text.setWordWrap(True)
        self.last_ocr_text.setStyleSheet("color: #facc15; font-weight: 600;")

        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.learn_button)
        buttons.addWidget(self.panel_button)
        buttons.addStretch()
        buttons.addWidget(self.status)

        monitor_buttons = QHBoxLayout()
        monitor_buttons.addWidget(QLabel("识别语言："))
        monitor_buttons.addWidget(self.language_combo)
        monitor_buttons.addWidget(self.scoreboard_side_combo)
        monitor_buttons.addWidget(self.capture_roster_button)
        monitor_buttons.addWidget(self.capture_scoreboard_button)
        monitor_buttons.addWidget(self.select_region_button)
        monitor_buttons.addWidget(self.start_monitor_button)
        monitor_buttons.addWidget(self.stop_monitor_button)
        monitor_buttons.addWidget(self.monitor_status, 1)
        monitor_buttons.addWidget(QLabel(f"可选日志：{EVENT_LOG_FILE.name}"))

        ocr_header = QHBoxLayout()
        ocr_header.addWidget(QLabel("实时 OCR 原文（每次扫描）"))
        ocr_header.addStretch()
        ocr_header.addWidget(QLabel(f"变化记录：{OCR_LOG_FILE.name}"))

        ocr_body = QHBoxLayout()
        ocr_body.addWidget(self.monitor_preview)
        ocr_text_column = QVBoxLayout()
        ocr_text_column.addWidget(self.last_ocr_text)
        ocr_text_column.addWidget(self.ocr_output)
        ocr_body.addLayout(ocr_text_column, 1)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["位置", "识别结果", "置信度 / 来源", "OCR 原文"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setIconSize(QSize(58, 58))
        self.table.setMinimumHeight(170)
        self.table.cellDoubleClicked.connect(lambda _row, _column: self.learn_selected())

        ocr_host = QWidget()
        ocr_layout = QVBoxLayout(ocr_host)
        ocr_layout.setContentsMargins(0, 0, 0, 0)
        ocr_layout.setSpacing(5)
        ocr_layout.addLayout(ocr_header)
        ocr_layout.addLayout(ocr_body)
        ocr_host.setMinimumHeight(115)

        self.details_splitter = QSplitter(Qt.Vertical)
        self.details_splitter.setChildrenCollapsible(False)
        self.details_splitter.setHandleWidth(7)
        self.details_splitter.addWidget(ocr_host)
        self.details_splitter.addWidget(self.table)
        self.details_splitter.setStretchFactor(0, 1)
        self.details_splitter.setStretchFactor(1, 3)
        self.details_splitter.setSizes([145, 260])

        controls_host = QWidget()
        controls_layout = QVBoxLayout(controls_host)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(6)
        controls_layout.addLayout(buttons)
        controls_layout.addLayout(monitor_buttons)
        controls_layout.addWidget(self.details_splitter, 1)

        self.main_splitter = QSplitter(Qt.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(8)
        self.main_splitter.addWidget(self.preview)
        self.main_splitter.addWidget(controls_host)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 4)
        self.main_splitter.setSizes([360, 430])

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(self.main_splitter)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.setAcceptDrops(True)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #111827; color: #e7ecf6; font-size: 14px; }
            QPushButton { background: #2563eb; border: 0; border-radius: 7px; padding: 9px 18px; font-weight: 600; }
            QPushButton:hover { background: #3b82f6; }
            QPushButton:disabled { background: #334155; color: #78869d; }
            QTableWidget { background: #182235; alternate-background-color: #1d2940; gridline-color: #31405a; border: 1px solid #31405a; }
            QPlainTextEdit { background: #0b1220; color: #a7f3d0; border: 1px solid #31405a; border-radius: 6px; padding: 6px; font-family: Consolas, "Microsoft YaHei"; }
            QHeaderView::section { background: #22304a; color: #dce5f5; padding: 7px; border: 0; }
            QSplitter::handle { background: #2a3a57; border-radius: 3px; margin: 1px; }
            QSplitter::handle:hover { background: #3b82f6; }
        """)
        # 后台真正加载 PP-OCRv5 Mobile，用户选择截图时通常已经就绪。
        self._start_ocr_warmup()

    def _start_ocr_warmup(self):
        if self.ocr_warmup_worker is not None and self.ocr_warmup_worker.isRunning():
            return
        self.ocr_warmup_worker = OCRWarmupWorker(self.recognition_language)
        self.ocr_warmup_worker.finished.connect(
            lambda: setattr(self, "ocr_warmup_worker", None)
        )
        self.ocr_warmup_worker.start()

    @property
    def recognition_language(self) -> str:
        return str(self.language_combo.currentData() or "zh-Hans")

    @property
    def scoreboard_enemy_side(self) -> str:
        return str(self.scoreboard_side_combo.currentData() or "right")

    def on_scoreboard_side_changed(self, _index: int) -> None:
        self.cooldown_panel.set_scoreboard_enemy_side(self.scoreboard_enemy_side)

    def capture_scoreboard_from_panel(self, side: str) -> None:
        index = self.scoreboard_side_combo.findData("left" if side == "left" else "right")
        if index >= 0:
            self.scoreboard_side_combo.setCurrentIndex(index)
        self.capture_scoreboard_from_screen()

    def set_capture_actions_enabled(self, enabled: bool) -> None:
        """同步主窗口与置顶 CD 面板的截图入口。"""
        self.capture_roster_button.setEnabled(enabled)
        self.capture_scoreboard_button.setEnabled(enabled)
        self.scoreboard_side_combo.setEnabled(enabled)
        self.cooldown_panel.set_capture_controls_enabled(enabled)

    def _restore_cooldown_panel_after_capture(self) -> None:
        was_visible = self.selector_panel_was_visible
        self.selector_panel_was_visible = False
        if was_visible:
            self.cooldown_panel.show_panel()

    def on_language_changed(self, _index: int):
        label = OCR_LANGUAGES[self.recognition_language]["label"]
        self.cooldown_panel.set_display_language(self.recognition_language)
        for result in self.results:
            hero = hero_by_id(str(result.english or ""))
            if hero:
                result.chinese = hero_display_name(hero, self.recognition_language)
        for item in self.roster_results:
            hero = hero_by_id(str(item.get("english") or ""))
            if hero:
                item["chinese"] = hero_display_name(hero, self.recognition_language)
        for lane_data in self.last_hybrid_result.get("lanes", {}).values():
            hero = hero_by_id(str(lane_data.get("hero_english") or ""))
            if hero:
                lane_data["hero"] = hero_display_name(hero, self.recognition_language)
        if self.last_hybrid_result:
            self.last_hybrid_result["hero_language"] = self.recognition_language
        for row, result in enumerate(self.results):
            if row >= self.table.rowCount():
                break
            name = (
                f"{result.chinese}  ({english_display_name(result.english)})"
                if result.english else result.chinese
            )
            item = self.table.item(row, 1)
            if item is not None:
                item.setText(name)
        if self.results and not self.original.isNull():
            self.annotated = self.draw_annotations(self.results)
            self.show_pixmap(self.annotated)
        save_app_config(recognition_language=self.recognition_language)
        self.status.setText(f"识别语言已切换为：{label}")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and event.mimeData().urls()[0].toLocalFile().lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.load_image(event.mimeData().urls()[0].toLocalFile())

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择载入界面截图", "", "图片 (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.load_image(path)

    def capture_roster_from_screen(self):
        if self.live_worker is not None and self.live_worker.isRunning():
            QMessageBox.information(self, "正在监控", "请先停止实时监控，再截取新的加载阵容。")
            return
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "正在识别", "请等待当前识别完成。")
            return
        self.set_capture_actions_enabled(False)
        self.selector_panel_was_visible = self.cooldown_panel.isVisible()
        self.selector_main_state = self.windowState()
        self.cooldown_panel.hide()
        self.region_selector = MultiScreenRegionSelector(
            "拖拽框住完整加载界面（包含十张英雄卡片）；松开后自动识别，按 Esc 取消"
        )
        self.region_selector.selected.connect(self.on_roster_capture_selected)
        self.region_selector.cancelled.connect(self.on_roster_capture_cancelled)
        self.hide()
        self.region_selector.show()

    def on_roster_capture_selected(self, box):
        capture_box = tuple(box)
        # 等选区遮罩窗口完全消失后再截图，避免把绿色选框截进画面。
        QTimer.singleShot(140, lambda selected=capture_box: self._capture_roster_box(selected))

    def _capture_roster_box(self, box: tuple[int, int, int, int]):
        self.region_selector = None
        x, y, width, height = box
        try:
            frame = ImageGrab.grab(
                bbox=(x, y, x + width, y + height),
                all_screens=True,
            ).convert("RGB")
            if capture_looks_blank(frame):
                raise RuntimeError(
                    "截到的画面接近全黑或纯色。请把直播切换为窗口化/无边框全屏；仍然黑屏时关闭浏览器或播放器硬件加速。"
                )
            capture_path = Path(self.capture_temp_dir.name) / "roster_capture.png"
            frame.save(capture_path, format="PNG")
        except Exception as exc:
            self.set_capture_actions_enabled(True)
            self._restore_after_roster_selector()
            self._restore_cooldown_panel_after_capture()
            QMessageBox.critical(self, "截图失败", str(exc))
            return

        self._restore_after_roster_selector()
        self.load_image(str(capture_path))
        self.start_recognition()

    def on_roster_capture_cancelled(self):
        self.region_selector = None
        self.set_capture_actions_enabled(True)
        self._restore_after_roster_selector()
        self._restore_cooldown_panel_after_capture()

    def capture_scoreboard_from_screen(self):
        if self.live_worker is not None and self.live_worker.isRunning():
            QMessageBox.information(self, "正在监控", "请先停止实时监控，再截取游戏计分板。")
            return
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "正在识别", "请等待当前识别完成。")
            return
        self.set_capture_actions_enabled(False)
        self.selector_panel_was_visible = self.cooldown_panel.isVisible()
        self.selector_main_state = self.windowState()
        self.cooldown_panel.hide()
        side_label = "左侧" if self.scoreboard_enemy_side == "left" else "右侧"
        self.region_selector = MultiScreenRegionSelector(
            f"拖拽框住完整游戏计分板（必须包含{side_label}敌方五行）；松开后自动识别，按 Esc 取消"
        )
        self.region_selector.selected.connect(self.on_scoreboard_capture_selected)
        self.region_selector.cancelled.connect(self.on_roster_capture_cancelled)
        self.hide()
        self.region_selector.show()

    def on_scoreboard_capture_selected(self, box):
        capture_box = tuple(box)
        QTimer.singleShot(140, lambda selected=capture_box: self._capture_scoreboard_box(selected))

    def _capture_scoreboard_box(self, box: tuple[int, int, int, int]):
        self.region_selector = None
        x, y, width, height = box
        try:
            frame = ImageGrab.grab(
                bbox=(x, y, x + width, y + height),
                all_screens=True,
            ).convert("RGB")
            if capture_looks_blank(frame):
                raise RuntimeError(
                    "截到的画面接近全黑或纯色。请把直播切换为窗口化/无边框全屏，"
                    "或关闭浏览器/播放器硬件加速。"
                )
            capture_path = Path(self.capture_temp_dir.name) / "scoreboard_capture.png"
            frame.save(capture_path, format="PNG")
        except Exception as exc:
            self.set_capture_actions_enabled(True)
            self._restore_after_roster_selector()
            self._restore_cooldown_panel_after_capture()
            QMessageBox.critical(self, "截图失败", str(exc))
            return
        self._restore_after_roster_selector()
        self.load_image(str(capture_path))
        self.start_scoreboard_recognition()

    def _restore_after_roster_selector(self):
        self.setWindowState(self.selector_main_state)
        self.show()
        self.raise_()
        self.activateWindow()

    def open_cooldown_panel(self):
        self.cooldown_panel.show_panel()

    def choose_monitor_region(self):
        if self.live_worker is not None and self.live_worker.isRunning():
            QMessageBox.information(self, "正在监控", "请先停止当前监控，再重新选择范围。")
            return
        self.region_selector = MultiScreenRegionSelector(
            "拖拽框住左侧召唤师技能提示区；按 Esc 取消"
        )
        self.region_selector.selected.connect(self.on_monitor_region_selected)
        self.region_selector.cancelled.connect(self.on_monitor_region_cancelled)
        self.hide()
        self.region_selector.show()

    def on_monitor_region_selected(self, box):
        self.monitor_box = tuple(box)
        x, y, width, height = self.monitor_box
        self.monitor_status.setText(f"监控范围：({x}, {y})  {width}×{height}")
        self.start_monitor_button.setEnabled(True)
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def on_monitor_region_cancelled(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _prepare_recognition_worker(self, worker, kind: str) -> None:
        """Allow frontends to attach request context before a worker can emit."""

    def start_live_monitor(self):
        if not self.monitor_box:
            QMessageBox.information(self, "尚未选择范围", "请先点击“选择监控范围”，框住左侧技能提示区域。")
            return
        if not PADDLE_CLIENT.start():
            QMessageBox.information(
                self,
                "缺少识别环境",
                "请先运行“安装视频识别环境.bat”，安装 PaddleOCR。",
            )
            return
        self.table.setRowCount(0)
        self.results = []
        self.open_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.scoreboard_button.setEnabled(False)
        self.spell_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.learn_button.setEnabled(False)
        self.capture_roster_button.setEnabled(False)
        self.capture_scoreboard_button.setEnabled(False)
        self.language_combo.setEnabled(False)
        self.select_region_button.setEnabled(False)
        self.start_monitor_button.setEnabled(False)
        self.stop_monitor_button.setEnabled(True)
        self.status.setText("正在实时监控全部召唤师技能标记…")
        self.monitor_status.setText("实时监控启动中，首次识别会稍慢…")
        self.ocr_output.clear()
        self.ocr_output.appendPlainText("监控已启动，等待第一轮 OCR…")
        self.last_ocr_text.setText("最近一次读到的文字：暂无")
        self.monitor_preview.setPixmap(QPixmap())
        self.monitor_preview.setText("等待第一张监控画面…")
        # 每次重新开始监控时允许重新探测一次；如果服务或模型仍不可用，
        # 首次失败后本轮监控不再反复创建 AI 线程或刷相同错误。
        self.chat_ai_unavailable_for_monitor = None
        if not self.has_current_roster and not self.cooldown_panel.dynamic_mode:
            self.cooldown_panel.start_dynamic_mode(clear=True)
        self.cooldown_panel.show_panel()
        self.live_worker = LiveMonitorWorker(
            self.monitor_box,
            language=self.recognition_language,
            capture_provider=self.monitor_capture_provider,
            known_enemy_hero_ids=tuple(
                str(hero.get("english") or "")
                for hero in self.cooldown_panel.enemy_roster
                if hero.get("english")
            ),
        )
        self.live_worker.event_detected.connect(self.on_live_spell_event)
        self.live_worker.frame_observed.connect(self.on_live_frame_observed)
        self.live_worker.ocr_observed.connect(self.on_live_ocr_observed)
        self.live_worker.ai_fallback_requested.connect(self.on_chat_ai_fallback_requested)
        self.live_worker.status_changed.connect(self.monitor_status.setText)
        self.live_worker.failed.connect(self.on_live_monitor_error)
        self.live_worker.finished.connect(self.on_live_monitor_finished)
        self._prepare_recognition_worker(self.live_worker, "live")
        self.live_worker.start()

    def on_chat_ai_fallback_requested(self, request: dict):
        if self.chat_ai_unavailable_for_monitor is not None:
            return
        if self.chat_ai_worker is not None and self.chat_ai_worker.isRunning():
            return
        self.chat_ai_worker = ChatAIWorker(request)
        self.chat_ai_worker.succeeded.connect(self.on_chat_ai_candidate)
        self.chat_ai_worker.availability_failed.connect(self.on_chat_ai_unavailable)
        self.chat_ai_worker.failed.connect(
            lambda message: self.ocr_output.appendPlainText(f"[本地AI候选失败] {message}")
        )
        self.chat_ai_worker.finished.connect(lambda: setattr(self, "chat_ai_worker", None))
        self._prepare_recognition_worker(self.chat_ai_worker, "chat_ai")
        self.chat_ai_worker.start()

    def on_chat_ai_unavailable(self, payload: dict):
        if self.chat_ai_unavailable_for_monitor is not None:
            return
        self.chat_ai_unavailable_for_monitor = dict(payload)
        message = str(payload.get("message") or "本地视觉 AI 当前不可用")
        debug_suffix = str(payload.get("debug_suffix") or "")
        self.ocr_output.appendPlainText(
            f"[本地AI已暂停] {message}。本轮监控不再重试；处理后停止并重新开始监控即可重试"
            f"{debug_suffix}"
        )

    def on_chat_ai_candidate(self, payload: dict):
        candidate = payload.get("candidate", {})
        base = payload.get("base", {})
        base_events = list(base.get("events") or [])
        jg = self.last_hybrid_result.get("lanes", {}).get("JG", {})
        event = merge_chat_ai_candidate(
            base_events,
            candidate,
            known_jg_hero_id=str(jg.get("hero_english") or ""),
            known_enemy_hero_ids=tuple(
                self.cooldown_panel.tracker.roster.keys()
            ),
            language=self.recognition_language,
        )
        debug_dir = None
        try:
            image = Image.open(io.BytesIO(base["image"])).convert("RGB")
            debug_dir = save_debug_bundle(
                image,
                {"screen_type": "chat_roi", "events": base_events, "raw": base.get("raw", "")},
                candidate,
                {"screen_type": "chat_roi", "merged_event": event},
            )
        except (OSError, KeyError, ValueError):
            pass
        if event is None:
            suffix = f"；调试：{debug_dir}" if debug_dir else ""
            self.ocr_output.appendPlainText(f"[本地AI候选未应用]{suffix}")
            return
        event.update({
            "raw": base.get("raw", ""),
            "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "debug_dir": debug_dir,
        })
        # 只有纯合并函数产出的最终事件才进入现有业务入口；AI 客户端本身
        # 始终只返回候选，不持有 GUI 或计时器引用。
        self.on_live_spell_event(event)

    def stop_live_monitor(self):
        if self.live_worker is not None and self.live_worker.isRunning():
            self.live_worker.requestInterruption()
            self.stop_monitor_button.setEnabled(False)
            self.monitor_status.setText("正在停止监控，等待当前帧识别完成…")

    def on_live_spell_event(self, event: dict):
        event = dict(event)
        english = str(event.get("english") or "")
        dynamic_mode = self.cooldown_panel.dynamic_mode
        if dynamic_english_event_needs_review(
            event,
            language=self.recognition_language,
            dynamic_mode=dynamic_mode,
            hero_already_known=(
                self.cooldown_panel.tracker.contains(english)
                if dynamic_mode and english else False
            ),
        ):
            event["suggested_english"] = english
            event["suggested_hero"] = str(event.get("hero") or english)
            event["english"] = ""
            event["hero"] = "未确定英雄"
        panel_started = self.cooldown_panel.handle_event(event)
        needs_review = spell_event_needs_manual_review(event)
        # The CSV and result table are enemy-event records, not a dump of every
        # OCR substring.  Previously an ally hero rejected by the CD panel was
        # still appended here, which made it look as if their Flash had been
        # counted.  Keep only an actual timer start or an unresolved red enemy
        # notification that legitimately needs confirmation.
        if not panel_started and not needs_review:
            if event.get("enemy_red") is False:
                self.status.setText(
                    f"已忽略队友提示：{event.get('hero', '未确定英雄')}—{event.get('spell', '未知技能')}"
                )
            return False
        row = self.table.rowCount()
        self.table.insertRow(row)
        confidence = event.get("confidence", 0.0)
        spell = event.get("spell", "未知技能")
        source = str(event.get("source") or "paddleocr")
        values = (
            event.get("detected_at", ""),
            f"{event.get('hero', '未确定英雄')} — {spell}",
            f"{confidence * 100:.0f}% / {source}",
            event.get("raw", ""),
        )
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, column, item)
        self.table.scrollToBottom()
        if needs_review:
            action = "技能已读到，但英雄名未识别（请保留技能左侧红字）"
        else:
            action = "面板倒计时已开始"
        self.status.setText(f"{action}：{event.get('hero', '未确定英雄')}—{spell}")
        self.append_event_log(event)
        return panel_started

    def on_live_ocr_observed(self, observation: dict):
        raw = str(observation.get("raw") or "（未读到文字）")
        display = raw.replace("\r", " ").replace("\n", " ↵ ")
        attempt = observation.get("attempt_count", observation.get("scan_count", 0))
        changed = bool(observation.get("changed"))
        marker = "新" if changed else "同"
        self.ocr_output.appendPlainText(
            f"[{observation.get('detected_at', '')}] #{attempt} [{marker}] {display}"
        )
        if display not in {
            "（未读到文字）",
            "（抓取画面接近全黑/纯色，未执行 OCR）",
        }:
            self.last_ocr_text.setText(f"最近一次读到的文字：{display}")
        scroll = self.ocr_output.verticalScrollBar()
        scroll.setValue(scroll.maximum())
        if changed:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with OCR_LOG_FILE.open("a", encoding="utf-8") as stream:
                stream.write(f"[{timestamp}] #{attempt} {display}\n")

    def on_live_frame_observed(self, image_data: bytes):
        pixmap = QPixmap()
        if not pixmap.loadFromData(image_data, "JPEG"):
            return
        self.monitor_preview.setText("")
        self.monitor_preview.setPixmap(
            pixmap.scaled(
                self.monitor_preview.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )

    def append_event_log(self, event: dict):
        is_new = not EVENT_LOG_FILE.exists() or EVENT_LOG_FILE.stat().st_size == 0
        with EVENT_LOG_FILE.open("a", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            if is_new:
                writer.writerow(["检测时间", "英雄", "英文名", "技能", "置信度", "OCR 原文"])
            writer.writerow([
                event.get("detected_at", ""),
                event.get("hero", ""),
                event.get("english", ""),
                event.get("spell", ""),
                f"{event.get('confidence', 0.0):.4f}",
                event.get("raw", ""),
            ])

    def on_live_monitor_error(self, message: str):
        self.monitor_status.setText("实时监控失败")
        QMessageBox.critical(self, "实时监控失败", message)

    def on_live_monitor_finished(self):
        self.live_worker = None
        self.open_button.setEnabled(True)
        self.run_button.setEnabled(bool(self.image_path))
        self.scoreboard_button.setEnabled(bool(self.image_path))
        self.spell_button.setEnabled(bool(self.image_path))
        self.video_button.setEnabled(True)
        self.save_button.setEnabled(not self.annotated.isNull())
        self.learn_button.setEnabled(bool(self.results))
        self.select_region_button.setEnabled(True)
        self.capture_roster_button.setEnabled(True)
        self.capture_scoreboard_button.setEnabled(True)
        self.language_combo.setEnabled(True)
        self.start_monitor_button.setEnabled(bool(self.monitor_box))
        self.stop_monitor_button.setEnabled(False)
        self.monitor_status.setText("实时监控已停止")

    def choose_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择对战视频", "", "视频 (*.mp4 *.mkv *.avi *.mov *.webm)")
        if not path:
            return
        backend_python = ROOT / ".ocr_env" / "Scripts" / "python.exe"
        if not backend_python.exists():
            QMessageBox.information(
                self,
                "需要安装视频识别环境",
                "请先双击程序目录中的“安装视频识别环境.bat”，安装 OpenCV 与 PaddleOCR。",
            )
            return
        self.open_button.setEnabled(False)
        self.capture_roster_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.spell_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.learn_button.setEnabled(False)
        self.status.setText("正在进行多帧 OCR 与投票…")
        # 视频后端会自行加载模型，先释放常驻单图模型，避免双份模型争抢 CPU/内存。
        PADDLE_CLIENT.close()
        self.worker = VideoSpellWorker(path, self.recognition_language)
        self.worker.succeeded.connect(self.on_video_results)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self.on_video_worker_finished)
        self.worker.start()

    def on_video_worker_finished(self):
        self.open_button.setEnabled(True)
        self.capture_roster_button.setEnabled(True)
        self._start_ocr_warmup()

    def on_video_results(self, payload: dict):
        events = payload.get("events", [])
        self.results = []
        self.table.setRowCount(max(1, len(events)))
        if events:
            for row, event in enumerate(events):
                values = (
                    f"视频帧 {event.get('frame_index', '?')}",
                    f"{event['hero']} — {event['spell']}",
                    f"{event['votes']}/{event['frames']} ({event['confidence'] * 100:.0f}%)",
                    "多帧投票",
                )
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row, col, item)
            self.status.setText(f"视频识别完成：检测到 {len(events)} 条技能标记")
        else:
            for col, value in enumerate(("视频", "未检测到", "0%", "没有形成有效投票")):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(0, col, item)
            self.status.setText("视频中未检测到召唤师技能标记")
        self.run_button.setEnabled(bool(self.image_path))
        self.spell_button.setEnabled(bool(self.image_path))
        self.video_button.setEnabled(True)

    def load_image(self, path: str):
        pixmap = QPixmap(path)
        if pixmap.isNull():
            QMessageBox.warning(self, "无法打开", "这张图片无法读取。")
            return
        self.image_path = path
        self.original = pixmap
        self.annotated = QPixmap()
        self.run_button.setEnabled(True)
        self.scoreboard_button.setEnabled(True)
        self.spell_button.setEnabled(True)
        self.video_button.setEnabled(True)
        self.save_button.setEnabled(False)
        self.learn_button.setEnabled(False)
        self.results = []
        self.table.setRowCount(0)
        self.status.setText(f"已载入 {pixmap.width()}×{pixmap.height()}")
        self.show_pixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        pixmap = self.annotated if not self.annotated.isNull() else self.original
        if not pixmap.isNull():
            self.show_pixmap(pixmap)

    def show_pixmap(self, pixmap: QPixmap):
        self.preview.setPixmap(pixmap.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def start_recognition(
        self,
        *,
        allow_local_ai: bool = True,
        confirmed_loading: bool = False,
        enemy_side_override: str | None = None,
        coordinate_profile: str | None = None,
        already_normalized: bool = False,
    ):
        if not self.image_path:
            return
        normalized_for_stream = False
        try:
            with Image.open(self.image_path) as source_image:
                source_frame = source_image.convert("RGB")
            normalized_frame = (
                source_frame
                if already_normalized else
                normalize_stream_screenshot(source_frame)
            )
            normalized_for_stream = normalized_frame.size != source_frame.size
            if normalized_for_stream:
                normalized_path = Path(self.capture_temp_dir.name) / "normalized_loading_input.png"
                normalized_frame.save(normalized_path, format="PNG")
                # Recognition boxes and the preview must share the same origin;
                # reload the cropped image rather than merely passing a hidden
                # temporary copy to the worker.
                self.load_image(str(normalized_path))
            preflight = classify_stream_frame(
                normalized_frame,
                language=self.recognition_language,
            )
        except (OSError, ValueError):
            preflight = {}

        self.open_button.setEnabled(False)
        self.capture_roster_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.spell_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.set_capture_actions_enabled(False)
        loading_score = float((preflight.get("scores") or {}).get("loading") or 0.0)
        detected_screen = str(preflight.get("screen_type") or "unknown")
        if (
            not confirmed_loading and
            detected_screen not in {"unknown", "loading"} and
            loading_score < 0.40
        ):
            detected_label = str(preflight.get("screen_label") or "其他画面")
            message = (
                f"这张截图更像{detected_label}，不是完整的十英雄加载界面。"
                "请等待十名英雄分成上下两排、每排五张卡片的加载画面；"
                "若这是游戏计分板，请使用“从游戏计分板识别”。"
            )
            self.on_error(message)
            return
        normalization_note = "；已自动移除 Discord 黑边/参会者区域" if normalized_for_stream else ""
        self.status.setText(f"正在识别上下两排共 10 个位置…{normalization_note}")
        self.worker = Worker(
            self.image_path,
            self.recognition_language,
            allow_local_ai=allow_local_ai,
            confirmed_loading=confirmed_loading,
            enemy_side_override=enemy_side_override,
            coordinate_profile=coordinate_profile,
        )
        self.worker.succeeded.connect(self.on_loading_hybrid_results)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(lambda: self.open_button.setEnabled(True))
        self.worker.finished.connect(lambda: self.capture_roster_button.setEnabled(True))
        self.worker.finished.connect(
            lambda: self.set_capture_actions_enabled(True)
        )
        self._prepare_recognition_worker(self.worker, "loading")
        self.worker.start()

    def start_scoreboard_recognition(self, *, allow_local_ai: bool = True):
        if not self.image_path:
            return
        if self.live_worker is not None and self.live_worker.isRunning():
            QMessageBox.information(self, "正在监控", "请先停止实时监控，再识别游戏计分板。")
            return
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "正在识别", "请等待当前识别完成。")
            return
        self.open_button.setEnabled(False)
        self.capture_roster_button.setEnabled(False)
        self.capture_scoreboard_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.scoreboard_button.setEnabled(False)
        self.spell_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.set_capture_actions_enabled(False)
        side_label = "左侧" if self.scoreboard_enemy_side == "left" else "右侧"
        self.status.setText(f"正在定位计分板{side_label}敌方五行…")
        self.worker = ScoreboardWorker(
            self.image_path,
            self.recognition_language,
            self.scoreboard_enemy_side,
            allow_local_ai=allow_local_ai,
        )
        self.worker.succeeded.connect(self.on_scoreboard_results)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(lambda: self.open_button.setEnabled(True))
        self.worker.finished.connect(lambda: self.capture_roster_button.setEnabled(True))
        self.worker.finished.connect(lambda: self.capture_scoreboard_button.setEnabled(True))
        self.worker.finished.connect(lambda: self.scoreboard_button.setEnabled(bool(self.image_path)))
        self.worker.finished.connect(
            lambda: self.set_capture_actions_enabled(True)
        )
        self._prepare_recognition_worker(self.worker, "scoreboard")
        self.worker.start()

    def on_scoreboard_results(self, payload: dict):
        results = payload.get("results", [])
        self.last_hybrid_result = dict(payload.get("hybrid") or {})
        self.results = results
        self.has_current_roster = True
        self.roster_results = [
            {"slot": result.slot, "chinese": result.chinese, "english": result.english}
            for result in results
        ]
        save_last_roster(results)
        spell_icons: dict[int, list[QPixmap]] = {}
        for slot, boxes in payload.get("spell_boxes", {}).items():
            spell_icons[int(slot)] = [
                self.original.copy(QRect(x1, y1, x2 - x1, y2 - y1))
                for x1, y1, x2, y2 in boxes
            ]
        self.cooldown_panel.set_enemy_roster(self.roster_results, spell_icons)
        self._apply_recognized_spells_to_panel(results)

        self.table.setRowCount(len(results))
        for row, result in enumerate(results):
            name = (
                f"{result.chinese}  ({english_display_name(result.english)})"
                if result.english else result.chinese
            )
            lane_label = result.lane or f"敌方 {row + 1}"
            values = (
                lane_label,
                name,
                f"{result.confidence * 100:.0f}% / {result.source}",
                result.raw,
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    x1, y1, x2, y2 = result.portrait_box
                    item.setIcon(QIcon(self.original.copy(QRect(x1, y1, x2 - x1, y2 - y1))))
                if col != 1:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
            self.table.setRowHeight(row, 64)
        self.annotated = self.draw_annotations(results)
        self.show_pixmap(self.annotated)
        recognized = sum(bool(result.english) for result in results)
        source = self.last_hybrid_result.get("recognition_source", "paddleocr_opencv")
        source += _local_ai_status_suffix(self.last_hybrid_result)
        self.status.setText(f"计分板识别完成：敌方 {recognized}/5（{source}）")
        self.status.setToolTip(str(self.last_hybrid_result.get("message") or ""))
        self.cooldown_panel.show_panel()
        self.selector_panel_was_visible = False
        self.run_button.setEnabled(True)
        self.scoreboard_button.setEnabled(True)
        self.spell_button.setEnabled(True)
        self.video_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.learn_button.setEnabled(True)

    def start_spell_recognition(self):
        self.open_button.setEnabled(False)
        self.capture_roster_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.spell_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.learn_button.setEnabled(False)
        self.status.setText("正在读取召唤师技能标记…")
        self.worker = SpellWorker(self.image_path, self.recognition_language)
        self.worker.succeeded.connect(self.on_spell_results)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(lambda: self.open_button.setEnabled(True))
        self.worker.finished.connect(lambda: self.capture_roster_button.setEnabled(True))
        self.worker.start()

    def on_spell_results(self, payload: dict):
        events = payload["events"]
        raw = payload["raw"]
        self.results = []
        self.table.setRowCount(max(1, len(events)))
        if events:
            for row, event in enumerate(events):
                result_text = f"{event['owner']} — {event['spell']}"
                confidence_text = (
                    f"技能 {event['confidence'] * 100:.0f}% / "
                    f"英雄 {event['owner_confidence'] * 100:.0f}% / "
                    f"{event.get('source', 'paddleocr')}"
                )
                position = f"左侧提示第 {row + 1} 行"
                values = (position, result_text, confidence_text, event.get("raw") or raw)
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row, col, item)
                self.cooldown_panel.handle_event({
                    "hero": event.get("owner", ""),
                    "english": event.get("owner_english", ""),
                    "spell": event.get("spell", ""),
                    "raw": event.get("raw", ""),
                })
            names = "、".join(f"{event['owner']}—{event['spell']}" for event in events)
            self.status.setText(f"检测到：{names}")
            self.cooldown_panel.show_panel()
        else:
            values = ("左侧技能提示区", "未检测到", "0%", raw)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(0, col, item)
            self.status.setText("未检测到召唤师技能标记")
        self.annotated = self.draw_spell_annotations(payload)
        self.show_pixmap(self.annotated)
        self.run_button.setEnabled(True)
        self.spell_button.setEnabled(True)
        self.video_button.setEnabled(True)
        self.save_button.setEnabled(True)

    def draw_spell_annotations(self, payload: dict) -> QPixmap:
        canvas = self.original.copy()
        painter = QPainter(canvas)
        scale = max(1.0, canvas.width() / 1600)
        x1, y1, x2, y2 = payload["box"]
        events = payload["events"]
        color = QColor("#38ef7d" if events else "#ff5f6d")
        painter.setPen(QPen(color, max(2, int(3 * scale))))
        painter.drawRect(x1, y1, x2 - x1, y2 - y1)
        label = "召唤师技能：" + (
            "、".join(f"{event['owner']}—{event['spell']}" for event in events)
            if events else "未检测到"
        )
        painter.setFont(QFont("Microsoft YaHei", int(17 * scale), QFont.Bold))
        metrics = painter.fontMetrics()
        label_width = metrics.horizontalAdvance(label) + int(16 * scale)
        label_height = metrics.height() + int(8 * scale)
        painter.fillRect(x1, max(0, y1 - label_height), label_width, label_height, QColor(8, 15, 28, 220))
        painter.setPen(color)
        painter.drawText(x1 + int(8 * scale), y1 - int(5 * scale), label)
        painter.end()
        return canvas

    def extract_loading_spell_icons(self, results: list[Recognition]) -> dict[int, list[QPixmap]]:
        """按载入界面卡片比例裁出每名玩家的两枚原始技能图标。"""
        if self.original.isNull():
            return {}
        width, height = self.original.width(), self.original.height()
        layout = select_layout(
            width,
            height,
            str(self.last_hybrid_result.get("coordinate_profile") or ""),
        )
        icon_x_ranges = layout.get("spell_icon_x", [])
        icon_y_ranges = layout.get("spell_icon_y", [])
        extracted: dict[int, list[QPixmap]] = {}
        for result in results:
            row = 0 if result.slot < 5 else 1
            if row >= len(icon_y_ranges):
                continue
            card_left_ratio, card_right_ratio = layout["x_ranges"][result.slot % 5]
            card_left = int(card_left_ratio * width)
            card_width = int((card_right_ratio - card_left_ratio) * width)
            y_top_ratio, y_bottom_ratio = icon_y_ranges[row]
            center_y = int((y_top_ratio + y_bottom_ratio) * height / 2)
            icons = []
            for relative_left, relative_right in icon_x_ranges:
                x1 = card_left + int(relative_left * card_width)
                icon_size = max(18, int((relative_right - relative_left) * card_width))
                y1 = max(0, center_y - icon_size // 2)
                icons.append(self.original.copy(QRect(x1, y1, icon_size, icon_size)))
            extracted[result.slot] = icons
        return extracted

    def on_loading_hybrid_results(self, payload: dict):
        self.last_hybrid_result = dict(payload.get("hybrid") or {})
        self.on_results(list(payload.get("recognitions") or []))

    def _apply_recognized_spells_to_panel(self, results: list[Recognition]) -> None:
        for result in results:
            if not result.english or result.english not in self.cooldown_panel.slot_assignments:
                continue
            explicit_spells = []
            implicit_spells = []
            occupied_slots: set[int] = set()
            for fallback_index, spell in enumerate(result.summoner_spells[:2]):
                name = str(spell.get("name") or "")
                if name not in SPELL_DATA:
                    continue
                if "slot_index" not in spell:
                    implicit_spells.append((fallback_index, name))
                    continue
                try:
                    slot_index = int(spell["slot_index"])
                except (TypeError, ValueError):
                    continue
                if slot_index not in (0, 1) or slot_index in occupied_slots:
                    continue
                occupied_slots.add(slot_index)
                explicit_spells.append((slot_index, name))

            # Physical template slots always win.  AI fallback spells do not carry
            # a slot index, so they may only fill whichever physical slot remains.
            resolved_spells = list(explicit_spells)
            for fallback_index, name in implicit_spells:
                candidates = (fallback_index, 0, 1)
                slot_index = next((
                    candidate for candidate in candidates
                    if candidate in (0, 1) and candidate not in occupied_slots
                ), None)
                if slot_index is None:
                    continue
                occupied_slots.add(slot_index)
                resolved_spells.append((slot_index, name))

            for slot_index, name in resolved_spells:
                self.cooldown_panel.assign_spell(result.english, slot_index, name)

    def on_results(self, results: list[Recognition]):
        self.results = results
        save_last_roster(results)
        self.has_current_roster = True
        self.roster_results = [
            {
                "slot": result.slot,
                "chinese": result.chinese,
                "english": result.english,
            }
            for result in results
        ]
        spell_icons = self.extract_loading_spell_icons(results)
        enemy_side = str(self.last_hybrid_result.get("enemy_side") or "bottom")
        if enemy_side not in {"top", "bottom"}:
            enemy_side = "bottom"
        self.cooldown_panel.set_full_roster(
            self.roster_results,
            spell_icons,
            enemy_side=enemy_side,
        )
        selected_enemy = [
            result for result in results
            if (result.slot < 5) == (enemy_side == "top")
        ]
        self._apply_recognized_spells_to_panel(selected_enemy)
        self.table.setRowCount(len(results))
        for row, result in enumerate(results):
            position = f"{'上' if result.slot < 5 else '下'}排 {result.slot % 5 + 1}"
            name = (
                f"{result.chinese}  ({english_display_name(result.english)})"
                if result.english else result.chinese
            )
            confidence = f"{result.confidence * 100:.0f}% / {result.source}"
            for col, value in enumerate((position, name, confidence, result.raw)):
                item = QTableWidgetItem(value)
                if col == 0:
                    x1, y1, x2, y2 = result.portrait_box
                    portrait = self.original.copy(QRect(x1, y1, x2 - x1, y2 - y1))
                    item.setIcon(QIcon(portrait))
                if col != 1:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
            self.table.setRowHeight(row, 64)
        self.annotated = self.draw_annotations(results)
        self.show_pixmap(self.annotated)
        recognized = sum(result.english != "" for result in results)
        source = self.last_hybrid_result.get("recognition_source", "paddleocr_opencv")
        source += _local_ai_status_suffix(self.last_hybrid_result)
        expected = 5 if self.last_hybrid_result else len(results)
        self.status.setText(f"完成：识别出 {recognized}/{expected}（{source}）")
        self.status.setToolTip(str(self.last_hybrid_result.get("message") or ""))
        self.cooldown_panel.show_panel()
        self.selector_panel_was_visible = False
        self.run_button.setEnabled(True)
        self.spell_button.setEnabled(True)
        self.video_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.learn_button.setEnabled(True)
        unknown_row = next((row for row, result in enumerate(results) if not result.english), 0)
        self.table.selectRow(unknown_row)

    def learn_selected(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.results):
            QMessageBox.information(self, "请选择头像", "请先在结果表中选择需要纠正的英雄头像。")
            return
        result = self.results[row]
        x1, y1, x2, y2 = result.portrait_box
        portrait = self.original.copy(QRect(x1, y1, x2 - x1, y2 - y1))
        dialog = LearningDialog(portrait, result, self.recognition_language, self)
        if dialog.exec() != QDialog.Accepted:
            return
        hero = dialog.selected_hero()
        if not hero:
            QMessageBox.warning(self, "未选择英雄", "请从列表中选择一个英雄。")
            return
        try:
            save_learning_example(self.image_path, result, hero)
        except Exception as exc:
            QMessageBox.critical(self, "学习失败", str(exc))
            return
        result.chinese = hero_display_name(hero, self.recognition_language)
        result.english = hero["english"]
        result.confidence = 1.0
        result.source = "learned_manual"
        self.on_results(self.results)
        self.table.selectRow(row)
        self.status.setText(
            f"已学习：{result.chinese}（本地样本 {len(load_learning_data()['examples'])} 个）"
        )

    def draw_annotations(self, results: list[Recognition]) -> QPixmap:
        canvas = self.original.copy()
        painter = QPainter(canvas)
        scale = max(1.0, canvas.width() / 1600)
        painter.setFont(QFont("Microsoft YaHei", int(17 * scale), QFont.Bold))
        for result in results:
            x1, y1, x2, y2 = result.box
            good = bool(result.english)
            color = QColor("#38ef7d" if good else "#ff5f6d")
            painter.setPen(QPen(color, max(2, int(3 * scale))))
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            label = f"{result.slot + 1}. {result.chinese}"
            metrics = painter.fontMetrics()
            label_width = metrics.horizontalAdvance(label) + int(16 * scale)
            label_height = metrics.height() + int(8 * scale)
            painter.fillRect(x1, max(0, y1 - label_height), label_width, label_height, QColor(8, 15, 28, 220))
            painter.setPen(color)
            painter.drawText(x1 + int(8 * scale), y1 - int(5 * scale), label)
        painter.end()
        return canvas

    def on_error(self, message: str):
        self.status.setText("识别失败")
        self.capture_roster_button.setEnabled(True)
        self.capture_scoreboard_button.setEnabled(True)
        self.set_capture_actions_enabled(True)
        self._restore_cooldown_panel_after_capture()
        self.language_combo.setEnabled(True)
        self.run_button.setEnabled(True)
        self.scoreboard_button.setEnabled(bool(self.image_path))
        self.spell_button.setEnabled(True)
        self.video_button.setEnabled(True)
        QMessageBox.critical(self, "识别失败", message)

    def closeEvent(self, event):
        if self.live_worker is not None and self.live_worker.isRunning():
            self.live_worker.requestInterruption()
            PADDLE_CLIENT.close()
            self.live_worker.wait(3000)
        if self.chat_ai_worker is not None and self.chat_ai_worker.isRunning():
            self.chat_ai_worker.requestInterruption()
            self.chat_ai_worker.wait(1000)
        if self.ocr_warmup_worker is not None and self.ocr_warmup_worker.isRunning():
            self.ocr_warmup_worker.requestInterruption()
            PADDLE_CLIENT.close()
            self.ocr_warmup_worker.wait(2000)
        self.cooldown_panel.close()
        self.capture_temp_dir.cleanup()
        super().closeEvent(event)

    def save_annotated(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存标注图", "英雄识别结果.png", "PNG 图片 (*.png);;JPEG 图片 (*.jpg)")
        if path:
            self.annotated.save(path)
            self.status.setText(f"已保存：{Path(path).name}")
