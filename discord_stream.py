from __future__ import annotations

import ctypes
import io
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageOps, ImageStat
from PySide6.QtCore import QThread, Signal

from hero_data import champions, hero_display_name
from stage_classifier import LearnedStageClassifier, apply_learned_loading_gate


ROOT = Path(__file__).resolve().parent
CHANNEL_CONFIG_PATH = ROOT / "data" / "discord_channels.json"
WINDOWS_OCR_SCRIPT = ROOT / "windows_ocr.ps1"


SCREEN_LABELS = {
    "unknown": "尚未检测",
    "queue": "排队界面",
    "draft": "选人准备界面",
    "loading": "加载界面",
    "game": "游戏中",
    "scoreboard": "游戏计分板",
    "result": "结算界面",
}

# Champion select also contains many portraits and champion names. Only allow
# name-count transition evidence when the *full frame* still has the broad,
# repeated two-row structure measured on real loading captures. Historical
# loading frames in this workspace score at least 0.80; the current false
# champion-select capture scores 0.50.
# The broad average remains useful for visual scoring, but it must not be the
# only loading gate. A compressed/cropped stream may keep only two recognisable
# cards in each row and score below 0.75 overall. The row-balance gate below is
# deliberately based on the weaker of the top and bottom rows so champion
# select (the observed false frame had 1/5 above and 4/5 below) cannot pass by
# concentrating all of its texture in one half of the picture.
LOADING_STRUCTURE_MIN = 0.75
LOADING_ROW_BALANCE_MIN = 0.40


@dataclass
class DiscordChannelProfile:
    id: str = ""
    name: str = "默认频道"
    guild_id: str = ""
    stream_channel_id: str = ""
    voice_channel_id: str = ""
    confirmation_channel_id: str = ""
    title_hint: str = ""

    def normalized(self) -> "DiscordChannelProfile":
        # This local workflow always watches Go Live in the same voice channel
        # that the announcer Bot joins.  Older config files may contain two
        # different fields; prefer the previously visible voice-channel value,
        # fall back to the old stream field, and normalize both to one ID.
        channel_id = self.voice_channel_id.strip() or self.stream_channel_id.strip()
        return DiscordChannelProfile(
            id=self.id.strip() or uuid.uuid4().hex,
            name=self.name.strip() or "未命名频道",
            guild_id=self.guild_id.strip(),
            stream_channel_id=channel_id,
            voice_channel_id=channel_id,
            confirmation_channel_id=self.confirmation_channel_id.strip(),
            title_hint=self.title_hint.strip(),
        )

    @property
    def channel_id(self) -> str:
        """The single Discord channel used by Go Live and voice playback."""
        return self.voice_channel_id or self.stream_channel_id


class DiscordChannelStore:
    """Persist named Discord destinations without ever storing the Bot token."""

    def __init__(self, path: Path = CHANNEL_CONFIG_PATH) -> None:
        self.path = path
        self.profiles: list[DiscordChannelProfile] = []
        self.selected_profile_id = ""
        self.load()

    def load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        raw_profiles = payload.get("profiles", []) if isinstance(payload, dict) else []
        self.profiles = []
        for raw in raw_profiles:
            if not isinstance(raw, dict):
                continue
            profile = DiscordChannelProfile(
                id=str(raw.get("id", "")),
                name=str(raw.get("name", "")),
                guild_id=str(raw.get("guild_id", "")),
                stream_channel_id=str(raw.get("stream_channel_id", "")),
                voice_channel_id=str(raw.get("voice_channel_id", "")),
                confirmation_channel_id=str(raw.get("confirmation_channel_id", "")),
                title_hint=str(raw.get("title_hint", "")),
            ).normalized()
            self.profiles.append(profile)
        self.selected_profile_id = str(payload.get("selected_profile_id", "")) if isinstance(payload, dict) else ""
        if self.selected_profile_id not in {profile.id for profile in self.profiles}:
            self.selected_profile_id = self.profiles[0].id if self.profiles else ""

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "selected_profile_id": self.selected_profile_id,
            "profiles": [asdict(profile) for profile in self.profiles],
        }
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.path)

    @property
    def selected(self) -> DiscordChannelProfile | None:
        return next((profile for profile in self.profiles if profile.id == self.selected_profile_id), None)

    def select(self, profile_id: str) -> bool:
        if profile_id not in {profile.id for profile in self.profiles}:
            return False
        self.selected_profile_id = profile_id
        self.save()
        return True

    def upsert(self, raw: dict[str, Any]) -> DiscordChannelProfile:
        channel_id = str(
            raw.get("channel_id")
            or raw.get("voice_channel_id")
            or raw.get("stream_channel_id")
            or ""
        )
        profile = DiscordChannelProfile(
            id=str(raw.get("id", "")),
            name=str(raw.get("name", "")),
            guild_id=str(raw.get("guild_id", "")),
            stream_channel_id=channel_id,
            voice_channel_id=channel_id,
            confirmation_channel_id=str(raw.get("confirmation_channel_id", "")),
            title_hint=str(raw.get("title_hint", "")),
        ).normalized()
        for value, label in (
            (profile.guild_id, "服务器 ID"),
            (profile.channel_id, "直播与语音频道 ID"),
            (profile.confirmation_channel_id, "远程确认频道 ID"),
        ):
            if value and not value.isdigit():
                raise ValueError(f"{label}必须是数字。")
        for index, existing in enumerate(self.profiles):
            if existing.id == profile.id:
                self.profiles[index] = profile
                break
        else:
            self.profiles.append(profile)
        self.selected_profile_id = profile.id
        self.save()
        return profile

    def delete(self, profile_id: str) -> bool:
        original = len(self.profiles)
        self.profiles = [profile for profile in self.profiles if profile.id != profile_id]
        if len(self.profiles) == original:
            return False
        if self.selected_profile_id == profile_id:
            self.selected_profile_id = self.profiles[0].id if self.profiles else ""
        self.save()
        return True

    def migrate_voice_channel(self, voice_channel_id: str) -> None:
        voice_channel_id = voice_channel_id.strip()
        if self.profiles or not voice_channel_id.isdigit():
            return
        self.upsert({"name": "原有语音频道", "voice_channel_id": voice_channel_id})


@dataclass(frozen=True)
class DiscordWindow:
    hwnd: int
    title: str
    process_path: str
    box: tuple[int, int, int, int]

    @property
    def area(self) -> int:
        return max(0, self.box[2]) * max(0, self.box[3])


@dataclass
class DiscordStreamCapture:
    """The best live-video surface found across every visible Discord window."""

    window: DiscordWindow
    source_name: str
    source_image: Image.Image
    viewport: tuple[int, int, int, int]
    score: float
    visible_similarity: float


if os.name == "nt":
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32

    # ctypes otherwise assumes a 32-bit ``int`` return value.  Window/DC/GDI
    # handles are pointer-sized on 64-bit Windows, so leaving these implicit
    # eventually truncates a live handle and makes PrintWindow fail or crash.
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, ctypes.c_void_p]
    gdi32.SelectObject.restype = ctypes.c_void_p
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
else:  # pragma: no cover - the application is Windows-only
    user32 = gdi32 = kernel32 = None


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


class _RGBQUAD(ctypes.Structure):
    _fields_ = [("blue", ctypes.c_ubyte), ("green", ctypes.c_ubyte), ("red", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte)]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("header", _BITMAPINFOHEADER), ("colors", _RGBQUAD * 1)]


def _window_text(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, len(buffer))
    return buffer.value


def _process_path(hwnd: int) -> str:
    process_id = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
    handle = kernel32.OpenProcess(0x1000, False, process_id.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return buffer.value
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _window_box(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = _RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width < 480 or height < 320:
        return None
    return rect.left, rect.top, width, height


def list_discord_windows(title_hint: str = "") -> list[DiscordWindow]:
    if os.name != "nt":
        return []
    windows: list[DiscordWindow] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        box = _window_box(hwnd)
        if not box:
            return True
        title = _window_text(hwnd)
        process_path = _process_path(hwnd)
        executable = Path(process_path).name.lower() if process_path else ""
        if executable != "discord.exe" and "discord" not in title.lower():
            return True
        windows.append(DiscordWindow(int(hwnd), title, process_path, box))
        return True

    callback = callback_type(visit)
    user32.EnumWindows(callback, 0)
    hint = title_hint.strip().lower()
    windows.sort(key=lambda item: (hint and hint in item.title.lower(), item.area), reverse=True)
    return windows


def find_discord_window(title_hint: str = "") -> DiscordWindow | None:
    windows = list_discord_windows(title_hint)
    return windows[0] if windows else None


def print_window(window: DiscordWindow) -> Image.Image | None:
    """Capture an Electron window even when another window covers it.

    Chromium video surfaces can still be black on some GPUs, so callers also
    compare this image with a normal desktop capture before selecting a source.
    """

    if os.name != "nt":
        return None
    _x, _y, width, height = window.box
    window_dc = user32.GetWindowDC(window.hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    previous = gdi32.SelectObject(memory_dc, bitmap)
    try:
        if not user32.PrintWindow(window.hwnd, memory_dc, 2):
            return None
        info = _BITMAPINFO()
        info.header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        info.header.biWidth = width
        info.header.biHeight = -height
        info.header.biPlanes = 1
        info.header.biBitCount = 32
        buffer = (ctypes.c_ubyte * (width * height * 4))()
        if not gdi32.GetDIBits(memory_dc, bitmap, 0, height, buffer, ctypes.byref(info), 0):
            return None
        return Image.frombuffer("RGB", (width, height), buffer, "raw", "BGRX", 0, 1).copy()
    finally:
        gdi32.SelectObject(memory_dc, previous)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)
        user32.ReleaseDC(window.hwnd, window_dc)


def screen_window(window: DiscordWindow) -> Image.Image:
    x, y, width, height = window.box
    return ImageGrab.grab(bbox=(x, y, x + width, y + height), all_screens=True).convert("RGB")


def _ui_similarity(first: Image.Image, second: Image.Image) -> float:
    width, height = first.size
    if second.size != first.size or width < 20 or height < 20:
        return 0.0
    strips = [
        (0, 0, max(40, int(width * 0.22)), height),
        (0, 0, width, max(30, int(height * 0.055))),
    ]
    scores = []
    for box in strips:
        left = np.asarray(ImageOps.grayscale(first.crop(box)).resize((160, 80)), dtype=np.float32)
        right = np.asarray(ImageOps.grayscale(second.crop(box)).resize((160, 80)), dtype=np.float32)
        scores.append(max(0.0, 1.0 - float(np.mean(np.abs(left - right))) / 90.0))
    return float(sum(scores) / len(scores))


def _texture_score(image: Image.Image) -> float:
    sample = np.asarray(image.resize((320, 180), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    mean = cv2.blur(gray.astype(np.float32), (9, 9))
    squared = cv2.blur(gray.astype(np.float32) ** 2, (9, 9))
    local_std = np.sqrt(np.maximum(0.0, squared - mean**2))
    edges = cv2.Canny(gray, 45, 130)
    return float(0.65 * np.mean(local_std > 14.0) + 0.35 * np.mean(edges > 0))


def locate_stream_viewport(image: Image.Image) -> tuple[tuple[int, int, int, int] | None, float]:
    """Locate the largest textured video surface inside a Discord window."""

    original_width, original_height = image.size
    scale = min(1.0, 1000.0 / max(original_width, original_height))
    width, height = max(1, int(original_width * scale)), max(1, int(original_height * scale))
    rgb = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # First look for the large saturated rectangle of the actual shared game.
    # In Discord's embedded channel layout the video can occupy only the middle
    # 60% of the window, with a busy server/channel rail touching its left edge
    # and an equally busy text chat touching its right edge.  The generic
    # texture component below then merges all three into one full-window box.
    # Discord chrome is mostly neutral gray, while Wild Rift's rendered surface
    # retains a much higher concentration of saturated pixels.  Evaluate a few
    # conservative navigation/chat exclusions and prefer the largest of the
    # near-best colour components; the later letterbox trimmer removes the few
    # dark boundary pixels that this deliberately leaves around the video.
    color_active = (
        (hsv[:, :, 1] > 50) &
        (hsv[:, :, 2] > 36)
    ).astype(np.uint8) * 255
    color_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(7, width // 55), max(7, height // 55)),
    )
    color_candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    for left_ratio, right_ratio in (
        (0.00, 1.00),
        (0.12, 0.95),
        (0.18, 0.90),
        (0.20, 0.88),
        (0.22, 0.86),
        (0.24, 0.86),
        (0.26, 0.86),
    ):
        masked = color_active.copy()
        masked[:, : int(width * left_ratio)] = 0
        masked[:, int(width * right_ratio) :] = 0
        masked = cv2.morphologyEx(
            masked,
            cv2.MORPH_CLOSE,
            color_kernel,
            iterations=2,
        )
        masked = cv2.dilate(masked, color_kernel, iterations=1)
        color_count, _color_labels, color_stats, _color_centroids = (
            cv2.connectedComponentsWithStats(masked)
        )
        for index in range(1, color_count):
            x, y, box_width, box_height, area = map(int, color_stats[index])
            box_area = box_width * box_height
            if (
                box_area < width * height * 0.06 or
                box_width < width * 0.30 or
                box_height < height * 0.20
            ):
                continue
            aspect = box_width / max(1, box_height)
            if not 1.00 <= aspect <= 2.65:
                continue
            color_fraction = float(np.mean(
                color_active[y:y + box_height, x:x + box_width] > 0
            ))
            coverage = area / max(1, box_area)
            if color_fraction < 0.20 or coverage < 0.28:
                continue
            aspect_bonus = max(0.0, 1.0 - abs(aspect - 1.85) / 1.35)
            score = (
                color_fraction * 0.35 +
                coverage * 0.25 +
                box_area / (width * height) * 0.30 +
                aspect_bonus * 0.10
            )
            color_candidates.append((score, (x, y, box_width, box_height)))
    if color_candidates:
        best_color_score = max(score for score, _box in color_candidates)
        near_best = [
            item for item in color_candidates
            if item[0] >= best_color_score - 0.015
        ]
        color_score, (x, y, box_width, box_height) = max(
            near_best,
            key=lambda item: item[1][2] * item[1][3],
        )
        # A dark champion-select layout may expose only its central portrait
        # catalogue.  Expand that known embedded-container shape, but never do
        # so when the colour component already reaches the right side: that is
        # the live layout with an optional Discord chat panel next to it.
        if (
            width * 0.15 <= x <= width * 0.30 and
            box_width >= width * 0.38 and
            x + box_width < width * 0.78
        ):
            box_width = width - x
            box_height = min(height, max(
                y + box_height,
                int(round(height * 0.96)),
            )) - y
        elif x <= width * 0.04 and box_width >= width * 0.90:
            box_width = width - x
            box_height = height - y
        inverse = 1.0 / scale
        restored = (
            max(0, int(x * inverse)),
            max(0, int(y * inverse)),
            min(original_width, int(box_width * inverse)),
            min(original_height, int(box_height * inverse)),
        )
        return restored, min(0.99, max(0.62, color_score))

    local_mean = cv2.blur(gray.astype(np.float32), (13, 13))
    local_square = cv2.blur(gray.astype(np.float32) ** 2, (13, 13))
    local_std = np.sqrt(np.maximum(0.0, local_square - local_mean**2))
    edges = cv2.Canny(gray, 45, 135)
    active = ((local_std > 15) | ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 38)) | (edges > 0)).astype(np.uint8) * 255

    # Do not unconditionally erase Discord's left 18%.  The four-corner
    # "expand/focus stream" button hides channel navigation and makes the game
    # occupy that area.  Ordinary Discord navigation is low-texture and will
    # naturally stay outside the dominant component; the expanded video is a
    # dense component that must be allowed to start at x=0.
    active[: int(height * 0.045), :] = 0
    active[int(height * 0.96) :, :] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, width // 45), max(9, height // 45)))
    active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, kernel, iterations=2)
    active = cv2.dilate(active, kernel, iterations=1)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(active)
    candidates: list[tuple[float, tuple[int, int, int, int], float]] = []
    image_area = width * height
    for index in range(1, count):
        x, y, box_width, box_height, area = map(int, stats[index])
        box_area = box_width * box_height
        if box_area < image_area * 0.16 or box_width < width * 0.38 or box_height < height * 0.34:
            continue
        aspect = box_width / max(1, box_height)
        if not 1.05 <= aspect <= 2.65:
            continue
        coverage = area / max(1, box_area)
        center_bonus = 1.0 - abs((x + box_width / 2) / width - 0.63)
        score = box_area / image_area * 0.60 + coverage * 0.28 + center_bonus * 0.12
        candidates.append((score, (x, y, box_width, box_height), coverage))
    if not candidates:
        return None, 0.0
    score, box, coverage = max(candidates, key=lambda item: item[0])
    if coverage < 0.15:
        return None, 0.0
    x, y, box_width, box_height = box
    # Inside a dark champion-select screen, the portrait catalog and the five
    # player slots can become separate texture components.  The old locator
    # would then return only the central catalog for one frame, changing a
    # phone stream into an apparent ultrawide crop.  In Discord's main call
    # layout the watched surface starts just after the left navigation and its
    # container continues to the right/bottom edge; include that container and
    # let the dedicated chat/tile/letterbox trimmers remove its chrome later.
    if width * 0.15 <= x <= width * 0.30 and box_width >= width * 0.38:
        target_right = width
        target_bottom = max(y + box_height, int(round(height * 0.96)))
        box_width = target_right - x
        box_height = min(height, target_bottom) - y
    elif x <= width * 0.04 and box_width >= width * 0.90:
        # The four-corner focus view has no participant tray below the video.
        # Its last 4% was erased above only to stop ordinary Discord controls
        # from becoming an active component, so restore the container to the
        # real window bottom before the dedicated chrome trimmers run.
        box_width = width - x
        box_height = height - y
    inverse = 1.0 / scale
    restored = (
        max(0, int(x * inverse)), max(0, int(y * inverse)),
        min(original_width, int(box_width * inverse)), min(original_height, int(box_height * inverse)),
    )
    return restored, min(0.99, max(0.0, score))


def scan_discord_stream_windows(
    title_hint: str = "",
) -> tuple[list[DiscordWindow], DiscordStreamCapture | None, bool]:
    """Scan every visible Discord window and select the one containing video.

    Discord may keep a main window and a separate call/pop-out window visible
    at the same time. Window area alone cannot tell which one contains the
    active Go Live surface, and the two windows are often only a few pixels
    apart in size. Evaluate both PrintWindow and trusted desktop captures for
    every candidate instead.

    The final boolean reports whether every available desktop capture looked
    occluded; it is used only to produce a useful status message when no live
    surface can be found.
    """

    windows = list_discord_windows(title_hint)
    selected: DiscordStreamCapture | None = None
    all_occluded = bool(windows)
    normalized_hint = title_hint.strip().lower()
    for window in windows:
        try:
            printed = print_window(window)
        except Exception:
            printed = None
        try:
            desktop = screen_window(window)
        except Exception:
            desktop = None
        visible_similarity = (
            _ui_similarity(printed, desktop)
            if printed is not None and desktop is not None else
            1.0
        )
        sources: list[tuple[str, Image.Image]] = []
        if printed is not None:
            sources.append(("window_capture", printed))
        if desktop is not None and (printed is None or visible_similarity >= 0.72):
            sources.insert(0, ("screen_capture", desktop))
            all_occluded = False

        hint_bonus = (
            0.20
            if normalized_hint and normalized_hint in window.title.lower() else
            0.0
        )
        for source_name, source_image in sources:
            viewport, viewport_confidence = locate_stream_viewport(source_image)
            if viewport is None:
                continue
            x, y, width, height = viewport
            crop = source_image.crop((x, y, x + width, y + height))
            score = viewport_confidence + _texture_score(crop) * 0.45 + hint_bonus
            candidate = DiscordStreamCapture(
                window=window,
                source_name=source_name,
                source_image=source_image,
                viewport=viewport,
                score=score,
                visible_similarity=visible_similarity,
            )
            if selected is None or candidate.score > selected.score:
                selected = candidate
    return windows, selected, all_occluded


def trim_discord_call_tiles(image: Image.Image) -> tuple[Image.Image, int]:
    """Remove Discord's participant-tile tray below a watched mobile stream.

    In a tall Discord call layout the game surface and the participant tiles
    can be merged into one textured connected component.  Passing that taller
    composite image to the Wild Rift recognizers shifts every normalized hero
    and scoreboard coordinate.  Discord places a dark horizontal gutter above
    the tiles, followed by a comparatively bright/varied tile row; use that
    transition conservatively and keep the original image when it is absent.
    """

    width, height = image.size
    if width < 480 or height < 360:
        return image, height
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    divider_height = max(4, int(round(height * 0.009)))
    lookahead_start = max(divider_height * 2, int(round(height * 0.018)))
    lookahead_height = max(36, int(round(height * 0.09)))
    candidates: list[tuple[float, int]] = []
    for y in range(int(height * 0.70), int(height * 0.96)):
        # A short Discord window can expose only the top 20-30 pixels of the
        # participant tray.  That is still enough evidence when it follows a
        # full-width black gutter; requiring the entire old 9% look-ahead made
        # the crop depend on the user's monitor height.
        available_height = height - (y + lookahead_start)
        sampled_height = min(lookahead_height, available_height)
        if sampled_height < max(16, int(round(height * 0.022))):
            break
        game_aspect = width / max(1, y)
        if not 1.20 <= game_aspect <= 2.45:
            continue
        divider = gray[y:y + divider_height]
        tile_band = gray[
            y + lookahead_start:y + lookahead_start + sampled_height
        ]
        dark_fraction = float(np.mean(divider < 30))
        divider_mean = float(np.mean(divider))
        tile_mean = float(np.mean(tile_band))
        tile_std = float(np.std(tile_band))
        # When only a shallow strip remains below the gutter, demand a much
        # brighter tray. Wild Rift's loading screen has a black footer plus a
        # thin bright progress bar that otherwise resembles this geometry, but
        # its average stays far below Discord's colourful participant cards.
        required_tile_mean = (
            70.0 if sampled_height < lookahead_height * 0.75 else 42.0
        )
        if (
            dark_fraction >= 0.94
            and divider_mean <= 18.0
            and tile_mean >= required_tile_mean
            and tile_std >= 28.0
        ):
            transition = min(1.0, (tile_mean - divider_mean) / 90.0)
            candidates.append((dark_fraction + transition + y / height * 0.05, y))
    if not candidates:
        return image, height
    _score, retained_height = max(candidates, key=lambda item: item[0])
    return image.crop((0, 0, width, retained_height)), retained_height


def trim_discord_focus_header(
    image: Image.Image,
    *,
    focus_mode: bool = False,
) -> tuple[Image.Image, int]:
    """Remove the title strip left above Discord's focused/expanded stream.

    The four-corner button does not enter a chrome-free player.  Discord keeps
    a dark row containing the server and broadcaster names above the actual
    video.  The normal viewport locator deliberately includes that row because
    it is connected to the full-width video surface.  If it is left in place,
    the apparent feed aspect ratio and every normalized y coordinate change
    when the user presses the button.

    This detector is enabled only when the located surface spans essentially
    the whole Discord window.  A real expanded header is mostly black, contains
    a short neutral-colour title, and is followed by the saturated game image.
    Those guards keep a naturally dark in-game sky from being cropped.

    The returned integer is the number of pixels removed from the top so the
    caller can keep screen-coordinate monitor boxes aligned with the crop.
    """

    width, height = image.size
    if not focus_mode or width < 640 or height < 360:
        return image, 0

    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    search_bottom = min(height, max(36, int(round(height * 0.16))))
    initial_bottom = max(18, int(round(height * 0.075)))
    initial_dark_fraction = float(np.mean(gray[:initial_bottom] < 10))
    if initial_dark_fraction < 0.55:
        return image, 0

    saturated_rows = np.mean(hsv[:search_bottom, :, 1] > 55, axis=1)
    bright_neutral_rows = np.mean(
        (hsv[:search_bottom, :, 1] < 45) &
        (hsv[:search_bottom, :, 2] > 145),
        axis=1,
    )
    title_rows = np.flatnonzero(
        (bright_neutral_rows >= 0.012) &
        (saturated_rows <= 0.08)
    )
    if not len(title_rows):
        return image, 0

    # The broadcaster title must occur near the top.  A later white game HUD
    # alone is not sufficient evidence that Discord chrome is present.
    title_rows = title_rows[title_rows < int(round(height * 0.09))]
    if not len(title_rows):
        return image, 0
    last_title_row = int(title_rows[-1])

    transition = 0
    pre_rows = max(4, int(round(height * 0.007)))
    post_rows = max(6, int(round(height * 0.010)))
    future_rows = max(18, int(round(height * 0.032)))
    start = max(last_title_row + 3, int(round(height * 0.045)))
    for row in range(start, search_bottom - future_rows):
        before = saturated_rows[max(0, row - pre_rows):row]
        after = saturated_rows[row:row + post_rows]
        future = saturated_rows[row:row + future_rows]
        if (
            len(before) and len(after) and
            float(np.mean(before)) <= 0.10 and
            float(np.mean(after)) >= 0.22 and
            float(np.mean(future)) >= 0.32
        ):
            transition = row
            break

    if not transition:
        # Loading and result screens can begin with a nearly black video row.
        # In that case the end of Discord's title glyphs plus its narrow bottom
        # padding is a safer boundary than retaining the entire title strip.
        transition = last_title_row + max(7, int(round(height * 0.010)))

    transition = max(0, min(transition, int(round(height * 0.15))))
    if transition < 8 or height - transition < height * 0.72:
        return image, 0
    return image.crop((0, transition, width, height)), transition


def trim_discord_side_panel(image: Image.Image) -> tuple[Image.Image, int]:
    """Dynamically remove Discord's optional right-hand text/chat panel.

    Discord can open and close this panel while a stream is already running,
    and its width changes with display scale and window size.  A fixed crop is
    therefore unsafe.  The panel is accepted only when a persistent neutral,
    dark surface begins at a strong vertical boundary and the video area to its
    left is substantially more colourful/active.  Ordinary game frames are
    returned untouched when those independent signals do not agree.

    Only the right edge is removed, so the returned integer is also the width
    retained from the original image and can be used to update screen-space
    OCR coordinates.
    """

    width, height = image.size
    if width < 720 or height < 360:
        return image, width

    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    # Discord's current dark theme is slightly blue rather than mathematically
    # grey (for example RGB 18/19/23).  Allow that small saturation while still
    # excluding the substantially more colourful game surface.
    neutral_dark = (saturation < 65) & (value < 95)
    colourful = saturation > 70

    strip_width = max(4, int(round(width * 0.006)))
    left_sample_width = max(24, int(round(width * 0.08)))
    neutral_by_column = np.sum(neutral_dark, axis=0, dtype=np.int64)
    colour_by_column = np.sum(colourful, axis=0, dtype=np.int64)
    neutral_prefix = np.concatenate(([0], np.cumsum(neutral_by_column, dtype=np.int64)))
    colour_prefix = np.concatenate(([0], np.cumsum(colour_by_column, dtype=np.int64)))
    first_x = int(round(width * 0.56))
    last_x = min(
        width - max(110, int(round(width * 0.075))),
        int(round(width * 0.92)),
    )
    candidates: list[tuple[float, int]] = []
    for x in range(first_x, last_x + 1):
        right_pixels = height * (width - x)
        right_neutral = float((neutral_prefix[width] - neutral_prefix[x]) / right_pixels)
        right_colour = float((colour_prefix[width] - colour_prefix[x]) / right_pixels)
        boundary_end = min(width, x + strip_width)
        boundary_neutral = float(
            (neutral_prefix[boundary_end] - neutral_prefix[x]) /
            (height * (boundary_end - x))
        )
        left_start = max(0, x - left_sample_width)
        left_pixels = height * (x - left_start)
        left_colour = float((colour_prefix[x] - colour_prefix[left_start]) / left_pixels)
        left_neutral = float((neutral_prefix[x] - neutral_prefix[left_start]) / left_pixels)
        boundary_jump = float(np.mean(np.abs(
            rgb[:, x - strip_width:x].astype(np.float32) -
            rgb[:, x:x + strip_width].astype(np.float32)
        )))

        colour_drop = left_colour - right_colour
        neutral_rise = right_neutral - left_neutral
        if (
            right_neutral < 0.68 or
            right_colour > 0.23 or
            boundary_neutral < 0.76 or
            boundary_jump < 10.0 or
            (colour_drop < 0.20 and neutral_rise < 0.28)
        ):
            continue
        score = (
            right_neutral * 1.40 +
            (0.23 - right_colour) +
            boundary_neutral * 0.60 +
            min(1.0, boundary_jump / 40.0) * 0.80 +
            max(0.0, colour_drop) * 0.80
        )
        candidates.append((score, x))

    if not candidates:
        return image, width
    _score, retained_width = max(candidates, key=lambda item: item[0])
    # A Wild Rift draft/scoreboard side rail can be almost perfectly flat and
    # uses colours close to Discord dark mode.  Real Discord text chat contains
    # several sizeable message/header surfaces; if one exact RGB colour owns
    # nearly the entire candidate, it is safer to keep it as in-game content.
    panel = rgb[:, retained_width:]
    if panel.size:
        _colours, counts = np.unique(
            panel.reshape(-1, 3),
            axis=0,
            return_counts=True,
        )
        dominant_exact_fraction = float(np.max(counts)) / max(1, panel.shape[0] * panel.shape[1])
        if dominant_exact_fraction > 0.74:
            return image, width
    return image.crop((0, 0, retained_width, height)), retained_width


def trim_stream_letterbox(
    image: Image.Image,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Remove genuinely black bars surrounding a mobile stream.

    Discord often places a 4:3 phone/tablet feed inside a wider black video
    canvas.  The Wild Rift recognizers use normalized card coordinates, so
    retaining those bars shifts all five hero crops even though the screen
    classifier can still recognize the overall loading layout.
    """

    width, height = image.size
    full_box = (0, 0, width, height)
    if width < 480 or height < 320:
        return image, full_box
    rgb = np.asarray(image.convert("RGB"))
    brightness = np.max(rgb, axis=2)
    active = brightness > 20
    column_activity = np.mean(active, axis=0)
    row_activity = np.mean(active, axis=1)

    def dominant_span(mask: np.ndarray, max_gap: int) -> np.ndarray:
        """Keep the broad video surface, ignoring isolated Discord chrome."""
        indices = np.flatnonzero(mask)
        if not len(indices):
            return indices
        groups: list[list[int]] = [[int(indices[0])]]
        for value in indices[1:]:
            value = int(value)
            if value - groups[-1][-1] <= max_gap:
                groups[-1].append(value)
            else:
                groups.append([value])
        broadest = max(groups, key=lambda group: group[-1] - group[0])
        return np.asarray(broadest, dtype=np.int32)

    # A thin scrollbar, live badge or hover control may be bright on the far
    # edge of an otherwise black bar. Using the absolute first/last active
    # column retained the entire bar and shifted every normalized hero crop.
    columns = dominant_span(
        column_activity >= 0.08,
        max(6, int(round(width * 0.05))),
    )
    rows = np.flatnonzero(row_activity >= 0.08)
    if not len(columns) or not len(rows):
        return image, full_box

    candidate = (
        max(0, int(columns[0]) - 1),
        max(0, int(rows[0]) - 1),
        min(width, int(columns[-1]) + 2),
        min(height, int(rows[-1]) + 2),
    )
    left, top, right, bottom = candidate
    # Only accept edges whose removed strip is actually near-black. This keeps
    # dark in-game scenes and intentional UI padding from being over-cropped.
    if left < 3 or float(np.mean(brightness[:, :left])) > 10.0:
        left = 0
    if width - right < 3 or float(np.mean(brightness[:, right:])) > 10.0:
        right = width
    if top < 3 or float(np.mean(brightness[:top, :])) > 10.0:
        top = 0
    if height - bottom < 3 or float(np.mean(brightness[bottom:, :])) > 10.0:
        bottom = height
    crop_width, crop_height = right - left, bottom - top
    if crop_width < width * 0.60 or crop_height < height * 0.60:
        return image, full_box
    crop_box = (left, top, crop_width, crop_height)
    if crop_box == full_box:
        return image, full_box
    return image.crop((left, top, right, bottom)), crop_box


def normalize_stream_screenshot(image: Image.Image) -> Image.Image:
    """Return only the game video from a manually captured Discord image.

    A manual drag-selection can include both Discord's participant tiles below
    the stream and black padding around a mobile feed.  Automatic capture
    already removes both, so manual loading screenshots must use the same
    normalization before any fixed, normalized hero-card coordinates are used.
    """

    normalized, _retained_width = trim_discord_side_panel(image.convert("RGB"))
    normalized, _retained_height = trim_discord_call_tiles(normalized)
    normalized, _content_box = trim_stream_letterbox(normalized)
    return normalized


def classify_stream_device_size(width: int, height: int) -> dict[str, Any]:
    """Classify the normalized Wild Rift feed before choosing any coordinates.

    Only two source families are supported by this workflow: iPad/tablet and
    landscape phone.  Resolution is deliberately irrelevant; the stable signal
    is the aspect ratio of the complete, chrome-free game surface.
    """

    aspect = float(width) / max(1.0, float(height))
    # Discord can crop an iPad feed to roughly 1.55:1 when its focus header,
    # side panel and black bars are removed.  The real 1242x799 iPad capture
    # (1.554:1) sat only 0.004 above the former 1.55 cut-off and was therefore
    # assigned phone coordinates. Landscape phone feeds in this workflow are
    # 16:9 or wider, so keep the family boundary safely below that at 1.68.
    device_type = "ipad" if aspect < 1.68 else "phone"
    if device_type == "ipad":
        coordinate_profile = "ipad_4_3"
        coordinate_label = "iPad 4:3 坐标"
    elif aspect < 2.02:
        coordinate_profile = "phone_16_9"
        coordinate_label = "手机标准宽屏坐标"
    else:
        coordinate_profile = "phone_ultrawide"
        coordinate_label = "手机超宽屏坐标"
    distance = abs(aspect - 1.68)
    confidence = min(0.99, 0.72 + distance / 0.70)
    return {
        "type": device_type,
        "label": "iPad直播" if device_type == "ipad" else "手机直播",
        "width": int(width),
        "height": int(height),
        "resolution": f"{int(width)}×{int(height)}",
        "aspect": round(aspect, 3),
        "coordinate_profile": coordinate_profile,
        "coordinate_label": coordinate_label,
        "confidence": round(confidence, 3),
    }


def _strong_stream_device_family(aspect: float) -> str:
    """Return a device family only outside the phone/iPad uncertainty band."""

    if aspect <= 1.62:
        return "ipad"
    if aspect >= 1.72:
        return "phone"
    return ""


def _strong_coordinate_profile(aspect: float, device_type: str) -> str:
    """Choose a coordinate profile with hysteresis around layout boundaries."""

    if device_type == "ipad":
        return "ipad_4_3" if aspect <= 1.64 else ""
    if device_type == "phone":
        if aspect <= 1.94:
            return "phone_16_9"
        if aspect >= 2.06:
            return "phone_ultrawide"
    return ""


class StreamDeviceTracker:
    """Stabilize physical device and coordinate layout across Discord frames.

    Cropping can briefly change during a draft/loading transition, when Discord
    chat is toggled, or while the four-corner focus animation is running.  A
    physical phone cannot become an iPad because of any of those UI changes, so
    the device family is sticky once established.  A real source-device change
    is still supported, but requires a long run of strong contrary aspect-ratio
    evidence instead of the previous three-frame flip.
    """

    INITIAL_DEVICE_FRAMES = 3
    SWITCH_DEVICE_FRAMES = 15
    INITIAL_PROFILE_FRAMES = 3
    SWITCH_PROFILE_FRAMES = 8

    def __init__(self) -> None:
        self.stable_device_type = ""
        self.device_candidate = ""
        self.device_candidate_count = 0
        self.stable_coordinate_profile = ""
        self.coordinate_candidate = ""
        self.coordinate_candidate_count = 0

    @staticmethod
    def _count_candidate(current: str, candidate: str, count: int) -> tuple[str, int]:
        if not candidate:
            return "", 0
        if candidate == current:
            return current, count + 1
        return candidate, 1

    def update(self, width: int, height: int) -> dict[str, Any]:
        measurement = classify_stream_device_size(width, height)
        aspect = float(measurement["aspect"])
        strong_device = _strong_stream_device_family(aspect)
        device_changed = False

        if not self.stable_device_type:
            self.device_candidate, self.device_candidate_count = self._count_candidate(
                self.device_candidate,
                strong_device,
                self.device_candidate_count,
            )
            if self.device_candidate_count >= self.INITIAL_DEVICE_FRAMES:
                self.stable_device_type = self.device_candidate
                self.device_candidate = ""
                self.device_candidate_count = 0
        elif strong_device == self.stable_device_type:
            self.device_candidate = ""
            self.device_candidate_count = 0
        elif strong_device:
            self.device_candidate, self.device_candidate_count = self._count_candidate(
                self.device_candidate,
                strong_device,
                self.device_candidate_count,
            )
            if self.device_candidate_count >= self.SWITCH_DEVICE_FRAMES:
                self.stable_device_type = self.device_candidate
                self.device_candidate = ""
                self.device_candidate_count = 0
                self.stable_coordinate_profile = ""
                self.coordinate_candidate = ""
                self.coordinate_candidate_count = 0
                device_changed = True
        else:
            # Ratios in 1.48-1.65 are ambiguous; they cannot establish or
            # overturn a physical device family.
            self.device_candidate = ""
            self.device_candidate_count = 0

        effective_device = (
            self.stable_device_type or
            strong_device or
            str(measurement["type"])
        )
        strong_profile = _strong_coordinate_profile(aspect, effective_device)
        if not self.stable_coordinate_profile:
            self.coordinate_candidate, self.coordinate_candidate_count = self._count_candidate(
                self.coordinate_candidate,
                strong_profile,
                self.coordinate_candidate_count,
            )
            if self.coordinate_candidate_count >= self.INITIAL_PROFILE_FRAMES:
                self.stable_coordinate_profile = self.coordinate_candidate
                self.coordinate_candidate = ""
                self.coordinate_candidate_count = 0
        elif strong_profile == self.stable_coordinate_profile:
            self.coordinate_candidate = ""
            self.coordinate_candidate_count = 0
        elif strong_profile:
            self.coordinate_candidate, self.coordinate_candidate_count = self._count_candidate(
                self.coordinate_candidate,
                strong_profile,
                self.coordinate_candidate_count,
            )
            if self.coordinate_candidate_count >= self.SWITCH_PROFILE_FRAMES:
                self.stable_coordinate_profile = self.coordinate_candidate
                self.coordinate_candidate = ""
                self.coordinate_candidate_count = 0
        else:
            self.coordinate_candidate = ""
            self.coordinate_candidate_count = 0

        fallback_profile = (
            "ipad_4_3" if effective_device == "ipad" else
            str(measurement["coordinate_profile"])
            if str(measurement["coordinate_profile"]).startswith("phone_") else
            "phone_16_9"
        )
        effective_profile = self.stable_coordinate_profile or strong_profile or fallback_profile
        profile_labels = {
            "ipad_4_3": "iPad 4:3 坐标",
            "phone_16_9": "手机标准宽屏坐标",
            "phone_ultrawide": "手机超宽屏坐标",
        }
        return {
            **measurement,
            "effective_device_type": effective_device,
            "effective_device_label": "iPad直播" if effective_device == "ipad" else "手机直播",
            "device_confirmed": bool(self.stable_device_type),
            "device_changed": device_changed,
            "effective_coordinate_profile": effective_profile,
            "effective_coordinate_label": profile_labels[effective_profile],
            "coordinate_confirmed": bool(self.stable_coordinate_profile),
            "contrary_device_frames": self.device_candidate_count if self.stable_device_type else 0,
        }


def locate_skill_hud_anchor(
    image: Image.Image,
    device_type: str | None = None,
) -> tuple[int, int, int, int] | None:
    """Locate the square gold/shop HUD above Wild Rift's message stack.

    The numeric gold value changes continuously and the surrounding game text
    changes with language, but the dark square, bright border and gold/orange
    coin remain stable.  Restricting the search to the upper-left game quadrant
    avoids similarly coloured ability buttons elsewhere on the screen.
    """

    width, height = image.size
    if width < 480 or height < 320:
        return None
    if device_type not in {"ipad", "phone"}:
        device_type = str(classify_stream_device_size(width, height)["type"])
    rgb = np.asarray(image.convert("RGB"))
    # On iPad the shop box remains near the top-left.  A landscape phone puts a
    # much taller minimap above it, so the same old 20%-high search could never
    # find the supplied phone HUD and always fell back to coarse percentages.
    search_width_ratio = 0.30 if device_type == "ipad" else 0.34
    search_height_ratio = 0.38 if device_type == "ipad" else 0.58
    maximum_y_ratio = 0.22 if device_type == "ipad" else 0.52
    # The real HUD is attached to the minimap at the far-left edge.  When the
    # full-screen item shop is open, its central product grid contains many
    # dark, gold-accented square cards that otherwise satisfy the same visual
    # test.  Reject those cards instead of moving skill OCR into the shop.
    maximum_x_ratio = 0.20
    search_width = min(width, int(round(width * search_width_ratio)))
    search_height = min(height, int(round(height * search_height_ratio)))
    search = rgb[:search_height, :search_width]
    gray = cv2.cvtColor(search, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(search, cv2.COLOR_RGB2HSV)
    edges = cv2.Canny(gray, 38, 125)
    contours, _hierarchy = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    minimum_side = max(26, int(round(height * 0.055)))
    maximum_side = int(round(height * 0.17))
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if not (
            minimum_side <= box_width <= maximum_side and
            minimum_side <= box_height <= maximum_side
        ):
            continue
        if y > height * maximum_y_ratio:
            continue
        if x > width * maximum_x_ratio:
            continue
        aspect = box_width / max(1, box_height)
        if not 0.78 <= aspect <= 1.24:
            continue
        contour_fill = float(cv2.contourArea(contour)) / max(1, box_width * box_height)
        patch_hsv = hsv[y:y + box_height, x:x + box_width]
        patch_gray = gray[y:y + box_height, x:x + box_width]
        gold = (
            (patch_hsv[:, :, 0] >= 7) &
            (patch_hsv[:, :, 0] <= 42) &
            (patch_hsv[:, :, 1] >= 70) &
            (patch_hsv[:, :, 2] >= 70)
        )
        gold_fraction = float(np.mean(gold))
        dark_fraction = float(np.mean(patch_gray < 92))
        if gold_fraction < 0.035 or dark_fraction < 0.28:
            continue
        # Compression, notification overlays and scaled Discord streams can
        # break one side of the thin shop-box border.  OpenCV then reports the
        # enclosing contour with almost zero filled area even though the patch
        # still has the unmistakable combination of a gold coin/value on a
        # mostly dark square.  Keep that strong open-border case; a busy lobby
        # or random scene does not have both concentrations in the same square.
        strong_open_shop_box = gold_fraction >= 0.18 and dark_fraction >= 0.48
        if contour_fill < 0.10 and not strong_open_shop_box:
            continue
        square_score = 1.0 - min(1.0, abs(1.0 - aspect))
        # Prefer the leftmost valid HUD when several nested contours describe
        # the same widget; the shop/gold box precedes the adjacent item slots.
        position_bonus = max(0.0, 1.0 - x / max(1, search_width)) * 0.12
        score = (
            gold_fraction * 2.1 +
            min(1.0, contour_fill) * 0.55 +
            square_score * 0.30 +
            min(1.0, dark_fraction / 0.75) * 0.18 +
            position_bonus
        )
        candidates.append((score, (x, y, box_width, box_height)))
    if not candidates:
        return None
    _score, anchor = max(candidates, key=lambda item: item[0])
    return anchor


def chat_region_for_viewport(
    viewport: tuple[int, int, int, int],
    skill_hud_anchor: tuple[int, int, int, int] | None = None,
    device_type: str | None = None,
) -> tuple[int, int, int, int]:
    """Convert the game viewport into Wild Rift's skill-message OCR region."""

    x, y, width, height = viewport
    if device_type not in {"ipad", "phone"}:
        device_type = str(classify_stream_device_size(width, height)["type"])
    # The live notification stack sits immediately below the shop/gold HUD and
    # ends well before the centre fight.  Keep enough horizontal room for a
    # wrapped “hero - spell” line, but exclude the upper HUD, tower/character
    # models, scoreboard names, and the spectator log.  The previous 55% × 32%
    # region was visibly too large on the real mobile Discord stream.
    if device_type == "ipad":
        start_x_ratio = 0.025
        start_y_ratio = 0.29
        width_ratio = 0.44
        height_ratio = 0.20
        anchor_x_inset = 0.02
    else:
        # The fallback remains lower on phones because a tall minimap can push
        # the whole left HUD down.  Once the real shop/gold box is found, however,
        # the notification stack starts directly beneath that box on both phone
        # and iPad layouts; no frame-relative minimum should move it downward.
        start_x_ratio = 0.02
        start_y_ratio = 0.60
        width_ratio = 0.38
        height_ratio = 0.18
        anchor_x_inset = 0.01
    region_width = max(120, min(int(width * width_ratio), int(height * 0.62)))
    region_height = max(60, int(height * height_ratio))
    if skill_hud_anchor is not None:
        anchor_x, anchor_y, anchor_width, anchor_height = skill_hud_anchor
        region_x = max(0, anchor_x - int(width * anchor_x_inset))
        # Scale the small breathing room with the HUD widget, not the complete
        # stream.  On the real 1536×766 phone frame the old 5.5%-of-frame gap was
        # 42 px and shifted the crop from the actual y=406 message band to y=445.
        # The same bug affected iPad at a different resolution.  A 4%-of-anchor
        # margin is 2-4 px on observed streams and starts just below the icons.
        anchor_bottom_margin = max(2, int(round(anchor_height * 0.04)))
        region_y = anchor_y + anchor_height + anchor_bottom_margin
        # Clamp a noisy-but-valid anchor so the monitor never extends beyond
        # the actual game surface.
        region_x = min(region_x, max(0, width - region_width))
        region_y = min(region_y, max(0, height - region_height))
        return (x + region_x, y + region_y, region_width, region_height)
    return (
        x + int(width * start_x_ratio),
        y + int(height * start_y_ratio),
        region_width,
        region_height,
    )


def _normalized_text(text: str) -> str:
    return "".join(str(text).lower().replace("\r", " ").replace("\n", " ").split())


QUEUE_WORDS = (
    "正在匹配", "寻找对局", "匹配中", "预计等待", "接受对局", "已接受", "排队", "取消匹配",
    "matching", "matchfound", "inqueue", "estimatedtime", "accept", "queue",
    "マッチング", "対戦を検索", "承諾", "配對中", "尋找對局",
)
DRAFT_WORDS = (
    "准备阶段", "队伍配置", "选择英雄", "英雄选择", "交换英雄", "重新随机",
    "请选择你的英雄", "我方禁用英雄", "敌方禁用英雄",
    "championselect", "preparationphase", "pickchampion", "draft",
    "チャンピオン選択", "準備段階", "選擇英雄", "準備階段",
)
# Explicit champion-select/preparation titles are conclusive in every
# selectable locale. They are intentionally separate from the broad keyword
# list: one exact stage title must beat loading-like portrait texture instead
# of receiving the ordinary single-keyword score of only 0.68.
DRAFT_STAGE_TITLES = (
    # International / Tencent simplified Chinese.
    "准备阶段", "队伍配置", "选择英雄", "英雄选择", "请选择你的英雄",
    # Traditional Chinese.
    "準備階段", "隊伍配置", "選擇英雄", "英雄選擇",
    # English.
    "championselect", "preparationphase", "pickchampion",
    # Japanese.
    "チャンピオン選択", "準備段階",
)
# These are the large, definitive titles used by the current English Wild
# Rift champion-select UI. They must outweigh the portrait grid below them;
# otherwise the many selectable champion thumbnails can resemble loading cards
# and trigger a completely invalid enemy-roster pass.
DRAFT_ACTION_WORDS = (
    "opponentspicking", "opponentispicking", "enemyteamispicking",
    "yourteamispicking", "allyteamispicking",
    "opponentsbanning", "opponentisbanning", "enemyteamisbanning",
    "yourteamisbanning", "allyteamisbanning",
    "banningphase", "pickingphase", "yourposition", "switchpickorder",
    "对手正在选择", "敌方正在选择", "我方正在选择",
    "对手选择英雄", "敌方选择英雄", "我方选择英雄",
    "对手正在禁用", "敌方正在禁用", "我方正在禁用",
    "對手正在選擇", "敵方正在選擇", "我方正在選擇",
    "對手選擇英雄", "敵方選擇英雄", "我方選擇英雄",
    "對手正在禁用", "敵方正在禁用", "我方正在禁用",
    "相手が選択中", "敵チームが選択中", "味方チームが選択中",
    "相手がピック中", "敵チームがピック中", "味方チームがピック中",
    "相手がバン中", "敵チームがバン中", "味方チームがバン中",
)
LOADING_WORDS = (
    "加载中", "正在加载", "载入中",
    "載入中", "讀取中",
    "loading", "loadingcomplete", "waitingforotherplayers",
    "読み込み中", "ロード中", "ローディング",
)
RESULT_WORDS = (
    "胜利", "失败", "结算", "继续", "再来一局", "再玩一次", "返回大厅",
    "积分对战", "评分", "本局表现",
    "victory", "defeat", "continue", "playagain", "matchresults", "scoreboard",
    "勝利", "敗北", "リザルト", "繼續", "再來一局",
)
RESULT_ACTION_WORDS = (
    "再来一局", "再玩一次", "返回大厅", "playagain", "matchresults",
    "再來一局", "もう一度", "ロビーに戻る",
)
GAME_WORDS = (
    "击杀", "摧毁", "召唤师技能", "投降", "回城", "大龙", "小龙",
    "擊殺", "摧毀", "召喚師技能", "投降", "回城", "巴龍", "飛龍", "巨龍",
    "slain", "turret", "surrender", "recall", "dragon", "baron",
    "キル", "撃破", "サモナースペル", "降参", "リコール", "ドラゴン", "バロン", "タワー",
)


def _keyword_score(text: str, words: tuple[str, ...]) -> float:
    normalized = _normalized_text(text)
    if not normalized:
        return 0.0
    hits = sum(word in normalized for word in words)
    if not hits:
        return 0.0
    # One explicit state phrase (for example the lone English word
    # ``LOADING``) is already stronger evidence than the generic visual
    # heuristic. Additional phrases raise confidence without being required.
    return min(1.0, 0.68 + (hits - 1) * 0.20)


def _english_hero_ids_in_text(text: str) -> set[str]:
    """Return complete English champion names visible in an OCR transcript."""
    result: set[str] = set()
    for hero in champions():
        display_name = str(hero.get("english_name") or hero.get("english") or "")
        chunks = re.findall(r"[A-Za-z0-9]+", display_name)
        if not chunks or sum(map(len, chunks)) < 4:
            continue
        pattern = r"(?<![A-Za-z0-9])" + r"[\s'’._&-]*".join(
            re.escape(chunk) for chunk in chunks
        ) + r"(?![A-Za-z0-9])"
        if re.search(pattern, str(text), flags=re.IGNORECASE):
            result.add(str(hero["english"]))
    return result


def hero_ids_in_text(text: str, language: str = "en") -> set[str]:
    """Return official champion IDs found in any selectable game language.

    English requires complete token boundaries so a player ID cannot become a
    champion. CJK scripts have no word boundaries, so their official names are
    compared after removing OCR-inserted whitespace and harmless separators.
    English remains a fallback for every locale because the game can retain
    Latin labels for one frame while its language setting is changing.
    """
    result = _english_hero_ids_in_text(text)
    if language == "en":
        return result
    name_character = r"0-9A-Za-z\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff"
    separator = r"[\s'’._&·・\-—－]*"
    for hero in champions():
        display_name = hero_display_name(hero, language)
        units = re.findall(f"[{name_character}]", str(display_name))
        if not units:
            continue
        pattern = (
            f"(?<![{name_character}])" +
            separator.join(re.escape(unit) for unit in units) +
            f"(?![{name_character}])"
        )
        if re.search(pattern, str(text), flags=re.IGNORECASE):
            result.add(str(hero["english"]))
    return result


def english_hero_ids_in_text(text: str) -> set[str]:
    """Backward-compatible English-only helper."""
    return _english_hero_ids_in_text(text)


DRAFT_INTERFACE_LABELS = {
    "en": (
        "dragonlane", "baronlane", "midlane", "jungle", "support",
        "allybans", "enemybans", "yourpick", "teampick",
    ),
    "zh-Hans": (
        "双人路", "雙人路", "双人线", "单人路", "單人路", "单人线",
        "飞龙路", "飛龍路", "巴龙路", "巴龍路",
        "中路", "打野", "辅助", "輔助", "我方禁用", "敌方禁用",
        "我方禁用英雄", "敌方禁用英雄", "你的选择", "队伍选择",
    ),
    "zh-CN": (
        "双人路", "双人线", "单人路", "单人线", "飞龙路", "巴龙路",
        "中路", "打野", "辅助",
        "我方禁用", "敌方禁用", "我方禁用英雄", "敌方禁用英雄",
        "你的选择", "队伍选择",
    ),
    "zh-Hant": (
        "雙人路", "雙人線", "單人路", "單人線", "飛龍路", "巴龍路",
        "中路", "打野", "輔助", "我方禁用", "敵方禁用",
        "我方禁用英雄", "敵方禁用英雄", "你的選擇", "隊伍選擇",
    ),
    "ja": (
        "ドラゴンレーン", "バロンレーン", "ミッドレーン", "ジャングル",
        "サポート", "味方のban", "敵のban", "敵チームのban",
        "味方のバン", "敵のバン", "敵チームのバン", "あなたのピック",
        "チームのピック",
    ),
}

DRAFT_STRONG_LABELS = {
    "en": ("allybans", "enemybans"),
    "zh-Hans": ("我方禁用", "敌方禁用"),
    "zh-CN": ("我方禁用", "敌方禁用"),
    "zh-Hant": ("我方禁用", "敵方禁用"),
    "ja": ("味方のban", "敵のban", "敵チームのban", "味方のバン", "敵のバン", "敵チームのバン"),
}


def draft_interface_evidence(text: str, language: str = "en") -> int:
    """Count stable role/ban labels for all five selectable UI languages."""
    normalized = _normalized_text(text)
    # Locale selection controls hero-name interpretation, not the stage state
    # machine. The streamed client may change language a few seconds later or,
    # as in the live mixed Chinese/Korean capture, keep role labels from a
    # different locale. Stage evidence therefore always uses the union.
    labels = tuple(dict.fromkeys(
        label
        for locale_labels in DRAFT_INTERFACE_LABELS.values()
        for label in locale_labels
    ))
    evidence = sum(label in normalized for label in labels)
    strong_labels = tuple(dict.fromkeys(
        label
        for locale_labels in DRAFT_STRONG_LABELS.values()
        for label in locale_labels
    ))
    if any(label in normalized for label in strong_labels):
        evidence = max(2, evidence)
    # Five empty opponent slots on champion select are commonly OCRed as
    # 玩家1…玩家5 / Player1…Player5 even when the large action title is missed.
    player_slots = set(re.findall(
        r"(?:玩家|player|プレイヤー)([1-5])",
        normalized,
        flags=re.IGNORECASE,
    ))
    if len(player_slots) >= 3:
        evidence = max(2, evidence)
    return evidence


def draft_selection_visual_score(image: Image.Image) -> float:
    """Detect the champion grid with a dark opponent-slot side panel.

    The two saved false-loading frames both contain a highly textured central
    champion catalog next to a nearly empty, very dark right-side player list.
    A real two-row loading screen continues portrait artwork through that side
    of the frame. This is a negative loading check independent of OCR and UI
    language, not another hero-count heuristic.
    """

    sample = np.asarray(image.resize((640, 360), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 140)
    right = gray[int(0.25 * 360):int(0.98 * 360), int(0.77 * 640):int(0.995 * 640)]
    center = gray[int(0.27 * 360):int(0.97 * 360), int(0.27 * 640):int(0.72 * 640)]
    center_edges = edges[int(0.27 * 360):int(0.97 * 360), int(0.27 * 640):int(0.72 * 640)]
    if not right.size or not center.size:
        return 0.0
    right_dark = float(np.mean(right < 35))
    right_texture = float(np.std(right))
    texture_contrast = float(np.std(center) - right_texture)
    center_edge_density = float(np.mean(center_edges > 0))
    if (
        right_dark >= 0.75 and
        right_texture <= 28.0 and
        texture_contrast >= 22.0 and
        center_edge_density >= 0.15
    ):
        return 0.94
    return 0.0


def _loading_layout_metrics(image: Image.Image) -> tuple[float, float]:
    sample = np.asarray(image.resize((640, 360), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 140)
    textured_rows: list[list[float]] = []
    # Two rows of five portrait cards occupy most Wild Rift loading layouts.
    for row_start in (0.02, 0.51):
        textured: list[float] = []
        for column in range(5):
            left = int((0.075 + column * 0.17) * 640)
            right = int(min(639, (0.205 + column * 0.17) * 640))
            top = int(row_start * 360)
            bottom = int(min(359, (row_start + 0.32) * 360))
            roi = gray[top:bottom, left:right]
            roi_edges = edges[top:bottom, left:right]
            if roi.size:
                textured.append(float(np.std(roi) > 27 and np.mean(roi_edges > 0) > 0.055))
        textured_rows.append(textured)
    row_scores = [sum(row) / max(1, len(row)) for row in textured_rows]
    average = sum(sum(row) for row in textured_rows) / max(
        1,
        sum(len(row) for row in textured_rows),
    )
    return average, min(row_scores, default=0.0)


def _loading_layout_score(image: Image.Image) -> float:
    """Backward-compatible broad loading-layout score."""
    return _loading_layout_metrics(image)[0]


def _loading_card_grid_score(image: Image.Image) -> float:
    """Measure the two complete rows of tall card borders on a loading screen.

    Champion select can be just as textured as a loading screen, but it shows
    five free-standing 3D models instead of two rows of rectangular portrait
    cards.  Requiring straight vertical card edges prevents that screen from
    being treated as an enemy-roster source when OCR damages 准备阶段.
    """

    sample = np.asarray(image.resize((640, 360), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 140)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=35,
        minLineLength=55,
        maxLineGap=10,
    )
    occupied = [set(), set()]
    row_bands = ((18, 176), (176, 332))
    if lines is None:
        return 0.0
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if abs(int(x2) - int(x1)) > 5 or abs(int(y2) - int(y1)) < 55:
            continue
        x = (int(x1) + int(x2)) / 2.0
        line_top, line_bottom = sorted((int(y1), int(y2)))
        for row_index, (row_top, row_bottom) in enumerate(row_bands):
            overlap = min(line_bottom, row_bottom) - max(line_top, row_top)
            if overlap < 45:
                continue
            for column in range(5):
                cell_left = (0.055 + column * 0.17) * 640
                cell_right = (0.235 + column * 0.17) * 640
                if cell_left <= x <= cell_right:
                    occupied[row_index].add(column)
                    break
    # Three independently bordered cards in each row are sufficient; the
    # remaining edges may be hidden by bright skins, stream compression, or UI.
    return min(1.0, min(len(occupied[0]), len(occupied[1])) / 3.0)


def _game_visual_score(image: Image.Image, previous: Image.Image | None = None) -> float:
    sample = np.asarray(image.resize((480, 270), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 45, 130)
    corner_boxes = [edges[:75, :125], edges[:75, -125:], edges[-85:, :135], edges[-85:, -135:]]
    corner_activity = sum(float(np.mean(box > 0) > 0.055) for box in corner_boxes) / 4.0
    global_texture = min(1.0, float(np.std(gray)) / 62.0)
    motion = 0.0
    if previous is not None:
        prior = np.asarray(previous.resize((160, 90), Image.Resampling.BILINEAR).convert("RGB"), dtype=np.float32)
        current = np.asarray(image.resize((160, 90), Image.Resampling.BILINEAR).convert("RGB"), dtype=np.float32)
        motion = min(1.0, float(np.mean(np.abs(prior - current))) / 16.0)
    return 0.38 * corner_activity + 0.34 * global_texture + 0.28 * motion


def _scoreboard_metrics(image: Image.Image, ocr_text: str) -> tuple[float, int, float]:
    """Recognize the ten-row in-game scoreboard without treating it as chat."""

    kda_count = len(re.findall(
        r"(?<!\d)\d{1,2}\s*[/／]\s*\d{1,2}\s*[/／]\s*\d{1,2}(?!\d)",
        str(ocr_text),
    ))
    text_score = min(1.0, kda_count / 3.0)

    sample = np.asarray(image.resize((640, 360), Image.Resampling.BILINEAR).convert("RGB"))
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 45, 130)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=75, minLineLength=210, maxLineGap=22)
    horizontal_y: list[float] = []
    vertical_count = 0
    if lines is not None:
        # OpenCV 4 commonly returns N×1×4 while newer builds may return N×4.
        for raw_line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = map(int, raw_line)
            if abs(y2 - y1) <= 4 and abs(x2 - x1) >= 210 and 20 <= (y1 + y2) / 2 <= 345:
                horizontal_y.append((y1 + y2) / 2)
            if abs(x2 - x1) <= 5 and abs(y2 - y1) >= 155 and 230 <= (x1 + x2) / 2 <= 410:
                vertical_count += 1
    groups: list[list[float]] = []
    for value in sorted(horizontal_y):
        if groups and abs(value - sum(groups[-1]) / len(groups[-1])) <= 5:
            groups[-1].append(value)
        else:
            groups.append([value])
    horizontal_score = min(1.0, len(groups) / 6.0)
    vertical_score = min(1.0, vertical_count / 2.0)
    dark_overlay = float(np.mean(gray < 78))
    visual_score = 0.55 * horizontal_score + 0.30 * vertical_score + 0.15 * min(1.0, dark_overlay / 0.55)

    # Horizontal scenery alone is not enough; require either several K/D/A
    # triples or at least one triple plus the characteristic row structure.
    if kda_count >= 3:
        return max(text_score, visual_score), kda_count, visual_score
    if kda_count >= 1 and visual_score >= 0.55:
        return max(0.72, visual_score), kda_count, visual_score
    # A compressed scoreboard can defeat OCR entirely, especially when the
    # selected Traditional-Chinese Windows language pack is absent.  Its dark
    # full-screen overlay still has five-to-twelve long row separators.  Real
    # loading cards in our captured samples produce many more fragmented lines
    # on a substantially brighter background, while ordinary gameplay has no
    # such repeated full-width structure.
    visual_only_scoreboard = bool(
        5 <= len(groups) <= 12 and
        dark_overlay >= 0.82 and
        visual_score >= 0.58
    )
    if visual_only_scoreboard:
        return max(0.72, visual_score), kda_count, visual_score
    return visual_score * 0.42, kda_count, visual_score


def _scoreboard_score(image: Image.Image, ocr_text: str) -> float:
    return _scoreboard_metrics(image, ocr_text)[0]


def classify_stream_frame(
    image: Image.Image,
    ocr_text: str = "",
    previous: Image.Image | None = None,
    language: str = "en",
) -> dict[str, Any]:
    queue = _keyword_score(ocr_text, QUEUE_WORDS)
    result = _keyword_score(ocr_text, RESULT_WORDS)
    loading_layout, loading_row_balance = _loading_layout_metrics(image)
    loading_card_grid = _loading_card_grid_score(image)
    # Two matching card rows are more specific than the generic game-texture
    # score. Discord compression can erase three of five straight borders in
    # each row; two surviving bordered cards per row must still beat ordinary
    # in-game scenery when all ten portrait regions remain textured.
    loading_visual = loading_layout * (0.46 + 0.54 * loading_card_grid) * 0.93
    keyword_loading = _keyword_score(ocr_text, LOADING_WORDS)
    loading = max(keyword_loading, loading_visual)
    draft = _keyword_score(ocr_text, DRAFT_WORDS)
    draft_visual = draft_selection_visual_score(image)
    draft = max(draft, draft_visual)
    normalized = _normalized_text(ocr_text)
    exact_draft_title = any(word in normalized for word in DRAFT_STAGE_TITLES)
    draft_action_title = any(word in normalized for word in DRAFT_ACTION_WORDS)
    draft_evidence = draft_interface_evidence(ocr_text, language)
    if draft_evidence >= 2:
        draft = max(draft, 0.92)
    # A result screen can also contain ten portrait-like rows and therefore
    # look loading-like to the generic layout heuristic.  A replay/lobby
    # action is conclusive even when Windows OCR misses the large VICTORY text.
    if any(word in normalized for word in RESULT_ACTION_WORDS):
        result = max(result, 0.92)
    # Windows OCR may insert one bad glyph into “准备阶段” (the observed live
    # sample was “准备骱段”).  “准备” plus a card-heavy layout is still decisive,
    # while “准备就绪” is an in-game skill message and must remain game state.
    corrupted_preparation = bool(re.search(r"准.{0,2}段", normalized))
    corrupted_draft_title = bool("就绪" not in normalized and corrupted_preparation)
    strong_draft_text = bool(
        exact_draft_title or
        draft_action_title or
        corrupted_draft_title
    )
    if exact_draft_title or draft_action_title:
        draft = max(draft, 0.96)
    if (
        "就绪" not in normalized
        and (
            corrupted_preparation
            or ("准备" in normalized and loading_layout >= 0.45)
        )
    ):
        draft = max(draft, 0.90)
    game_text = _keyword_score(ocr_text, GAME_WORDS)
    game_visual = _game_visual_score(image, previous)
    # Texture, motion and busy corners also describe Wild Rift's animated home
    # lobby.  The old visual-only score therefore started skill OCR in the
    # lobby, then locked the lifecycle in ``game`` before draft/loading began.
    # The shop/gold square is present in real gameplay and is already the
    # trusted anchor for the notification ROI, so require it whenever no
    # explicit game text was read.
    game_hud_anchor = locate_skill_hud_anchor(image)
    game = (
        max(game_text, max(0.68, game_visual))
        if game_hud_anchor is not None else
        max(game_text, game_visual * 0.44)
    )
    scoreboard, scoreboard_kda_count, scoreboard_visual = _scoreboard_metrics(
        image,
        ocr_text,
    )
    # The complete loading screen is always two rows of five cards. OCR may
    # still recover several names when Discord compression hides card borders,
    # so use those names only as supporting evidence for the same card layout.
    roster_hero_count = len(hero_ids_in_text(ocr_text, language))
    roster_text_loading = 0.0
    balanced_two_rows = (
        loading_row_balance >= LOADING_ROW_BALANCE_MIN and
        loading_layout >= 0.40
    )
    if loading_layout >= LOADING_STRUCTURE_MIN or balanced_two_rows:
        roster_text_loading = (
            0.84 if roster_hero_count >= 5 else
            0.76 if roster_hero_count >= 3 else
            0.0
        )
    if draft >= 0.80 or scoreboard >= 0.55:
        roster_text_loading = 0.0
    loading = max(loading, roster_text_loading)
    scores = {
        "queue": queue,
        "draft": draft,
        "loading": loading,
        "scoreboard": scoreboard,
        "game": game,
        "result": result,
    }
    state, confidence = max(scores.items(), key=lambda item: item[1])
    thresholds = {
        "queue": 0.50,
        "draft": 0.62,
        "loading": 0.62,
        "scoreboard": 0.67,
        "game": 0.54,
        "result": 0.50,
    }
    if confidence < thresholds[state]:
        state, confidence = "unknown", max(0.20, confidence)
    return {
        "screen_type": state,
        "screen_label": SCREEN_LABELS[state],
        "confidence": round(float(confidence), 3),
        "scores": {key: round(float(value), 3) for key, value in scores.items()},
        "ocr_text": ocr_text,
        "loading_layout": "cards" if state == "loading" else "",
        "loading_layout_score": round(float(loading_layout), 3),
        "loading_row_balance_score": round(float(loading_row_balance), 3),
        "loading_card_grid_score": round(float(loading_card_grid), 3),
        "draft_visual_score": round(float(draft_visual), 3),
        "draft_text_evidence": int(draft_evidence),
        "draft_text_strong": strong_draft_text,
        "game_visual_score": round(float(game_visual), 3),
        "game_hud_anchor": list(game_hud_anchor or ()),
        "scoreboard_kda_count": int(scoreboard_kda_count),
        "scoreboard_visual_score": round(float(scoreboard_visual), 3),
    }


def stage_ocr_needs_refresh(classification: dict[str, Any], ocr_age: float) -> bool:
    """Detect stale champion-select text over a newly visible loading frame.

    Stage OCR is cached because running Windows OCR on every video frame is too
    expensive. During the short draft-to-loading transition, however, cached
    text such as ``敌方选择英雄`` can outscore a real loading layout for several
    seconds. A balanced top-and-bottom portrait structure means the current
    pixels no longer agree with that cached draft label, so the worker should
    refresh OCR immediately before publishing the state.
    """

    if float(ocr_age) < 0.75:
        return False
    if str(classification.get("screen_type") or "") != "draft":
        return False
    try:
        layout = float(classification.get("loading_layout_score") or 0.0)
        row_balance = float(classification.get("loading_row_balance_score") or 0.0)
        draft_visual = float(classification.get("draft_visual_score") or 0.0)
    except (TypeError, ValueError):
        return False
    if draft_visual >= 0.80:
        return False
    return layout >= 0.40 and row_balance >= LOADING_ROW_BALANCE_MIN


def promote_loading_after_draft(
    classification: dict[str, Any],
    ocr_text: str,
    *,
    draft_armed: bool,
    language: str = "en",
) -> dict[str, Any]:
    """Use the draft-to-loading transition when compression leaves two names.

    Outside this short-lived context, two champion names can occur in an
    ordinary game frame and are intentionally insufficient. Champion select
    itself also keeps showing champion names after draft has been armed, so the
    transition additionally requires the broad two-row loading structure from
    the full frame. Draft labels and scoreboard K/D/A rows remain authoritative
    exclusions.
    """
    if not draft_armed:
        return classification
    state = str(classification.get("screen_type") or "unknown")
    if state in {"draft", "loading", "scoreboard", "result", "queue"}:
        return classification
    if draft_interface_evidence(ocr_text, language) >= 2:
        return classification
    try:
        loading_structure = float(classification.get("loading_layout_score") or 0.0)
        row_balance = float(classification.get("loading_row_balance_score") or 0.0)
    except (TypeError, ValueError):
        loading_structure = 0.0
        row_balance = 0.0
    balanced_two_rows = (
        row_balance >= LOADING_ROW_BALANCE_MIN and
        loading_structure >= 0.40
    )
    if loading_structure < LOADING_STRUCTURE_MIN and not balanced_two_rows:
        return classification
    hero_count = len(hero_ids_in_text(ocr_text, language))
    kda_count = len(re.findall(
        r"(?<!\d)\d{1,2}\s*[/:\uFF1A]\s*\d{1,2}\s*[/:\uFF1A]\s*\d{1,2}(?!\d)",
        str(ocr_text),
    ))
    if hero_count < 2 or kda_count >= 2:
        return classification
    promoted = dict(classification)
    scores = dict(promoted.get("scores") or {})
    scores["loading"] = max(0.78, float(scores.get("loading") or 0.0))
    promoted.update({
        "screen_type": "loading",
        "screen_label": SCREEN_LABELS["loading"],
        "confidence": round(scores["loading"], 3),
        "scores": scores,
        "loading_layout": "cards",
    })
    return promoted


def is_uncertain_loading_observation(
    observation: dict[str, Any],
    *,
    after_draft: bool = False,
) -> bool:
    """Return whether loading is the best visual guess but not yet decisive.

    This deliberately sits below the normal 0.62 automatic-loading threshold.
    The caller must still require several consecutive observations before
    interrupting the operator with a confirmation prompt.  A second, lower
    band is available only after a stable champion-select phase: Discord can
    erase every thin card border while leaving the unmistakable balanced
    top/bottom loading structure.  That path only asks the operator; it never
    changes match state or writes a roster automatically.
    """

    if str(observation.get("screen_type") or "unknown") != "unknown":
        return False
    scores = observation.get("scores")
    if not isinstance(scores, dict):
        return False
    try:
        numeric_scores = {str(key): float(value) for key, value in scores.items()}
        loading_score = numeric_scores.get("loading", 0.0)
    except (TypeError, ValueError):
        return False
    if not loading_score < 0.62:
        return False
    best_score = max(numeric_scores.values(), default=0.0)
    if loading_score < best_score - 1e-6:
        return False

    # These are authoritative exclusions in every supported language.  A
    # confirmation prompt is non-destructive, but repeatedly asking during
    # PREPARATION PHASE / 准备阶段 is still disruptive and used to make the
    # loading workflow appear unreliable.
    try:
        draft_visual = float(observation.get("draft_visual_score") or 0.0)
        draft_text = int(observation.get("draft_text_evidence") or 0)
        scoreboard_kda = int(observation.get("scoreboard_kda_count") or 0)
    except (TypeError, ValueError):
        return False
    if (
        bool(observation.get("draft_text_strong")) or
        draft_text >= 2 or
        draft_visual >= 0.72 or
        scoreboard_kda >= 2 or
        numeric_scores.get("scoreboard", 0.0) >= 0.55 or
        bool(observation.get("game_hud_anchor"))
    ):
        return False

    # Preserve the original generic uncertainty band for direct connections.
    # It already requires loading to be the best score and is high enough not
    # to react to an arbitrary champion catalogue or animated lobby.
    if loading_score >= 0.46:
        return True
    if not after_draft or loading_score < 0.38:
        return False

    try:
        loading_structure = float(observation.get("loading_layout_score") or 0.0)
        row_balance = float(observation.get("loading_row_balance_score") or 0.0)
    except (TypeError, ValueError):
        return False
    # A real compressed sample measured 1.0/1.0 structure and row balance but
    # only 0.428 overall because every Hough card border disappeared.  Require
    # both rows to remain exceptionally strong before entering this lower band.
    return loading_structure >= 0.85 and row_balance >= 0.70


def is_definite_loading_observation(observation: dict[str, Any]) -> bool:
    """Return whether one frame already proves the ten-card loading layout.

    Full-frame Windows OCR can take several seconds.  Requiring two emitted
    observations therefore loses short loading screens even though the first
    captured frame contains two balanced rows of champion cards.  Only the
    strong visual form is allowed to bypass multi-frame stabilization; weak
    loading guesses and draft-like catalog layouts still need confirmation.
    """

    if str(observation.get("screen_type") or "") != "loading":
        return False
    if str(observation.get("loading_layout") or "") != "cards":
        return False
    if bool(observation.get("draft_text_strong")):
        return False
    try:
        confidence = float(observation.get("confidence") or 0.0)
        layout_score = float(observation.get("loading_layout_score") or 0.0)
        row_balance = float(observation.get("loading_row_balance_score") or 0.0)
        card_grid = float(observation.get("loading_card_grid_score") or 0.0)
        draft_visual = float(observation.get("draft_visual_score") or 0.0)
        draft_text = int(observation.get("draft_text_evidence") or 0)
    except (TypeError, ValueError):
        return False
    return (
        confidence >= 0.72
        and layout_score >= 0.90
        and row_balance >= 0.80
        and card_grid >= 0.60
        and draft_visual < 0.72
        and draft_text < 2
    )


def _stage_ocr_has_signal(text: str, language: str) -> bool:
    """Whether an OCR transcript contains evidence useful to stage detection."""
    normalized = _normalized_text(text)
    if not normalized:
        return False
    state_words = (
        *QUEUE_WORDS, *DRAFT_WORDS, *DRAFT_ACTION_WORDS, *LOADING_WORDS,
        *RESULT_WORDS, *RESULT_ACTION_WORDS, *GAME_WORDS,
    )
    if any(word in normalized for word in state_words):
        return True
    if draft_interface_evidence(text, language) >= 2:
        return True
    if len(hero_ids_in_text(text, language)) >= 2:
        return True
    return bool(re.search(r"\b\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{1,2}\b", text))


def _windows_ocr(image: Image.Image, language: str) -> str:
    if not WINDOWS_OCR_SCRIPT.is_file():
        return ""
    language_map = {"zh-Hans": "zh-Hans", "zh-CN": "zh-Hans", "zh-Hant": "zh-Hant", "en": "en", "ja": "ja"}
    with tempfile.TemporaryDirectory(prefix="discord_state_ocr_") as directory:
        path = Path(directory) / "frame.png"
        preview = image.copy()
        preview.thumbnail((1280, 800), Image.Resampling.LANCZOS)
        preview.save(path, "PNG")
        selected = language_map.get(language, "zh-Hans")
        # The Windows Traditional Chinese OCR capability is optional and is not
        # installed on every PC. Stage recognition must not stop working merely
        # because that OS component is absent: simplified Chinese can still read
        # most shared Han characters, while the main hero-name pipeline remains
        # the selected PaddleOCR model. English is the final safe fallback for
        # Latin action titles and champion names.
        fallbacks = ("zh-Hans", "en") if selected == "zh-Hant" else ("en", "zh-Hans")
        candidates = tuple(dict.fromkeys((selected, *fallbacks)))
        transcripts: list[str] = []
        for windows_language in candidates:
            command = [
                "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", str(WINDOWS_OCR_SCRIPT), "-Directory", directory,
                "-Language", windows_language,
            ]
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=12, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
                )
                payload = json.loads(completed.stdout.strip() or "[]")
                if isinstance(payload, dict):
                    payload = [payload]
                text = " / ".join(
                    str(item.get("text", "")) for item in payload
                    if isinstance(item, dict) and str(item.get("text", "")).strip()
                )
                if text:
                    if text not in transcripts:
                        transcripts.append(text)
                    combined = " / ".join(transcripts)
                    if _stage_ocr_has_signal(combined, language):
                        return combined
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
                continue
        return " / ".join(transcripts)


def open_discord_channel(profile: DiscordChannelProfile) -> bool:
    if os.name != "nt" or not profile.guild_id.isdigit() or not profile.stream_channel_id.isdigit():
        return False
    try:
        os.startfile(f"discord://-/channels/{profile.guild_id}/{profile.stream_channel_id}")
        return True
    except OSError:
        return False


class DiscordStreamWorker(QThread):
    observation = Signal(object)
    status_changed = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        profile: DiscordChannelProfile | None,
        language: str = "zh-Hans",
        stage_ocr_provider: Callable[[Image.Image, str], str] | None = None,
    ) -> None:
        super().__init__()
        self.profile = profile
        self.language = language
        self.stage_ocr_provider = stage_ocr_provider
        self.interval_seconds = 1.0
        self._stage_ocr_lock = threading.Lock()
        self._stage_ocr_running = False
        self._stage_ocr_result: tuple[str, float, str, np.ndarray] | None = None
        self.learned_stage_classifier = LearnedStageClassifier()

    @staticmethod
    def _stage_frame_signature(image: Image.Image) -> np.ndarray:
        return np.asarray(
            image.convert("L").resize((64, 36), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    def _start_stage_ocr(self, image: Image.Image, language: str) -> bool:
        """Start the slow selected-language pass without pausing live capture."""

        provider = self.stage_ocr_provider
        if provider is None:
            return False
        with self._stage_ocr_lock:
            if self._stage_ocr_running:
                return False
            self._stage_ocr_running = True
        submitted_at = time.monotonic()
        signature = self._stage_frame_signature(image)

        def run_provider() -> None:
            try:
                text = str(provider(image, language) or "").strip()
            except Exception:
                text = ""
            with self._stage_ocr_lock:
                self._stage_ocr_result = (text, submitted_at, language, signature)
                self._stage_ocr_running = False

        threading.Thread(
            target=run_provider,
            name="discord-stage-ocr",
            daemon=True,
        ).start()
        return True

    def _take_stage_ocr_result(
        self,
    ) -> tuple[str, float, str, np.ndarray] | None:
        with self._stage_ocr_lock:
            result, self._stage_ocr_result = self._stage_ocr_result, None
        return result

    def run(self) -> None:
        previous_frame: Image.Image | None = None
        last_ocr = ""
        last_ocr_at = 0.0
        last_status = ""
        loading_transition_armed_until = 0.0
        loading_transition_seen = False
        device_tracker = StreamDeviceTracker()
        previous_geometry: tuple[str, int, int] | None = None
        last_stage_fallback_at = 0.0
        last_language = self.language
        last_confident_state = ""
        try:
            while not self.isInterruptionRequested():
                if self.language != last_language:
                    last_language = self.language
                    last_ocr = ""
                    last_ocr_at = 0.0
                    last_stage_fallback_at = 0.0
                hint = self.profile.title_hint if self.profile else ""
                windows, selected, all_occluded = scan_discord_stream_windows(hint)
                if not windows:
                    status = "未找到 Discord 桌面窗口；请先打开 Discord。"
                    if status != last_status:
                        self.status_changed.emit(status); last_status = status
                    self.observation.emit({"connected": False, "screen_type": "unknown", "screen_label": SCREEN_LABELS["unknown"], "confidence": 0.0, "reason": status})
                    self.msleep(1200)
                    continue

                if selected is None:
                    reason = (
                        "已找到 Discord，但所有窗口都被其他窗口完全遮挡，无法读取直播视频。"
                        if all_occluded else
                        "已找到 Discord，但尚未检测到正在播放的直播画面。请进入语音频道并打开直播。"
                    )
                    if reason != last_status:
                        self.status_changed.emit(reason); last_status = reason
                    self.observation.emit({
                        "connected": True, "window_title": windows[0].title, "screen_type": "unknown",
                        "screen_label": SCREEN_LABELS["unknown"], "confidence": 0.0, "reason": reason,
                    })
                    self.msleep(1200)
                    continue

                window = selected.window
                source_name = selected.source_name
                source_image = selected.source_image
                relative_viewport = selected.viewport
                visible_similarity = selected.visible_similarity
                rel_x, rel_y, width, height = relative_viewport
                frame = source_image.crop((rel_x, rel_y, rel_x + width, rel_y + height)).convert("RGB")
                source_width, _source_height = source_image.size
                focus_mode = (
                    rel_x <= source_width * 0.04 and
                    width >= source_width * 0.90
                )
                frame, removed_focus_header = trim_discord_focus_header(
                    frame,
                    focus_mode=focus_mode,
                )
                if removed_focus_header:
                    rel_y += removed_focus_header
                    height -= removed_focus_header
                # Discord's chat panel can be toggled at any moment and has a
                # different width on every device. Re-detect it on every frame
                # before deriving any normalized game/OCR coordinates.
                frame, retained_width = trim_discord_side_panel(frame)
                if retained_width != width:
                    width = retained_width
                frame, retained_height = trim_discord_call_tiles(frame)
                if retained_height != height:
                    height = retained_height
                frame, content_box = trim_stream_letterbox(frame)
                content_left, content_top, content_width, content_height = content_box
                if content_box != (0, 0, width, height):
                    rel_x += content_left
                    rel_y += content_top
                    width, height = content_width, content_height
                device_measurement = device_tracker.update(width, height)
                viewport_mode = "focus" if focus_mode else "embedded"
                current_geometry = (viewport_mode, width, height)
                if previous_geometry is not None:
                    old_mode, old_width, old_height = previous_geometry
                    geometry_changed = (
                        old_mode != viewport_mode or
                        abs(width - old_width) / max(1, old_width) > 0.03 or
                        abs(height - old_height) / max(1, old_height) > 0.03
                    )
                    if geometry_changed:
                        # Expanding the player, toggling Discord chat, or moving
                        # to another monitor invalidates both stage-difference
                        # evidence and the old coordinate profile immediately.
                        previous_frame = None
                        last_ocr = ""
                        last_ocr_at = 0.0
                previous_geometry = current_geometry
                stream_device_type = str(device_measurement["effective_device_type"])
                stream_device_label = str(device_measurement["effective_device_label"])
                stream_coordinate_profile = str(device_measurement["effective_coordinate_profile"])
                stream_coordinate_label = str(device_measurement["effective_coordinate_label"])
                device_confirmed = bool(device_measurement["device_confirmed"])
                coordinate_confirmed = bool(device_measurement["coordinate_confirmed"])
                now = time.monotonic()
                # Once champion select has been seen, keep stage OCR fresh.
                # Loading can last only a few seconds on a fast device; a
                # four-second cached “敌方选择英雄” label used to mask the
                # complete loading screen until it had already disappeared.
                ocr_interval = 1.5 if now < loading_transition_armed_until else 4.0
                if now - last_ocr_at >= ocr_interval:
                    last_ocr = _windows_ocr(frame, self.language)
                    last_ocr_at = now
                classification = classify_stream_frame(
                    frame,
                    last_ocr,
                    previous_frame,
                    language=self.language,
                )
                if stage_ocr_needs_refresh(classification, now - last_ocr_at):
                    last_ocr = _windows_ocr(frame, self.language)
                    last_ocr_at = time.monotonic()
                    classification = classify_stream_frame(
                        frame,
                        last_ocr,
                        previous_frame,
                        language=self.language,
                    )
                # Windows OCR language packs are optional.  In particular this
                # machine has no zh-Hant component; its zh-Hans fallback can
                # return plausible-looking but useless glyphs.  The selected
                # Paddle model is much slower, so consume it asynchronously and
                # only if the current pixels still resemble the submitted frame.
                completed_stage_ocr = self._take_stage_ocr_result()
                if completed_stage_ocr is not None:
                    selected_ocr, submitted_at, submitted_language, submitted_signature = completed_stage_ocr
                    current_signature = self._stage_frame_signature(frame)
                    frame_delta = float(np.mean(np.abs(
                        current_signature - submitted_signature
                    ))) / 255.0
                    current_state = str(classification.get("screen_type") or "unknown")
                    current_scoreboard_shape = float(
                        classification.get("scoreboard_visual_score") or 0.0
                    )
                    result_can_apply = bool(
                        selected_ocr and
                        submitted_language == self.language and
                        now - submitted_at <= 45.0 and
                        frame_delta <= 0.20 and
                        (
                            current_state == "unknown" or
                            (
                                current_state == "game" and
                                current_scoreboard_shape >= 0.48
                            )
                        )
                    )
                    if result_can_apply:
                        combined_ocr = " / ".join(dict.fromkeys(
                            text for text in (last_ocr, selected_ocr) if text
                        ))
                        selected_classification = classify_stream_frame(
                            frame,
                            combined_ocr,
                            previous_frame,
                            language=self.language,
                        )
                        if selected_classification.get("screen_type") in {
                            "queue", "draft", "loading", "scoreboard", "result",
                        }:
                            last_ocr = combined_ocr
                            last_ocr_at = now
                            classification = selected_classification

                learned_prediction = self.learned_stage_classifier.predict(frame)
                classification = apply_learned_loading_gate(
                    classification,
                    learned_prediction,
                    loading_threshold=self.learned_stage_classifier.loading_auto_threshold,
                    margin_threshold=self.learned_stage_classifier.loading_margin_threshold,
                )

                stage_has_signal = _stage_ocr_has_signal(last_ocr, self.language)
                definite_loading = is_definite_loading_observation(classification)
                draft_is_conclusive = bool(
                    classification.get("screen_type") == "draft" and (
                        float(classification.get("draft_visual_score") or 0.0) >= 0.80 or
                        bool(classification.get("draft_text_strong"))
                    )
                )
                verified_game = bool(
                    classification.get("screen_type") == "game" and
                    classification.get("game_hud_anchor")
                )
                urgent_stage_shape = bool(
                    float(classification.get("scoreboard_visual_score") or 0.0) >= 0.48 or
                    float(classification.get("draft_visual_score") or 0.0) >= 0.55 or
                    float(classification.get("loading_card_grid_score") or 0.0) >= 0.60
                )
                strong_scoreboard_shape = bool(
                    float(classification.get("scoreboard_visual_score") or 0.0) >= 0.48
                )
                visually_definite_scoreboard = bool(
                    classification.get("screen_type") == "scoreboard" and
                    float((classification.get("scores") or {}).get("scoreboard") or 0.0) >= 0.67
                )
                selected_stage_needed = bool(
                    (not stage_has_signal and not visually_definite_scoreboard) or
                    (
                        strong_scoreboard_shape and
                        classification.get("screen_type") != "scoreboard"
                    )
                )
                fallback_context = bool(
                    urgent_stage_shape or
                    (
                        last_confident_state == "game" and
                        classification.get("screen_type") == "unknown"
                    )
                )
                fallback_interval = 2.0 if urgent_stage_shape else 12.0
                if (
                    self.stage_ocr_provider is not None and
                    selected_stage_needed and
                    fallback_context and
                    not definite_loading and
                    not draft_is_conclusive and
                    (not verified_game or urgent_stage_shape) and
                    now - last_stage_fallback_at >= fallback_interval
                ):
                    if self._start_stage_ocr(frame.copy(), self.language):
                        last_stage_fallback_at = now
                if classification["screen_type"] == "draft":
                    loading_transition_armed_until = now + 90.0
                    loading_transition_seen = False
                classification = promote_loading_after_draft(
                    classification,
                    last_ocr,
                    draft_armed=now < loading_transition_armed_until,
                    language=self.language,
                )
                # The draft-transition helper may promote a compressed frame
                # after the first gate pass.  Apply the same learned safety
                # decision again so that path cannot bypass a confident
                # not-loading verdict.
                classification = apply_learned_loading_gate(
                    classification,
                    learned_prediction,
                    loading_threshold=self.learned_stage_classifier.loading_auto_threshold,
                    margin_threshold=self.learned_stage_classifier.loading_margin_threshold,
                )
                if (
                    classification["screen_type"] == "loading" and
                    classification.get("loading_layout") == "cards"
                ):
                    loading_transition_seen = True
                elif (
                    loading_transition_seen and
                    classification["screen_type"] == "game" and
                    len(hero_ids_in_text(last_ocr, self.language)) < 2
                ):
                    loading_transition_armed_until = 0.0
                    loading_transition_seen = False
                if classification["screen_type"] != "unknown":
                    last_confident_state = str(classification["screen_type"])
                previous_frame = frame.copy()
                window_x, window_y, _window_width, _window_height = window.box
                viewport = (window_x + rel_x, window_y + rel_y, width, height)
                # The shop/gold HUD exists only in live gameplay and is a much
                # stronger skill-message anchor than a device-specific pixel or
                # width percentage. Loading/selection recognition deliberately
                # bypasses this path and continues to use the full game frame.
                classified_anchor = tuple(classification.get("game_hud_anchor") or ())
                skill_hud_anchor = (
                    classified_anchor
                    if classification["screen_type"] == "game" and len(classified_anchor) == 4 else
                    (
                        locate_skill_hud_anchor(frame, stream_device_type)
                        if classification["screen_type"] == "game" else
                        None
                    )
                )
                chat_box = chat_region_for_viewport(
                    viewport,
                    skill_hud_anchor,
                    stream_device_type,
                )
                preview = frame.copy(); preview.thumbnail((960, 720), Image.Resampling.LANCZOS)
                preview_buffer = io.BytesIO(); preview.save(preview_buffer, "JPEG", quality=90, subsampling=0)
                full_buffer = io.BytesIO(); frame.save(full_buffer, "JPEG", quality=92, subsampling=0)
                if classification["screen_type"] == "unknown":
                    if source_name == "window_capture" and visible_similarity < 0.72:
                        status = (
                            "已定位 Discord 直播区域，但当前画面无法判断；窗口被遮挡时若预览为黑屏，"
                            "请让 Discord 保持可见或关闭硬件加速。"
                        )
                    else:
                        status = "Discord 直播区域已定位，正在等待排队、加载、游戏、计分板或结算画面…"
                else:
                    status = (
                        f"Discord 直播已连接：{classification['screen_label']} "
                        f"{round(classification['confidence'] * 100)}% · "
                        f"{stream_device_label if device_confirmed else '正在确认直播设备'} "
                        f"{width}×{height} · "
                        f"{stream_coordinate_label if coordinate_confirmed else '正在标定坐标'} · "
                        f"已自动定位监控区域"
                    )
                if status != last_status:
                    self.status_changed.emit(status); last_status = status
                self.observation.emit({
                    **classification,
                    "connected": True,
                    "window_hwnd": window.hwnd,
                    "window_title": window.title,
                    "window_box": list(window.box),
                    "viewport_box": list(viewport),
                    "chat_box": list(chat_box),
                    "skill_region_source": "shop_hud" if skill_hud_anchor else "relative_fallback",
                    "skill_hud_anchor": list(skill_hud_anchor or []),
                    "stream_device_type": stream_device_type,
                    "stream_device_label": stream_device_label if device_confirmed else "正在确认直播设备",
                    "stream_device_confirmed": device_confirmed,
                    "stream_content_width": width,
                    "stream_content_height": height,
                    "stream_content_resolution": f"{width}×{height}",
                    "stream_device_aspect": device_measurement["aspect"],
                    "stream_device_confidence": device_measurement["confidence"],
                    "stream_coordinate_profile": stream_coordinate_profile,
                    "stream_coordinate_label": stream_coordinate_label if coordinate_confirmed else "正在标定坐标",
                    "stream_coordinate_confirmed": coordinate_confirmed,
                    "stream_device_contrary_frames": device_measurement["contrary_device_frames"],
                    "stream_viewport_mode": viewport_mode,
                    "stream_focus_header_removed": removed_focus_header,
                    "capture_source": source_name,
                    "visible_similarity": round(visible_similarity, 3),
                    "preview_jpeg": preview_buffer.getvalue(),
                    "frame_jpeg": full_buffer.getvalue(),
                    "reason": status,
                })
                self.msleep(int(self.interval_seconds * 1000))
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
