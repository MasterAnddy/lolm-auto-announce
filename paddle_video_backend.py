"""OpenCV + PaddleOCR 的单图 / 视频召唤师技能识别后端（Python 3.12）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# 模型已经安装在本机时跳过远端源连通性探测，可减少启动等待。
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from paddleocr import PaddleOCR

from spell_parser import match_hero_fragment, parse_spell_text, vote_all_results
from opencv_templates import match_templates


# 左侧小地图下方消息区。使用相对坐标可兼容不同分辨率和黑边。
REGION_RATIOS = (0.0, 0.36, 0.40, 0.52)


SUPPORTED_LANGUAGES = {"ch", "chinese_cht", "en", "japan"}


def create_ocr(language: str = "ch") -> PaddleOCR:
    language = language if language in SUPPORTED_LANGUAGES else "ch"
    return PaddleOCR(
        lang=language,
        ocr_version="PP-OCRv5",
        device="cpu",
        text_detection_model_name="PP-OCRv5_mobile_det",
        # 默认的 PP-OCRv5 中文/繁中/日文流水线会自动选择 server_rec。
        # 游戏 UI 是小块 ROI，统一使用同时包含中、繁、英、日字符的 mobile_rec。
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        # Paddle 3.3 在部分 Windows CPU 上启用 oneDNN 会触发 PIR 属性错误。
        enable_mkldnn=False,
    )


def _payload(row) -> dict:
    try:
        return {
            "texts": list(row["rec_texts"]),
            "scores": list(row["rec_scores"]),
            "boxes": np.asarray(row["rec_boxes"]).tolist(),
        }
    except Exception:
        payload = getattr(row, "json", {})
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            payload = json.loads(payload)
        data = payload.get("res", payload) if isinstance(payload, dict) else {}
        return {
            "texts": data.get("rec_texts", []),
            "scores": data.get("rec_scores", []),
            "boxes": data.get("rec_boxes", []),
        }


def extract_entries(result, scale: float = 1.0) -> list[dict]:
    entries = []
    for row in result:
        data = _payload(row)
        texts, scores, boxes = data["texts"], data["scores"], data["boxes"]
        for index, text in enumerate(texts):
            text = str(text).strip()
            if not text:
                continue
            score = float(scores[index]) if index < len(scores) else 0.0
            box = boxes[index] if index < len(boxes) else [0, 0, 0, 0]
            if len(box) != 4:
                continue
            x1, y1, x2, y2 = (float(value) / scale for value in box)
            entries.append({
                "text": text,
                "ocr_score": score,
                "box": [x1, y1, x2, y2],
                "x": (x1 + x2) / 2,
                "y": (y1 + y2) / 2,
                "height": max(1.0, y2 - y1),
            })
    return entries


def group_entries(entries: list[dict]) -> list[dict]:
    """按纵坐标分行，再按横坐标拼接同一行被拆开的 OCR 框。"""
    groups: list[list[dict]] = []
    for entry in sorted(entries, key=lambda item: (item["y"], item["x"])):
        best_group = None
        best_distance = float("inf")
        for group in groups:
            center = sum(item["y"] for item in group) / len(group)
            typical_height = max(item["height"] for item in group)
            distance = abs(entry["y"] - center)
            # 已还原到直播原尺寸的字框不能再套固定像素下限；小直播的
            # 相邻提示基线可能仅相隔 8px，否则会把两名英雄拼进同一行。
            if distance <= 0.55 * max(typical_height, entry["height"]) and distance < best_distance:
                best_group, best_distance = group, distance
        if best_group is None:
            groups.append([entry])
        else:
            best_group.append(entry)

    lines = []
    for group in groups:
        ordered = sorted(group, key=lambda item: item["box"][0])
        x1 = min(item["box"][0] for item in ordered)
        y1 = min(item["box"][1] for item in ordered)
        x2 = max(item["box"][2] for item in ordered)
        y2 = max(item["box"][3] for item in ordered)
        joined_text = ""
        for item in ordered:
            item_text = str(item["text"])
            if (
                joined_text and item_text and
                joined_text[-1].isascii() and joined_text[-1].isalnum() and
                item_text[0].isascii() and item_text[0].isalnum()
            ):
                joined_text += " "
            joined_text += item_text
        lines.append({
            "text": joined_text,
            "ocr_score": sum(item["ocr_score"] for item in ordered) / len(ordered),
            "box": [x1, y1, x2, y2],
            "x": (x1 + x2) / 2,
            "y": (y1 + y2) / 2,
            "height": max(1.0, y2 - y1),
        })
    return sorted(lines, key=lambda item: item["y"])


def normal_variants(region: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
    # 常规画面先用较小倍率跑一次；只有结果不确定时才使用第二个增强版本。
    fast_scale = 1.2
    enlarged = cv2.resize(region, None, fx=fast_scale, fy=fast_scale, interpolation=cv2.INTER_CUBIC)
    retry_scale = 1.6
    retry = cv2.resize(region, None, fx=retry_scale, fy=retry_scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(retry, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    sharpened = cv2.addWeighted(clahe, 1.8, cv2.GaussianBlur(clahe, (0, 0), 1.2), -0.8, 0)
    return [
        ("paddleocr_fast_color", enlarged, fast_scale),
        ("paddleocr_contour_retry", cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR), retry_scale),
    ]


def red_variant(region: np.ndarray) -> tuple[np.ndarray, float]:
    """把敌方红色文字转成 Paddle 更容易读取的黑字白底。"""
    blue, green, red = cv2.split(region.astype(np.int16))
    color_score = red - np.maximum(green, blue)
    soft = np.where(
        (color_score > 10) & (red > 70),
        np.clip(color_score * 3 + 80, 0, 255),
        0,
    ).astype(np.uint8)
    scale = 3.0
    enlarged = cv2.resize(soft, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(cv2.bitwise_not(enlarged), cv2.COLOR_GRAY2BGR), scale


def _line_candidates(entries: list[dict]) -> list[dict]:
    # 通常 Paddle 一个框就是一整条提示；同时加入分组结果以兼容被拆框的文字。
    candidates = [*entries, *group_entries(entries)]
    unique = []
    seen = set()
    for line in candidates:
        key = (line["text"], round(line["y"] / 4))
        if key not in seen:
            seen.add(key)
            unique.append(line)
    return unique


def _previous_line_hero(
    spell_line: dict,
    logical_lines: list[dict],
    language: str | None = None,
) -> tuple[dict, dict] | None:
    """处理目标英雄在上一行末尾、技能单独换到下一行的提示。"""
    previous_lines = sorted(
        (line for line in logical_lines if line["y"] < spell_line["y"]),
        key=lambda line: line["y"],
        reverse=True,
    )
    for previous in previous_lines[:2]:
        center_gap = spell_line["y"] - previous["y"]
        allowed_gap = max(28.0, 1.8 * max(spell_line["height"], previous["height"]))
        if center_gap > allowed_gap:
            continue
        text = previous["text"].replace("(", "（").replace(")", "）")
        # 括号内是标记者英雄，只允许使用右括号之后的尾部文字。
        if "）" in text:
            text = text.rsplit("）", 1)[1]
        text = text.strip("-—－_·.。:：一丨")
        if not text:
            continue
        matched = match_hero_fragment(text, minimum=0.72, language=language)
        if matched:
            return matched, previous
    return None


def _normalized_character_positions(text: str) -> tuple[str, list[int]]:
    """Return parser-normalized text and its character positions in ``text``.

    Paddle sometimes joins the sender, target hero and spell into one OCR box.
    The parser's ``hero_ocr`` value refers to its whitespace-free normalized
    string, while the color crop needs an x position in the original box.  The
    small position map lets the two agree without assuming fixed-width glyphs.
    """
    normalized: list[str] = []
    positions: list[int] = []
    for index, character in enumerate(text):
        if character.isspace():
            continue
        replacement = {"(": "（", ")": "）"}.get(character, character).lower()
        for value in replacement:
            normalized.append(value)
            positions.append(index)
    return "".join(normalized), positions


def _line_has_enemy_red(region: np.ndarray, line: dict, event: dict | None = None) -> bool:
    """Judge the target text after the sender, not the whole notification.

    A line is normally ``player (their hero): target hero - spell``.  The
    sender name can contain warm/red pixels even when the target is an ally.
    Counting the whole line therefore made allied cyan Flash pings look red.
    Restrict the decision to the text after the closing parenthesis and require
    red to dominate cyan in that target segment.
    """
    height, width = region.shape[:2]
    x1, y1, x2, y2 = line["box"]
    margin = max(2, int(line.get("height", 8) * 0.20))
    left = max(0, int(x1) - margin)
    top = max(0, int(y1) - margin)
    right = min(width, int(x2) + margin)
    bottom = min(height, int(y2) + margin)
    crop = region[top:bottom, left:right]
    if crop.size == 0:
        return False

    text = str(line.get("text") or "")
    target_ratio = None
    hero_fragment = str((event or {}).get("hero_ocr") or "").strip()
    if hero_fragment:
        normalized_text, positions = _normalized_character_positions(text)
        normalized_hero, _unused = _normalized_character_positions(hero_fragment)
        target_index = normalized_text.rfind(normalized_hero)
        if target_index >= 0 and positions and len(text) > 1:
            original_index = positions[min(target_index, len(positions) - 1)]
            # Retain a little room before the estimated first target glyph so
            # anti-aliased red pixels at its left edge are not clipped.
            target_ratio = original_index / len(text) - 0.035

    closing = max(text.rfind("）"), text.rfind(")"))
    if target_ratio is None and closing >= 0 and len(text) > 1:
        # OCR boxes are not perfectly uniform by glyph, so retain a small part
        # before the estimated target start rather than clipping the first
        # target character.
        target_ratio = (closing + 1) / len(text) - 0.04
    if target_ratio is not None:
        target_ratio = max(0.08, min(0.88, target_ratio))
        target_left = min(crop.shape[1] - 1, int(crop.shape[1] * target_ratio))
        crop = crop[:, target_left:]
    if crop.size == 0:
        return False

    blue, green, red = cv2.split(crop.astype(np.int16))
    red_mask = (red > 75) & (red - green > 16) & (red - blue > 12)
    cyan_mask = (green > 70) & (blue > 70) & (np.minimum(green, blue) - red > 10)
    red_count = int(np.count_nonzero(red_mask))
    cyan_count = int(np.count_nonzero(cyan_mask))
    required = max(5, int(line.get("height", 8) * 0.30))
    return red_count >= required and red_count > max(3, cyan_count * 1.15)


def _parse_lines(
    entries: list[dict],
    source: str,
    color_region: np.ndarray | None = None,
    language: str | None = None,
) -> tuple[list[dict], list[str]]:
    parsed = []
    raw = []
    logical_lines = group_entries(entries)
    for line in _line_candidates(entries):
        raw.append(line["text"])
        event = parse_spell_text(line["text"], language)
        if not event:
            continue
        color_line = line
        if not event.get("english"):
            previous_match = _previous_line_hero(line, logical_lines, language)
            if previous_match:
                hero, previous = previous_match
                color_line = previous
                event.update({
                    "hero": hero["hero"],
                    "english": hero["english"],
                    "hero_score": hero["hero_score"],
                    "hero_ocr": hero["hero_ocr"],
                    "score": min(event.get("spell_score", event.get("score", 0.0)), hero["hero_score"]),
                    "raw": f"{previous['text']} ↵ {line['text']}",
                    "source": f"{source}+wrapped_line",
                })
        event.update({
            "line_y": line["y"],
            "line_height": line["height"],
            "line_box": line["box"],
            "ocr_confidence": line["ocr_score"],
            "source": event.get("source", source),
            "enemy_red": (
                _line_has_enemy_red(color_region, color_line, event)
                if color_region is not None else False
            ),
        })
        event.setdefault("hero_score", 0.0)
        event.setdefault("spell_score", event.get("score", 0.0))
        parsed.append(event)
    return parsed, raw


def _red_heroes(
    region: np.ndarray,
    ocr: PaddleOCR,
    language: str | None = None,
) -> list[dict]:
    variant, scale = red_variant(region)
    entries = extract_entries(ocr.predict(variant), scale)
    heroes = []
    for line in _line_candidates(entries):
        matched = match_hero_fragment(line["text"], language=language)
        if matched:
            matched.update({
                "line_y": line["y"],
                "line_height": line["height"],
                "ocr_confidence": line["ocr_score"],
                "raw": line["text"],
            })
            heroes.append(matched)
    return heroes


def _attach_red_heroes(events: list[dict], red_heroes: list[dict]) -> None:
    for event in events:
        if event.get("english"):
            continue
        nearest = None
        for hero in red_heroes:
            distance = abs(hero["line_y"] - event["line_y"])
            tolerance = max(12.0, 0.75 * max(hero["line_height"], event["line_height"]))
            if distance <= tolerance and (nearest is None or distance < nearest[0]):
                nearest = (distance, hero)
        if nearest:
            hero = nearest[1]
            event.update({
                "hero": hero["hero"],
                "english": hero["english"],
                "hero_score": hero["hero_score"],
                "hero_ocr": hero["hero_ocr"],
                "score": min(event.get("spell_score", 0.0), hero["hero_score"]),
                "source": f"{event['source']}+red_hero_enhancement",
                "enemy_red": True,
            })


def _same_line(first: dict, second: dict) -> bool:
    # 与分行规则一样按字高缩放，保留小画面相邻两行的同技能提示。
    tolerance = 0.45 * max(first["line_height"], second["line_height"])
    return abs(first["line_y"] - second["line_y"]) <= tolerance


def consolidate_events(events: list[dict]) -> list[dict]:
    """跨预处理变体去重；不同纵坐标的相同技能仍保留为两条。"""
    consolidated = []
    for event in sorted(events, key=lambda item: (item["line_y"], -item.get("score", 0.0))):
        existing_index = next((
            index for index, existing in enumerate(consolidated)
            if existing["spell"] == event["spell"] and _same_line(existing, event)
        ), None)
        if existing_index is None:
            consolidated.append(event)
            continue
        existing = consolidated[existing_index]
        event_rank = (
            bool(event.get("enemy_red")), bool(event.get("english")),
            event.get("score", 0.0), event.get("ocr_confidence", 0.0),
        )
        existing_rank = (
            bool(existing.get("enemy_red")), bool(existing.get("english")),
            existing.get("score", 0.0), existing.get("ocr_confidence", 0.0),
        )
        if event_rank > existing_rank:
            consolidated[existing_index] = event
    return sorted(consolidated, key=lambda item: item["line_y"])


def scan_region(
    region: np.ndarray,
    ocr: PaddleOCR,
    language: str | None = None,
) -> tuple[list[dict], list[str]]:
    parsed = []
    raw = []
    variants = normal_variants(region)
    for index, (name, variant, scale) in enumerate(variants):
        entries = extract_entries(ocr.predict(variant), scale)
        variant_events, variant_raw = _parse_lines(entries, name, region, language)
        parsed.extend(variant_events)
        raw.extend(variant_raw)
        current = consolidate_events(parsed)
        # 首遍已经得到高可信的逐行结果时立即结束，避免固定再跑一次大图 OCR。
        if index == 0 and current and all(
            event.get("english")
            and event.get("hero_score", 0.0) >= 0.80
            and event.get("spell_score", 0.0) >= 0.80
            for event in current
        ):
            return current, list(dict.fromkeys(text for text in raw if text.strip()))

    # 只有出现“技能读到了、目标英雄没读到”时才增加一次红色通道 OCR。
    if any(not event.get("english") for event in parsed):
        _attach_red_heroes(parsed, _red_heroes(region, ocr, language))
    return consolidate_events(parsed), list(dict.fromkeys(text for text in raw if text.strip()))


def scan_region_fast(
    region: np.ndarray,
    ocr: PaddleOCR,
    language: str | None = None,
) -> tuple[list[dict], list[str]]:
    """直播模式：普通帧只跑一次 OCR；确实读到技能但缺英雄时才追加红字增强。"""
    name, variant, scale = normal_variants(region)[0]
    entries = extract_entries(ocr.predict(variant), scale)
    parsed, raw = _parse_lines(entries, name, region, language)
    parsed = consolidate_events(parsed)
    if any(not event.get("english") for event in parsed):
        _attach_red_heroes(parsed, _red_heroes(region, ocr, language))
    return consolidate_events(parsed), list(dict.fromkeys(text for text in raw if text.strip()))


def crop_message_region(frame: np.ndarray) -> tuple[np.ndarray, list[int]]:
    height, width = frame.shape[:2]
    left, top, right, bottom = REGION_RATIOS
    box = [int(width * left), int(height * top), int(width * right), int(height * bottom)]
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2], box


def read_image(path: str) -> np.ndarray:
    # cv2.imread 在 Windows 上不能稳定读取含中文的路径。
    data = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"无法打开图片：{path}")
    return frame


def scan_image(
    path: str,
    ocr: PaddleOCR | None = None,
    language: str | None = None,
) -> dict:
    frame = read_image(path)
    region, box = crop_message_region(frame)
    events, raw = scan_region(region, ocr or create_ocr(), language)
    return {
        "events": events,
        "raw": " / ".join(raw) if raw else "（未读到文字）",
        "raw_lines": raw,
        "box": box,
    }


def scan_selected_region(
    path: str,
    ocr: PaddleOCR | None = None,
    language: str | None = None,
) -> dict:
    """识别用户已经框选好的消息区域，不再进行二次相对坐标裁剪。"""
    frame = read_image(path)
    height, width = frame.shape[:2]
    events, raw = scan_region(frame, ocr or create_ocr(), language)
    return {
        "events": events,
        "raw": " / ".join(raw) if raw else "（未读到文字）",
        "raw_lines": raw,
        "box": [0, 0, width, height],
    }


def scan_selected_region_fast(
    path: str,
    ocr: PaddleOCR | None = None,
    language: str | None = None,
) -> dict:
    """直播缓存帧的低延迟识别。"""
    frame = read_image(path)
    height, width = frame.shape[:2]
    events, raw = scan_region_fast(frame, ocr or create_ocr(), language)
    return {
        "events": events,
        "raw": " / ".join(raw) if raw else "（未读到文字）",
        "raw_lines": raw,
        "box": [0, 0, width, height],
    }


def scan_directory_text(path: str, ocr: PaddleOCR) -> dict:
    """一次批量读取全部静态 ROI，避免为每个小裁片重复调度流水线。"""
    image_paths = sorted(Path(path).glob("*.png"))
    frames = [read_image(str(image_path)) for image_path in image_paths]
    texts = {}
    confidences = {}
    items = {}
    if not frames:
        return {"texts": texts, "confidences": confidences, "items": items}
    try:
        predictions = list(ocr.predict(frames))
        if len(predictions) != len(frames):
            raise RuntimeError("PaddleOCR 批量结果数量与输入不一致")
        for image_path, row in zip(image_paths, predictions):
            payload = _payload(row)
            texts[image_path.name] = " ".join(
                str(value).strip() for value in payload["texts"] if str(value).strip()
            )
            valid_scores = [float(score) for score in payload["scores"] if float(score) >= 0.0]
            confidences[image_path.name] = (
                sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
            )
            items[image_path.name] = [
                {
                    "text": str(text).strip(),
                    "confidence": float(payload["scores"][index])
                    if index < len(payload["scores"]) else 0.0,
                }
                for index, text in enumerate(payload["texts"])
                if str(text).strip()
            ]
    except Exception:
        # 个别 Paddle/PaddleX 版本不支持 ndarray 列表；只在该兼容分支逐张处理。
        for image_path, frame in zip(image_paths, frames):
            entries = extract_entries(ocr.predict(frame), 1.0)
            lines = group_entries(entries)
            texts[image_path.name] = " ".join(line["text"] for line in lines)
            confidences[image_path.name] = (
                sum(float(entry.get("ocr_score", 0.0)) for entry in entries) / len(entries)
                if entries else 0.0
            )
            items[image_path.name] = [
                {
                    "text": str(entry.get("text", "")),
                    "confidence": float(entry.get("ocr_score", 0.0)),
                }
                for entry in entries if str(entry.get("text", "")).strip()
            ]
    return {"texts": texts, "confidences": confidences, "items": items}


def _emit_votes(voted: list[dict], frame_index: int, emitted: set, events: list[dict]) -> None:
    for event in voted:
        key = (event["hero"], event["spell"])
        if key in emitted:
            continue
        event["frame_index"] = frame_index
        events.append(event)
        emitted.add(key)


def scan_video(
    path: str,
    burst_frames: int = 8,
    frame_step: int = 2,
    language: str = "ch",
    hero_language: str | None = None,
) -> list[dict]:
    ocr = create_ocr(language)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{path}")
    frame_index = 0
    segment_frames: list[list[dict]] = []
    events: list[dict] = []
    emitted_in_segment: set[tuple[str, str]] = set()
    misses = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_index += 1
        if frame_index % frame_step:
            continue
        region, _ = crop_message_region(frame)
        frame_events, _ = scan_region(region, ocr, hero_language)

        if frame_events:
            segment_frames.append(frame_events)
            misses = 0
        elif segment_frames:
            segment_frames.append([])
            misses += 1

        while len(segment_frames) >= burst_frames:
            window = segment_frames[:burst_frames]
            del segment_frames[:burst_frames]
            _emit_votes(
                vote_all_results(window, len(window)),
                frame_index,
                emitted_in_segment,
                events,
            )

        # 提示消失三次采样后结束当前提示段；之后相同事件可以再次输出。
        if misses >= 3:
            if segment_frames:
                _emit_votes(
                    vote_all_results(segment_frames, len(segment_frames)),
                    frame_index,
                    emitted_in_segment,
                    events,
                )
            segment_frames = []
            emitted_in_segment = set()
            misses = 0

    capture.release()
    if segment_frames:
        _emit_votes(
            vote_all_results(segment_frames, len(segment_frames)),
            frame_index,
            emitted_in_segment,
            events,
        )
    return events


def serve() -> None:
    """保持模型常驻，供桌面程序连续发送单图请求。"""
    ocr = None
    current_language = None
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            request_id = request.get("request_id")
            mode = request.get("mode")
            language = request.get("language", "ch")
            language = language if language in SUPPORTED_LANGUAGES else "ch"
            hero_language = str(request.get("hero_language") or "zh-Hans")
            # PP-OCRv5_mobile_rec 本身覆盖简中、繁中、英文和日文；切换界面
            # 语言只影响词库/解析，不重复销毁并加载同一个模型。
            if mode != "template" and ocr is None:
                ocr = create_ocr(language)
                current_language = language
            if mode == "image":
                payload = scan_image(request["path"], ocr, hero_language)
            elif mode == "region":
                payload = scan_selected_region(request["path"], ocr, hero_language)
            elif mode == "region_fast":
                payload = scan_selected_region_fast(request["path"], ocr, hero_language)
            elif mode == "directory":
                payload = scan_directory_text(request["path"], ocr)
            elif mode == "template":
                payload = match_templates(
                    request["path"],
                    request.get("hero_boxes", {}),
                    request.get("spell_boxes", {}),
                    request.get("screen_type", "unknown"),
                )
            elif mode == "warmup":
                payload = {"warmed": True, "language": current_language}
            else:
                raise ValueError("常驻后端不支持该请求模式")
            payload["request_id"] = request_id
        except Exception as exc:
            payload = {"request_id": request.get("request_id"), "error": str(exc)}
        print(json.dumps(payload, ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?")
    parser.add_argument("--image", action="store_true", help="按单张截图识别，而不是读取视频")
    parser.add_argument("--region", action="store_true", help="把输入图片整体视为用户框选的消息区")
    parser.add_argument("--server", action="store_true", help="启动模型常驻的标准输入输出服务")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--lang", choices=sorted(SUPPORTED_LANGUAGES), default="ch")
    parser.add_argument("--hero-lang", default="zh-Hans", help="英雄名称版本/显示语言")
    args = parser.parse_args()
    if args.server:
        serve()
        return
    if not args.input:
        parser.error("缺少图片或视频路径")
    if args.region:
        payload = scan_selected_region(args.input, create_ocr(args.lang), args.hero_lang)
    elif args.image:
        payload = scan_image(args.input, create_ocr(args.lang), args.hero_lang)
    else:
        payload = {
            "events": scan_video(
                args.input, args.frames, args.step, args.lang, args.hero_lang
            )
        }
    # ASCII JSON 避免 Windows 控制台代码页把中文破坏；调用端反序列化后仍是中文。
    print(json.dumps(payload, ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=True))
        sys.exit(1)
