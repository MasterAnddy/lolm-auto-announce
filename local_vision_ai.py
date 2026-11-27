"""OpenAI-compatible 本地视觉模型候选接口。

模型输出只会经过校验后作为候选返回；本模块不导入 Qt，也不操作 GUI、
倒计时或任何业务状态。
"""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from hero_data import champions
from summoner_data import spell_alias_map


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "local_ai_config.json"
REFERENCE_HERO_DATA = ROOT / "data" / "hero_data.json"
LANES = ("TOP", "JG", "MID", "ADC", "SUP")
ALLOWED_SCREEN_TYPES = {"loading_screen", "in_game_scoreboard", "unknown"}

DEFAULT_CONFIG = {
    "enabled": True,
    "endpoint": "http://127.0.0.1:11434/v1",
    "model": "qwen3-vl:8b",
    "timeout_seconds": 60,
}


class LocalAIError(RuntimeError):
    """本地视觉 AI 错误，可附带可用性诊断状态。"""

    def __init__(
        self,
        message: str,
        *,
        status: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.detail = dict(detail or {})


def _normalize(value: object) -> str:
    return re.sub(
        r"[^0-9a-z\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff]",
        "",
        str(value or "").lower(),
    )


def _confidence(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _hero_catalog() -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    by_id = {hero["english"]: hero for hero in champions()}
    aliases: dict[str, str] = {}
    for hero in by_id.values():
        values = {
            hero["english"], hero.get("english_name", ""), hero["chinese"],
            hero.get("cn_chinese", ""), hero.get("traditional_chinese", ""),
            hero.get("japanese", ""), *hero.get("aliases", ()),
        }
        for value in values:
            normalized = _normalize(value)
            if normalized:
                aliases.setdefault(normalized, hero["english"])
    try:
        reference = json.loads(REFERENCE_HERO_DATA.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        reference = {}
    if isinstance(reference, dict):
        for formal_name, info in reference.items():
            if not isinstance(info, dict):
                continue
            icon_id = Path(str(info.get("icon", ""))).stem
            if icon_id not in by_id:
                continue
            values = {
                formal_name,
                str(info.get("source_name", "")),
                *(str(value) for value in info.get("aliases", ()) if value),
            }
            for value in values:
                normalized = _normalize(value)
                if normalized:
                    aliases.setdefault(normalized, icon_id)
    return aliases, by_id


HERO_ALIASES, HERO_BY_ID = _hero_catalog()


def match_catalog_hero(value: object) -> dict[str, str] | None:
    normalized = _normalize(value)
    if not normalized:
        return None
    hero_id = HERO_ALIASES.get(normalized)
    if hero_id is None and len(normalized) >= 3:
        candidates = {
            candidate_id
            for alias, candidate_id in HERO_ALIASES.items()
            if len(alias) >= 3 and (alias in normalized or normalized in alias)
        }
        if len(candidates) == 1:
            hero_id = next(iter(candidates))
    hero = HERO_BY_ID.get(hero_id or "")
    if not hero:
        return None
    return {"english": hero["english"], "chinese": hero["chinese"]}


SPELL_ALIASES = {
    canonical: tuple(aliases)
    for canonical, aliases in spell_alias_map(include_aram=True).items()
}


def normalize_spell(value: object) -> str | None:
    normalized = _normalize(value)
    for canonical, aliases in SPELL_ALIASES.items():
        if any(_normalize(alias) in normalized for alias in aliases):
            return canonical
    return None


class LocalVisionAIClient:
    def __init__(self, config_path: Path = CONFIG_PATH):
        self.config_path = Path(config_path)
        self.lock = threading.Lock()
        self._availability_until = 0.0
        self._availability = False
        self._availability_detail: dict[str, Any] = {
            "status": "disabled",
            "message": "本地视觉 AI 尚未配置",
        }
        self.config = self.load_config()

    def load_config(self) -> dict[str, Any]:
        config = dict(DEFAULT_CONFIG)
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict):
            config.update(payload)
        config["enabled"] = bool(config.get("enabled", True))
        config["endpoint"] = str(config.get("endpoint", "")).strip().rstrip("/")
        config["model"] = str(config.get("model", "")).strip()
        try:
            config["timeout_seconds"] = max(3, min(120, int(config.get("timeout_seconds", 60))))
        except (TypeError, ValueError):
            config["timeout_seconds"] = 60
        self._validate_local_url(config["endpoint"])
        self.config = config
        self._availability_until = 0.0
        self._availability = False
        self._availability_detail = {
            "status": "disabled",
            "message": "本地视觉 AI 已关闭或配置不完整",
            "endpoint": config["endpoint"],
            "model": config["model"],
        }
        return dict(config)

    @property
    def configured(self) -> bool:
        return bool(
            self.config.get("enabled")
            and self.config.get("endpoint")
            and self.config.get("model")
        )

    def availability_status(self, *, force: bool = False) -> dict[str, Any]:
        """返回 disabled/endpoint_unreachable/model_missing/ready 之一。

        探测结果会短暂缓存；调用方可读取明确原因，而 ``available()`` 继续
        提供原有布尔接口。
        """
        if not self.configured:
            detail = {
                "status": "disabled",
                "message": (
                    "本地视觉 AI 已在 local_ai_config.json 中关闭"
                    if not self.config.get("enabled")
                    else "本地视觉 AI 配置不完整，请检查 endpoint 和 model"
                ),
                "endpoint": self.config.get("endpoint", ""),
                "model": self.config.get("model", ""),
            }
            self._availability = False
            self._availability_detail = detail
            self._availability_until = time.monotonic() + 30.0
            return dict(detail)
        now = time.monotonic()
        if not force and now < self._availability_until:
            return dict(self._availability_detail)
        request = urllib.request.Request(
            self._endpoint("models"),
            headers={"Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=1.5) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
            models = {
                str(item.get("id", ""))
                for item in payload.get("data", [])
                if isinstance(item, dict)
            }
            model = self.config["model"]
            if model in models or f"{model}:latest" in models:
                detail = {
                    "status": "ready",
                    "message": f"本地视觉 AI 已就绪：{model}",
                    "endpoint": self.config["endpoint"],
                    "model": model,
                }
            else:
                detail = {
                    "status": "model_missing",
                    "message": (
                        f"已连接本地 Ollama，但缺少模型 {model}；"
                        f"请运行：ollama pull {model}"
                    ),
                    "endpoint": self.config["endpoint"],
                    "model": model,
                    "available_models": sorted(name for name in models if name),
                }
        except Exception as exc:
            detail = {
                "status": "endpoint_unreachable",
                "message": (
                    f"无法连接本地 Ollama 服务（{self.config['endpoint']}）；"
                    "请先安装并启动 Ollama"
                ),
                "endpoint": self.config["endpoint"],
                "model": self.config["model"],
                "error_type": type(exc).__name__,
            }
        self._availability_detail = detail
        self._availability = detail["status"] == "ready"
        self._availability_until = now + (5.0 if self._availability else 30.0)
        return dict(detail)

    def available(self, *, force: bool = False) -> bool:
        return self.availability_status(force=force)["status"] == "ready"

    def _require_available(self) -> None:
        detail = self.availability_status()
        if detail["status"] == "ready":
            return
        raise LocalAIError(
            str(detail["message"]),
            status=str(detail["status"]),
            detail=detail,
        )

    def analyze_match_image(
        self,
        image: Image.Image,
        *,
        expected_screen_type: str,
        enemy_side: str,
        operator_confirmed: bool = False,
    ) -> dict[str, Any]:
        self._require_available()
        confirmed_instruction = (
            f"操作者已经确认这是 {expected_screen_type}，输入图只包含传统算法裁出的敌方五人区域。"
            f"screen_type 必须返回 {expected_screen_type}，enemy_side 返回 single_team；"
            "必须从左到右检查全部五张卡，并把第1到第5张依次放入 lanes 的 TOP、JG、MID、ADC、SUP。"
            "TOP/JG/MID/ADC/SUP 五个键必须全部位于 lanes 对象内部，禁止放到根对象。"
            if operator_confirmed else
            ""
        )
        prompt = (
            "你正在分析 Wild Rift 已裁剪的敌方五人 loading screen 或游戏内计分板。"
            "输入已经由传统算法裁剪，禁止再选择另一半画面。根据英雄头像和可见文字识别五路；"
            "不要把玩家昵称当英雄，不确定时 hero 返回 null。召唤师技能只作为候选；不要根据英雄或分路猜。"
            "只返回 JSON 对象，不要 Markdown："
            '{"screen_type":"loading_screen"|"in_game_scoreboard"|"unknown",'
            '"enemy_side":"left"|"right"|"top"|"bottom"|"single_team",'
            '"confidence":0到1,"lanes":{'
            '"TOP":{"hero":string|null,"hero_confidence":0到1,"summoner_spells":'
            '[{"name":string,"confidence":0到1}]},'
            '"JG":{"hero":string|null,"hero_confidence":0到1,"summoner_spells":[]},'
            '"MID":{"hero":string|null,"hero_confidence":0到1,"summoner_spells":[]},'
            '"ADC":{"hero":string|null,"hero_confidence":0到1,"summoner_spells":[]},'
            '"SUP":{"hero":string|null,"hero_confidence":0到1,"summoner_spells":[]}},'
            '"explanation":string}。'
            f"{confirmed_instruction}"
            f"传统算法预期 screen_type={expected_screen_type}，enemy_side={enemy_side}；它们只是提示，"
            + ("操作者确认优先，不要改判为另一种画面。" if operator_confirmed else "若画面证据冲突可返回 unknown。")
        )
        raw = self._request_json(image, prompt, 1600)
        return self._validate_match_result(raw)

    def analyze_chat_image(self, image: Image.Image) -> dict[str, Any]:
        self._require_available()
        prompt = (
            "你只读取这张 Wild Rift 聊天/信号 ROI，不要分析 ROI 外不存在的内容。"
            "逐行读取召唤师技能提示。格式通常是‘玩家名（发信号者英雄）：目标英雄－技能’；"
            "括号里的英雄只是发信号者，绝对不能作为目标英雄。只提取右括号后、技能名称左侧的目标英雄；"
            "如果目标英雄没有读清就返回 null，不要用括号内英雄补全。环境提示如传送门、增益、复活或终极技能不是召唤师技能。"
            "即使 OCR 文本很模糊，也要检查画面中红色敌方英雄名后面的技能名；"
            "只在画面确实是敌方召唤师技能提示时返回结果。提取最新可见的目标英雄和召唤师技能提示；"
            "不确定返回 null。只返回 JSON："
            '{"hero":string|null,"hero_confidence":0到1,"spell":string|null,'
            '"spell_confidence":0到1,"confidence":0到1,"raw_text":string,"explanation":string}。'
        )
        raw = self._request_json(image, prompt, 320)
        hero = match_catalog_hero(raw.get("hero"))
        spell = normalize_spell(raw.get("spell"))
        return {
            "hero": hero,
            "hero_confidence": _confidence(raw.get("hero_confidence")) if hero else 0.0,
            "spell": spell,
            "spell_confidence": _confidence(raw.get("spell_confidence")) if spell else 0.0,
            "confidence": _confidence(raw.get("confidence")),
            "raw_text": str(raw.get("raw_text", "")),
            "explanation": str(raw.get("explanation", "")),
            "raw_model_result": raw,
        }

    def _validate_match_result(self, raw: dict[str, Any]) -> dict[str, Any]:
        screen_type = str(raw.get("screen_type", "unknown")).strip().lower()
        if screen_type not in ALLOWED_SCREEN_TYPES:
            screen_type = "unknown"
        enemy_side = str(raw.get("enemy_side", "")).strip().lower()
        if enemy_side not in {"left", "right", "top", "bottom", "single_team"}:
            enemy_side = "unknown"
        raw_lanes = raw.get("lanes", {})
        if isinstance(raw_lanes, list):
            raw_lanes = {
                str(item.get("lane", "")).upper(): item
                for item in raw_lanes if isinstance(item, dict)
            }
        if not isinstance(raw_lanes, dict):
            raw_lanes = {}
        else:
            raw_lanes = dict(raw_lanes)
        # Some local models occasionally close ``lanes`` too early and emit
        # JG/MID/... at the JSON root. Recover those structurally valid lane
        # objects instead of silently discarding otherwise useful candidates.
        for lane in LANES:
            if lane not in raw_lanes and isinstance(raw.get(lane), dict):
                raw_lanes[lane] = raw[lane]
        lanes = {}
        for lane in LANES:
            lane_raw = raw_lanes.get(lane, {})
            if not isinstance(lane_raw, dict):
                lane_raw = {}
            hero = match_catalog_hero(lane_raw.get("hero"))
            spells = []
            raw_spells = lane_raw.get("summoner_spells", lane_raw.get("spells", []))
            if isinstance(raw_spells, list):
                for item in raw_spells:
                    item = item if isinstance(item, dict) else {"name": item}
                    spell = normalize_spell(item.get("name"))
                    if spell and spell not in {entry["name"] for entry in spells}:
                        spells.append({"name": spell, "confidence": _confidence(item.get("confidence"))})
            lanes[lane] = {
                "hero": hero,
                "hero_confidence": _confidence(lane_raw.get("hero_confidence")) if hero else 0.0,
                "summoner_spells": spells[:2],
            }
        # 同一英雄不能占两个位置；只保留该英雄置信度最高的一路，其余清空。
        occurrences: dict[str, list[str]] = {}
        for lane, data in lanes.items():
            hero = data.get("hero") or {}
            hero_id = hero.get("english") if isinstance(hero, dict) else ""
            if hero_id:
                occurrences.setdefault(str(hero_id), []).append(lane)
        for duplicate_lanes in occurrences.values():
            if len(duplicate_lanes) < 2:
                continue
            keep = max(duplicate_lanes, key=lambda lane: lanes[lane]["hero_confidence"])
            for lane in duplicate_lanes:
                if lane != keep:
                    lanes[lane]["hero"] = None
                    lanes[lane]["hero_confidence"] = 0.0
                    lanes[lane]["summoner_spells"] = []
        return {
            "screen_type": screen_type,
            "enemy_side": enemy_side,
            "confidence": _confidence(raw.get("confidence")),
            "lanes": lanes,
            "explanation": str(raw.get("explanation", "")),
            "raw_model_result": raw,
        }

    def _request_json(self, image: Image.Image, prompt: str, max_tokens: int) -> dict[str, Any]:
        payload = {
            "model": self.config["model"],
            "temperature": 0,
            # qwen3-vl enables reasoning by default in Ollama.  This request only
            # needs compact candidate JSON, so disable reasoning to avoid spending
            # most of the 60-second timeout on an invisible reasoning trace.
            "reasoning_effort": "none",
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": self._image_data_url(image)}},
                ],
            }],
        }
        request = urllib.request.Request(
            self._endpoint("chat/completions"),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with self.lock:
                with urllib.request.urlopen(
                    request, timeout=int(self.config["timeout_seconds"])
                ) as response:
                    response_payload = json.loads(response.read().decode("utf-8", "replace"))
        except Exception as exc:
            raise LocalAIError(self._safe_error(exc)) from exc
        try:
            message = response_payload["choices"][0]["message"]
            content = message.get("content") or message.get("reasoning") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LocalAIError("本地 AI 返回缺少 choices[0].message") from exc
        stripped = str(content).strip()
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise LocalAIError(f"本地 AI 必须只返回一个 JSON 对象：{exc}") from exc
        if not isinstance(parsed, dict):
            raise LocalAIError("本地 AI JSON 必须是对象")
        return parsed

    def _endpoint(self, suffix: str) -> str:
        return f"{self.config['endpoint'].rstrip('/')}/{suffix.lstrip('/')}"

    @staticmethod
    def _validate_local_url(endpoint: str) -> None:
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise LocalAIError("本地 AI Endpoint 必须是有效 HTTP URL")
        if parsed.hostname.lower() == "localhost":
            return
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError as exc:
            raise LocalAIError("本地 AI 只允许 localhost 或私有 IP") from exc
        if not (address.is_loopback or address.is_private):
            raise LocalAIError("本地 AI Endpoint 不允许公网地址")

    @staticmethod
    def _image_data_url(image: Image.Image) -> str:
        rgb = image.convert("RGB")
        if max(rgb.size) > 1280:
            scale = 1280 / max(rgb.size)
            rgb = rgb.resize(
                (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))),
                Image.Resampling.LANCZOS,
            )
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=88, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        if isinstance(exc, urllib.error.HTTPError):
            return f"本地 AI 请求失败：HTTP {exc.code}"
        if isinstance(exc, urllib.error.URLError):
            return f"本地 AI 请求失败：{exc.reason}"
        return f"本地 AI 请求失败：{type(exc).__name__}: {exc}"
