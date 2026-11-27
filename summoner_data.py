"""Wild Rift 7.2 召唤师技能名称、OCR 别名和基础冷却数据。"""

from __future__ import annotations


DATA_VERSION = "Wild Rift 7.2 / 2026-07-12"

# 常规峡谷为面板默认模式。惩戒是充能技能，不能只用一个普通倒计时描述。
SPELL_DATA = {
    "闪现": {
        "key": "flash",
        "english": "Flash",
        "aliases": ["闪现", "闪观", "内现", "閃現", "Flash", "フラッシュ"],
        "base_cooldown_seconds": 150,
        "mode": "standard",
    },
    "幽灵疾步": {
        "key": "ghost",
        "english": "Ghost",
        "aliases": ["幽灵疾步", "疾跑", "幽靈疾步", "鬼步", "Ghost", "ゴースト"],
        "base_cooldown_seconds": 90,
        "mode": "standard",
    },
    "治疗术": {
        "key": "heal",
        "english": "Heal",
        "aliases": ["治疗术", "治疗", "治療術", "治療", "Heal", "ヒール"],
        "base_cooldown_seconds": 100,
        "mode": "standard",
    },
    "屏障": {
        "key": "barrier",
        "english": "Barrier",
        "aliases": ["屏障", "护盾", "護盾", "光盾", "Barrier", "バリア"],
        "base_cooldown_seconds": 100,
        "mode": "standard",
    },
    "虚弱": {
        "key": "exhaust",
        "english": "Exhaust",
        "aliases": ["虚弱", "虛弱", "衰竭", "Exhaust", "イグゾースト"],
        "base_cooldown_seconds": 100,
        "mode": "standard",
    },
    "净化": {
        "key": "cleanse",
        "english": "Cleanse",
        "aliases": ["净化", "净化术", "淨化", "淨化術", "Cleanse", "クレンズ"],
        "base_cooldown_seconds": 110,
        "mode": "standard",
    },
    "点燃": {
        "key": "ignite",
        "english": "Ignite",
        "aliases": ["点燃", "點燃", "引燃", "Ignite", "イグナイト"],
        "base_cooldown_seconds": 100,
        "mode": "standard",
    },
    "惩戒": {
        "key": "smite",
        "english": "Smite",
        "aliases": ["惩戒", "懲戒", "重击", "重擊", "蓝惩", "藍懲", "寒冰惩戒", "寒冰懲戒", "Smite", "スマイト"],
        "base_cooldown_seconds": 10,
        "charge_recharge_seconds": 45,
        "max_charges": 2,
        "mode": "standard",
    },
    "传送": {
        "key": "teleport",
        "english": "Teleport",
        "aliases": ["传送", "传送术", "傳送", "傳送術", "TP", "Teleport", "テレポート"],
        "base_cooldown_seconds": 150,
        "mode": "standard",
    },
    # 极地大乱斗专属，不混入常规峡谷面板。
    "清晰术": {
        "key": "clarity",
        "english": "Clarity",
        "aliases": ["清晰术", "清晰", "清晰術", "Clarity", "クラリティ"],
        "base_cooldown_seconds": 90,
        "mode": "aram",
    },
    "标记": {
        "key": "mark",
        "english": "Mark",
        "aliases": ["标记", "標記", "雪球", "Mark", "マーク"],
        "base_cooldown_seconds": 40,
        "dash_reduction_ratio": 0.25,
        "mode": "aram",
    },
    "冲刺": {
        "key": "dash",
        "english": "Dash",
        "aliases": ["冲刺", "衝刺", "突进", "突進", "Dash", "ダッシュ"],
        "base_cooldown_seconds": 0,
        "mode": "aram",
    },
}


DATA_SOURCES = (
    "https://wildrift.leagueoflegends.com/en-gb/news/game-updates/wild-rift-patch-notes-6-0/",
    "https://wildrift.leagueoflegends.com/en-us/news/game-updates/wild-rift-patch-notes-6-0d/",
    "https://wildrift.leagueoflegends.com/en-us/news/game-updates/wild-rift-patch-5-1d/",
    "https://wildrift.leagueoflegends.com/en-gb/news/game-updates/wild-rift-patch-notes-3-1/",
    "https://wildrift.leagueoflegends.com/en-us/news/game-updates/wild-rift-patch-notes-6-2b/",
    "https://wildrifter.com/spells",
)


def spell_alias_map(include_aram: bool = True) -> dict[str, list[str]]:
    return {
        name: list(data["aliases"])
        for name, data in SPELL_DATA.items()
        if include_aram or data["mode"] == "standard"
    }


def spell_cooldown(name: str) -> int | None:
    data = SPELL_DATA.get(name)
    return data.get("base_cooldown_seconds") if data else None


def standard_spells() -> dict[str, dict]:
    return {name: dict(data) for name, data in SPELL_DATA.items() if data["mode"] == "standard"}
