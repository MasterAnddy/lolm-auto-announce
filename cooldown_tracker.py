"""召唤师技能倒计时状态；与 Qt/OCR 解耦，便于可靠测试。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable

from summoner_data import SPELL_DATA


class CooldownTracker:
    """用绝对截止时间跟踪敌方技能，避免界面卡顿造成计时漂移。"""

    def __init__(self, clock: Callable[[], float] | None = None):
        self.clock = clock or time.monotonic
        self.roster: dict[str, dict] = {}
        self.deadlines: dict[tuple[str, str], float] = {}
        self.smite_charges: dict[str, int] = {}
        self.smite_ready_queue: dict[str, list[float]] = {}
        self.smite_lock_deadlines: dict[str, float] = {}

    def set_roster(self, heroes: Iterable[dict]) -> None:
        self.roster = {
            str(hero.get("english", "")): dict(hero)
            for hero in heroes
            if hero.get("english")
        }
        self.clear_all()

    def add_hero(self, hero: dict) -> bool:
        """动态模式下新增一名已识别英雄，不清空其他人的倒计时。"""
        english = str(hero.get("english", ""))
        if not english or english in self.roster:
            return False
        self.roster[english] = dict(hero)
        self.smite_charges[english] = 2
        self.smite_ready_queue[english] = []
        return True

    def clear_all(self) -> None:
        self.deadlines.clear()
        self.smite_charges = {english: 2 for english in self.roster}
        self.smite_ready_queue = {english: [] for english in self.roster}
        self.smite_lock_deadlines.clear()

    def contains(self, english: str) -> bool:
        return bool(english) and english in self.roster

    def _now(self, now: float | None) -> float:
        return self.clock() if now is None else now

    def _refresh_smite(self, english: str, now: float) -> None:
        queue = self.smite_ready_queue.setdefault(english, [])
        charges = self.smite_charges.setdefault(english, 2)
        while queue and queue[0] <= now:
            queue.pop(0)
            charges = min(2, charges + 1)
        self.smite_charges[english] = charges

    def trigger(
        self,
        english: str,
        spell: str,
        *,
        now: float | None = None,
        force: bool = False,
    ) -> bool:
        """开始一次倒计时。普通技能在仍冷却时忽略重复 OCR。"""
        if not self.contains(english) or spell not in SPELL_DATA:
            return False
        current = self._now(now)
        if spell == "惩戒":
            return self._trigger_smite(english, current, force)

        key = (english, spell)
        if not force and self.deadlines.get(key, 0.0) > current:
            return False
        duration = int(SPELL_DATA[spell].get("base_cooldown_seconds", 0))
        self.deadlines[key] = current + max(0, duration)
        return True

    def _trigger_smite(self, english: str, now: float, force: bool) -> bool:
        self._refresh_smite(english, now)
        lock_deadline = self.smite_lock_deadlines.get(english, 0.0)
        charges = self.smite_charges.setdefault(english, 2)
        if not force and (lock_deadline > now or charges <= 0):
            return False
        if force and charges <= 0:
            # 手动纠错时从“刚刚使用一次”重新建立可解释的状态。
            self.smite_ready_queue[english] = []
            charges = 1
        charges = max(0, charges - 1)
        self.smite_charges[english] = charges
        queue = self.smite_ready_queue.setdefault(english, [])
        recharge = int(SPELL_DATA["惩戒"].get("charge_recharge_seconds", 45))
        ready_at = max(now, queue[-1] if queue else now) + recharge
        queue.append(ready_at)
        self.smite_lock_deadlines[english] = now + int(
            SPELL_DATA["惩戒"].get("base_cooldown_seconds", 10)
        )
        return True

    def restart(self, english: str, spell: str, *, now: float | None = None) -> bool:
        return self.trigger(english, spell, now=now, force=True)

    def mark_ready(self, english: str, spell: str) -> bool:
        if not self.contains(english) or spell not in SPELL_DATA:
            return False
        if spell == "惩戒":
            self.smite_charges[english] = 2
            self.smite_ready_queue[english] = []
            self.smite_lock_deadlines.pop(english, None)
        else:
            self.deadlines.pop((english, spell), None)
        return True

    def deadline(self, english: str, spell: str) -> float | None:
        if spell == "惩戒":
            queue = self.smite_ready_queue.get(english, [])
            return queue[0] if queue else None
        return self.deadlines.get((english, spell))

    def remaining_seconds(
        self,
        english: str,
        spell: str,
        *,
        now: float | None = None,
    ) -> int:
        current = self._now(now)
        if spell == "惩戒":
            self._refresh_smite(english, current)
            queue = self.smite_ready_queue.get(english, [])
            deadline = queue[0] if queue else current
        else:
            deadline = self.deadlines.get((english, spell), current)
        return max(0, math.ceil(deadline - current))

    def is_active(self, english: str, spell: str, *, now: float | None = None) -> bool:
        if spell == "惩戒":
            current = self._now(now)
            self._refresh_smite(english, current)
            return bool(self.smite_ready_queue.get(english))
        return self.remaining_seconds(english, spell, now=now) > 0

    @staticmethod
    def _format_seconds(seconds: int) -> str:
        minutes, remainder = divmod(max(0, seconds), 60)
        return f"{minutes}:{remainder:02d}"

    def status_text(
        self,
        english: str,
        spell: str,
        *,
        now: float | None = None,
    ) -> str:
        current = self._now(now)
        if spell != "惩戒":
            remaining = self.remaining_seconds(english, spell, now=current)
            return self._format_seconds(remaining) if remaining else "就绪"

        self._refresh_smite(english, current)
        charges = self.smite_charges.get(english, 2)
        lock = max(0, math.ceil(self.smite_lock_deadlines.get(english, current) - current))
        queue = self.smite_ready_queue.get(english, [])
        recharge = max(0, math.ceil(queue[0] - current)) if queue else 0
        if lock:
            return f"锁 {lock}s · {charges}/2"
        if recharge:
            prefix = "可用" if charges else "充能"
            return f"{prefix} {charges}/2 · {recharge}s"
        return "就绪 2/2"
