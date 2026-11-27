"""置顶的敌方召唤师技能实时 CD 面板。"""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cooldown_tracker import CooldownTracker
from hero_data import champions, hero_by_id, hero_display_name
from summoner_data import SPELL_DATA


ROOT = Path(__file__).resolve().parent
CHAMPION_ICON_DIR = ROOT / "assets" / "champion_icons"
SUMMONER_ICON_DIR = ROOT / "assets" / "summoner_spells"

# 优先使用已经用真实 Wild Rift 加载界面校验过的游戏图标。
SPELL_ICON_FILES = {
    "闪现": "SummonerFlash",
    "幽灵疾步": "SummonerHaste",
    "治疗术": "SummonerHeal",
    "屏障": "SummonerBarrier",
    "虚弱": "SummonerExhaust",
    "点燃": "SummonerDot",
    "惩戒": "SummonerSmite",
}
_SPELL_PIXMAP_CACHE: dict[tuple[str | None, int], QPixmap] = {}

SPELL_COLORS = {
    "闪现": "#f6c945",
    "幽灵疾步": "#50b8ee",
    "治疗术": "#56cc78",
    "屏障": "#d9b94e",
    "虚弱": "#b99ae8",
    "净化": "#7dd9eb",
    "点燃": "#ed684b",
    "惩戒": "#5299ef",
    "传送": "#9a71e8",
    "清晰术": "#48b6df",
    "标记": "#78b9e7",
    "冲刺": "#70a4d9",
}

SPELL_SYMBOLS = {
    "闪现": "闪",
    "幽灵疾步": "疾",
    "治疗术": "疗",
    "屏障": "障",
    "虚弱": "弱",
    "净化": "净",
    "点燃": "燃",
    "惩戒": "惩",
    "传送": "传",
    "清晰术": "清",
    "标记": "标",
    "冲刺": "冲",
}


def spell_icon_path(spell: str | None) -> Path | None:
    stem = SPELL_ICON_FILES.get(spell or "")
    if not stem:
        return None
    for filename in (f"{stem}__wr_zilliongamer.png", f"{stem}.png"):
        path = SUMMONER_ICON_DIR / filename
        if path.exists():
            return path
    return None


def make_spell_icon(spell: str | None, size: int = 38) -> QPixmap:
    """读取 Wild Rift 技能图标；缺资源时才生成离线文字占位图。"""
    cache_key = (spell, size)
    cached = _SPELL_PIXMAP_CACHE.get(cache_key)
    if cached is not None and not cached.isNull():
        return cached

    path = spell_icon_path(spell)
    if path is not None:
        source = QPixmap(str(path))
        if not source.isNull():
            pixmap = source.scaled(
                size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
            )
            _SPELL_PIXMAP_CACHE[cache_key] = pixmap
            return pixmap

    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    color = QColor(SPELL_COLORS.get(spell or "", "#475569"))
    painter.setBrush(color)
    painter.setPen(QColor("#f8fafc"))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 9, 9)
    painter.setFont(QFont("Microsoft YaHei", max(12, size // 2), QFont.Bold))
    painter.drawText(pixmap.rect(), Qt.AlignCenter, SPELL_SYMBOLS.get(spell or "", "?"))
    painter.end()
    _SPELL_PIXMAP_CACHE[cache_key] = pixmap
    return pixmap


def compact_spell_status(spell: str, status: str) -> str:
    """把状态压缩成适合覆盖在 50px 图标上的倒计时。"""
    if spell != "惩戒":
        return "" if status == "就绪" else status
    charge = re.search(r"(\d/2)", status)
    seconds = re.search(r"(\d+s)", status)
    if seconds and charge:
        return f"{seconds.group(1)}\n{charge.group(1)}"
    if charge:
        return charge.group(1)
    return ""


class SpellIconButton(QToolButton):
    """只显示游戏图标，并把实时 CD 覆盖在图标底部。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._overlay_text = ""
        self.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.setIconSize(QSize(48, 48))
        self.setFixedSize(66, 60)

    @property
    def overlay_text(self) -> str:
        return self._overlay_text

    def set_overlay_text(self, text: str) -> None:
        text = str(text or "")
        if text != self._overlay_text:
            self._overlay_text = text
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._overlay_text:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        lines = self._overlay_text.count("\n") + 1
        height = 31 if lines > 1 else 20
        overlay = self.rect().adjusted(5, self.height() - height - 4, -5, -4)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(3, 7, 18, 205))
        painter.drawRoundedRect(overlay, 5, 5)
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Microsoft YaHei", 8 if lines > 1 else 10, QFont.Bold))
        painter.drawText(overlay, Qt.AlignCenter, self._overlay_text)
        painter.end()


class HeroPickerDialog(QDialog):
    """显示完整英雄头像库；支持一次勾选多名英雄。"""

    def __init__(
        self,
        excluded: set[str] | None = None,
        max_count: int = 5,
        language: str = "zh-Hans",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("手动添加英雄")
        self.resize(860, 700)
        self.max_count = max(1, max_count)
        self.selected: list[dict] = []
        self.language = language
        self.items = sorted(champions(), key=lambda item: hero_display_name(item, language))
        self.buttons: list[QToolButton] = []
        excluded = excluded or set()

        title = QLabel(f"勾选英雄头像后一次加入（本次最多 {self.max_count} 名）")
        title.setStyleSheet("font-size: 17px; font-weight: 700;")
        search = QLineEdit()
        search.setPlaceholderText("搜索国际服简中名、国服名或英文名…")

        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setSpacing(8)
        for index, hero in enumerate(self.items):
            button = QToolButton()
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(62, 62))
            icon_path = CHAMPION_ICON_DIR / f"{hero['english']}.jpg"
            if icon_path.exists():
                button.setIcon(QIcon(str(icon_path)))
            display_name = hero_display_name(hero, language)
            button.setText(display_name)
            button.setToolTip(f"{display_name} ({hero.get('english_name', hero['english'])})")
            button.setFixedSize(94, 94)
            button.setProperty(
                "search_text",
                (
                    f"{hero['chinese']} {hero.get('cn_chinese', '')} "
                    f"{hero.get('traditional_chinese', '')} {hero.get('japanese', '')} "
                    f"{hero.get('english_name', hero['english'])} {hero['english']}"
                ).lower(),
            )
            if hero["english"] in excluded:
                button.setEnabled(False)
                button.setToolTip(button.toolTip() + " — 已在当前阵容")
            else:
                button.toggled.connect(
                    lambda checked, selected=hero, source=button: self._toggle(source, selected, checked)
                )
            button.setStyleSheet("""
                QToolButton { border: 2px solid transparent; border-radius: 8px; padding: 3px; }
                QToolButton:hover { background: #253553; border-color: #4f76b5; }
                QToolButton:checked { background: #173f73; border-color: #38a3ff; color: white; }
                QToolButton:disabled { color: #64748b; background: #172033; }
            """)
            self.buttons.append(button)
            grid.addWidget(button, index // 8, index % 8)

        search.textChanged.connect(self._filter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(grid_host)
        self.selection_label = QLabel("已选择 0 名")
        self.add_button = QPushButton("加入选中英雄")
        self.add_button.setEnabled(False)
        self.add_button.clicked.connect(self.accept)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)

        footer = QHBoxLayout()
        footer.addWidget(self.selection_label)
        footer.addStretch()
        footer.addWidget(self.add_button)
        footer.addWidget(cancel)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(search)
        layout.addWidget(scroll, 1)
        layout.addLayout(footer)

    def _toggle(self, button: QToolButton, hero: dict, checked: bool) -> None:
        english = hero["english"]
        if checked and len(self.selected) >= self.max_count:
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
            self.selection_label.setText(f"最多只能选择 {self.max_count} 名")
            return
        self.selected = [item for item in self.selected if item["english"] != english]
        if checked:
            self.selected.append(dict(hero))
        self.selection_label.setText(f"已选择 {len(self.selected)} / {self.max_count} 名")
        self.add_button.setEnabled(bool(self.selected))

    def _filter(self, text: str) -> None:
        needle = text.strip().lower()
        for button in self.buttons:
            button.setVisible(not needle or needle in str(button.property("search_text")))


class CooldownPanel(QWidget):
    """展示五名敌方英雄，并接收实时 OCR 事件启动对应倒计时。"""

    loading_capture_requested = Signal()
    scoreboard_capture_requested = Signal(str)

    def __init__(self):
        super().__init__(None, Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setWindowTitle("敌方召唤师技能 CD")
        self.setMinimumWidth(680)
        self.setWindowOpacity(0.96)
        self._positioned = False
        self.dynamic_mode = True
        self.display_language = "zh-Hans"
        self.dynamic_roster: list[dict] = []
        self.full_roster: list[dict] = []
        self.full_spell_icons: dict[int, list[QPixmap]] = {}
        self.enemy_roster: list[dict] = []
        self.tracker = CooldownTracker()
        self.slot_assignments: dict[str, list[str | None]] = {}
        self.slot_buttons: dict[tuple[str, int], SpellIconButton] = {}

        title = QLabel("敌方召唤师技能 CD")
        title.setStyleSheet("font-size: 18px; font-weight: 700; color: #f8fafc;")
        self.side_combo = QComboBox()
        self.side_combo.addItem("无载入截图：自动加入", "dynamic")
        self.side_combo.addItem("游戏计分板：敌方五人", "scoreboard")
        self.side_combo.addItem("敌方在下排（6–10）", "bottom")
        self.side_combo.addItem("敌方在上排（1–5）", "top")
        self.side_combo.currentIndexChanged.connect(self._side_changed)
        self.add_hero_button = QPushButton("手动添加英雄")
        self.add_hero_button.clicked.connect(self.add_hero_manually)
        reset_button = QPushButton("全部设为就绪")
        reset_button.clicked.connect(self.reset_all)
        self.clear_dynamic_button = QPushButton("清空阵容")
        self.clear_dynamic_button.clicked.connect(self.clear_roster)

        self.loading_capture_button = QPushButton("截图识别加载界面")
        self.loading_capture_button.setToolTip("框选包含十张英雄卡片的完整加载界面")
        self.loading_capture_button.clicked.connect(self.loading_capture_requested.emit)
        self.scoreboard_capture_button = QPushButton("截图识别游戏计分板")
        self.scoreboard_capture_button.setToolTip("框选包含敌我双方五行的完整游戏计分板")
        self.scoreboard_capture_button.clicked.connect(self._request_scoreboard_capture)
        self.scoreboard_enemy_side_combo = QComboBox()
        self.scoreboard_enemy_side_combo.addItem("计分板敌方：右侧", "right")
        self.scoreboard_enemy_side_combo.addItem("计分板敌方：左侧", "left")

        header = QHBoxLayout()
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.side_combo)
        header.addWidget(self.add_hero_button)
        header.addWidget(reset_button)
        header.addWidget(self.clear_dynamic_button)

        capture_bar = QHBoxLayout()
        capture_bar.addWidget(QLabel("阵容截图："))
        capture_bar.addWidget(self.loading_capture_button)
        capture_bar.addWidget(self.scoreboard_capture_button)
        capture_bar.addWidget(self.scoreboard_enemy_side_combo)
        capture_bar.addStretch()

        self.rows_host = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(6)

        self.status = QLabel("请先识别一张载入界面截图。")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #a9b7cf;")
        hint = QLabel("技能标记出现后会自动开始倒计时；点击任一技能槽可手动选择、重计或纠错。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #7f8ca3; font-size: 12px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addLayout(header)
        layout.addLayout(capture_bar)
        layout.addWidget(self.rows_host)
        layout.addWidget(self.status)
        layout.addWidget(hint)

        self.setStyleSheet("""
            QWidget { background: #0f172a; color: #e5edf9; font-size: 13px; }
            QFrame#heroRow { background: #172238; border: 1px solid #2d3c58; border-radius: 9px; }
            QComboBox, QPushButton { background: #24324b; border: 1px solid #3a4a67; border-radius: 6px; padding: 6px 10px; }
            QComboBox:hover, QPushButton:hover { background: #30415f; }
            QToolButton { text-align: left; padding: 5px 8px; border-radius: 7px; }
        """)

        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.update_countdowns)
        self.timer.start()
        self.side_combo.setEnabled(False)
        self._rebuild_rows()

    @property
    def enemy_side(self) -> str:
        return str(self.side_combo.currentData() or "dynamic")

    @property
    def scoreboard_enemy_side(self) -> str:
        return str(self.scoreboard_enemy_side_combo.currentData() or "right")

    def _request_scoreboard_capture(self) -> None:
        self.scoreboard_capture_requested.emit(self.scoreboard_enemy_side)

    def set_scoreboard_enemy_side(self, side: str) -> None:
        index = self.scoreboard_enemy_side_combo.findData(
            "left" if side == "left" else "right"
        )
        if index >= 0:
            self.scoreboard_enemy_side_combo.setCurrentIndex(index)

    def set_capture_controls_enabled(self, enabled: bool) -> None:
        self.loading_capture_button.setEnabled(enabled)
        self.scoreboard_capture_button.setEnabled(enabled)
        self.scoreboard_enemy_side_combo.setEnabled(enabled)

    def set_display_language(self, language: str) -> None:
        """切换名字版本；阵容真值保持英文 ID，不重置现有倒计时。"""
        self.display_language = language
        for collection in (
            self.dynamic_roster,
            self.full_roster,
            self.enemy_roster,
        ):
            for item in collection:
                hero = hero_by_id(str(item.get("english") or ""))
                if hero:
                    item["chinese"] = hero_display_name(hero, language)
        for english, item in self.tracker.roster.items():
            hero = hero_by_id(english)
            if hero:
                item["chinese"] = hero_display_name(hero, language)
        self._render_rows()

    def set_full_roster(
        self,
        roster: list[dict],
        spell_icons: dict[int, list[QPixmap]] | None = None,
        *,
        enemy_side: str = "bottom",
    ) -> None:
        normalized = []
        for index, hero in enumerate(roster):
            item = dict(hero)
            try:
                item["slot"] = int(item.get("slot", index))
            except (TypeError, ValueError):
                item["slot"] = index
            catalog_hero = hero_by_id(str(item.get("english") or ""))
            if catalog_hero:
                item["chinese"] = hero_display_name(catalog_hero, self.display_language)
            normalized.append(item)
        self.dynamic_mode = False
        self.dynamic_roster = []
        self.full_roster = normalized
        self.full_spell_icons = dict(spell_icons or {})
        self.side_combo.blockSignals(True)
        selected_side = enemy_side if enemy_side in {"top", "bottom"} else "bottom"
        self.side_combo.setCurrentIndex(self.side_combo.findData(selected_side))
        self.side_combo.blockSignals(False)
        # 混合识别流程只 OCR 已确定的敌方五张卡时，没有另一排可切换。
        self.side_combo.setEnabled(len(normalized) > 5)
        self.add_hero_button.setEnabled(False)
        self.clear_dynamic_button.setEnabled(True)
        self._rebuild_rows()

    def set_enemy_roster(
        self,
        roster: list[dict],
        spell_icons: dict[int, list[QPixmap]] | None = None,
    ) -> None:
        """计分板配置侧已经是敌方五人，不再选择加载界面的上下排。"""
        normalized = []
        for index, hero in enumerate(roster[:5]):
            item = dict(hero)
            item["slot"] = index
            catalog_hero = hero_by_id(str(item.get("english") or ""))
            if catalog_hero:
                item["chinese"] = hero_display_name(catalog_hero, self.display_language)
            normalized.append(item)
        self.dynamic_mode = False
        self.dynamic_roster = []
        self.full_roster = normalized
        self.full_spell_icons = dict(spell_icons or {})
        self.side_combo.blockSignals(True)
        self.side_combo.setCurrentIndex(self.side_combo.findData("scoreboard"))
        self.side_combo.blockSignals(False)
        self.side_combo.setEnabled(False)
        self.add_hero_button.setEnabled(False)
        self.clear_dynamic_button.setEnabled(True)
        self._rebuild_rows()

    def start_dynamic_mode(self, *, clear: bool = True) -> None:
        """没有加载截图时从空面板开始，英雄随识别结果逐个加入。"""
        self.dynamic_mode = True
        self.side_combo.blockSignals(True)
        self.side_combo.setCurrentIndex(self.side_combo.findData("dynamic"))
        self.side_combo.blockSignals(False)
        self.side_combo.setEnabled(False)
        self.add_hero_button.setEnabled(True)
        self.clear_dynamic_button.setEnabled(True)
        if clear:
            self.dynamic_roster = []
            self.full_roster = []
            self.full_spell_icons = {}
            self._rebuild_rows()

    def _selected_roster(self) -> list[dict]:
        if self.dynamic_mode:
            return list(self.dynamic_roster)
        if not self.full_roster:
            return []
        if len(self.full_roster) <= 5:
            return list(self.full_roster)
        start = 0 if self.enemy_side == "top" else 5
        by_slot = {int(item.get("slot", -1)): item for item in self.full_roster}
        return [
            dict(by_slot.get(slot, {"slot": slot, "chinese": "未识别", "english": ""}))
            for slot in range(start, start + 5)
        ]

    def _side_changed(self, _index: int) -> None:
        if self.side_combo.currentData() == "dynamic":
            self.start_dynamic_mode(clear=True)
            return
        if self.dynamic_mode:
            return
        self._rebuild_rows()

    def _clear_rows(self) -> None:
        while self.rows_layout.count():
            item = self.rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild_rows(self) -> None:
        self.enemy_roster = self._selected_roster()
        self.tracker.set_roster(self.enemy_roster)
        self.slot_assignments = {
            hero["english"]: [None, None]
            for hero in self.enemy_roster
            if hero.get("english")
        }
        self._render_rows()

    def _render_rows(self) -> None:
        """只重画控件；动态新增英雄时保留已有 tracker 与技能槽状态。"""
        self._clear_rows()
        self.slot_buttons.clear()

        if not self.enemy_roster:
            message = (
                "等待技能标记。识别到一个新英雄，就会自动新增一行并开始倒计时。"
                if self.dynamic_mode
                else "尚无阵容，请重新识别载入界面。"
            )
            empty = QLabel(message)
            empty.setAlignment(Qt.AlignCenter)
            empty.setMinimumHeight(100)
            empty.setStyleSheet("color: #8290a8; border: 1px dashed #35445f; border-radius: 8px;")
            self.rows_layout.addWidget(empty)
            self.status.setText(
                "无载入截图模式：当前面板为空，等待识别英雄与技能。"
                if self.dynamic_mode
                else "请重新识别一张载入界面截图。"
            )
            return

        for hero in self.enemy_roster:
            self._add_hero_row(hero)
        if self.dynamic_mode:
            self.status.setText(f"自动阵容：已识别 {len(self.enemy_roster)}/5 名英雄。")
        else:
            self.status.setText("阵容已载入，等待实时召唤师技能标记。")
        self.adjustSize()

    def _add_hero_row(self, hero: dict) -> None:
        frame = QFrame()
        frame.setObjectName("heroRow")
        row = QHBoxLayout(frame)
        row.setContentsMargins(8, 6, 8, 6)

        avatar = QLabel()
        avatar.setFixedSize(52, 52)
        english = str(hero.get("english", ""))
        icon_path = CHAMPION_ICON_DIR / f"{english}.jpg"
        pixmap = QPixmap(str(icon_path)) if icon_path.exists() else QPixmap()
        if pixmap.isNull():
            pixmap = make_spell_icon(None, 52)
        avatar.setPixmap(pixmap.scaled(52, 52, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))

        name = QLabel(str(hero.get("chinese") or "未识别"))
        name.setMinimumWidth(100)
        name.setStyleSheet("font-size: 15px; font-weight: 650;")
        row.addWidget(avatar)
        row.addWidget(name)
        row.addStretch(1)

        if not english:
            unknown = QLabel("请先在主窗口纠正这个位置")
            unknown.setStyleSheet("color: #f39b87;")
            row.addWidget(unknown)
        else:
            for slot_index in range(2):
                button = SpellIconButton()
                button.setObjectName(f"spell_{english}_{slot_index}")
                button.clicked.connect(
                    lambda _checked=False, e=english, i=slot_index: self._show_slot_menu(e, i)
                )
                self.slot_buttons[(english, slot_index)] = button
                row.addWidget(button)
                self._paint_slot(english, slot_index)
        self.rows_layout.addWidget(frame)

    def _show_slot_menu(self, english: str, slot_index: int) -> None:
        button = self.slot_buttons[(english, slot_index)]
        current = self.slot_assignments[english][slot_index]
        menu = QMenu(self)
        if current:
            restart = menu.addAction(f"从现在重新计时：{current}")
            restart.triggered.connect(lambda: self._manual_restart(english, current))
            ready = menu.addAction(f"设为就绪：{current}")
            ready.triggered.connect(lambda: self._manual_ready(english, current))
            menu.addSeparator()

        standard_menu = menu.addMenu("选择常规召唤师技能")
        aram_menu = menu.addMenu("选择大乱斗技能")
        for spell, data in SPELL_DATA.items():
            target_menu = standard_menu if data.get("mode") == "standard" else aram_menu
            action = target_menu.addAction(spell)
            action.triggered.connect(
                lambda _checked=False, e=english, i=slot_index, s=spell: self.assign_spell(e, i, s)
            )
        if current:
            menu.addSeparator()
            clear = menu.addAction("清除此技能槽")
            clear.triggered.connect(lambda: self.clear_slot(english, slot_index))
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def assign_spell(self, english: str, slot_index: int, spell: str) -> None:
        if english not in self.slot_assignments or spell not in SPELL_DATA:
            return
        assignments = self.slot_assignments[english]
        for index, assigned in enumerate(assignments):
            if assigned == spell and index != slot_index:
                assignments[index] = None
                self._paint_slot(english, index)
        assignments[slot_index] = spell
        self._paint_slot(english, slot_index)

    def clear_slot(self, english: str, slot_index: int) -> None:
        spell = self.slot_assignments.get(english, [None, None])[slot_index]
        if spell:
            self.tracker.mark_ready(english, spell)
        self.slot_assignments[english][slot_index] = None
        self._paint_slot(english, slot_index)

    def _manual_restart(self, english: str, spell: str) -> None:
        self.tracker.restart(english, spell)
        self.status.setText(f"已手动重新计时：{self._hero_name(english)}—{spell}")
        self.update_countdowns()

    def _manual_ready(self, english: str, spell: str) -> None:
        self.tracker.mark_ready(english, spell)
        self.status.setText(f"已手动设为就绪：{self._hero_name(english)}—{spell}")
        self.update_countdowns()

    def _hero_name(self, english: str) -> str:
        return str(self.tracker.roster.get(english, {}).get("chinese") or english)

    def add_hero_manually(self) -> None:
        if not self.dynamic_mode:
            self.status.setText("载入截图模式已经固定五人；请切换到无载入截图模式再手动追加。")
            return
        if len(self.dynamic_roster) >= 5:
            self.status.setText("当前阵容已经有 5 名英雄。")
            return
        remaining = 5 - len(self.dynamic_roster)
        dialog = HeroPickerDialog(
            set(self.tracker.roster), remaining, self.display_language, self
        )
        if dialog.exec() != QDialog.Accepted or not dialog.selected:
            return
        added = []
        for selected in dialog.selected:
            hero = {
                "slot": len(self.dynamic_roster),
                "chinese": hero_display_name(selected, self.display_language),
                "english": selected["english"],
            }
            if self._append_dynamic_hero(hero):
                added.append(hero["chinese"])
        if added:
            self.status.setText(f"已手动添加：{'、'.join(added)}，等待技能标记。")

    def _append_dynamic_hero(self, hero: dict) -> bool:
        english = str(hero.get("english", ""))
        if not english or self.tracker.contains(english):
            return False
        if len(self.dynamic_roster) >= 5:
            self.status.setText(
                f"自动阵容已有 5 人，暂不加入 {hero.get('chinese', english)}；可点击“清空阵容”开始下一局。"
            )
            return False
        item = {
            "slot": len(self.dynamic_roster),
            "chinese": str(
                hero_display_name(hero_by_id(english), self.display_language)
                if hero_by_id(english) else hero.get("chinese") or english
            ),
            "english": english,
            "confidence": float(hero.get("confidence", 1.0) or 0.0),
            "source": str(hero.get("source") or "manual"),
        }
        self.dynamic_roster.append(item)
        self.enemy_roster.append(item)
        self.tracker.add_hero(item)
        self.slot_assignments[english] = [None, None]
        self._render_rows()
        return True

    def _add_dynamic_hero(self, event: dict) -> bool:
        english = str(event.get("english", ""))
        if not english or self.tracker.contains(english):
            return bool(english)
        return self._append_dynamic_hero({
            "chinese": str(event.get("hero") or english),
            "english": english,
        })

    def handle_event(self, event: dict) -> bool:
        english = str(event.get("english", ""))
        spell = str(event.get("spell", ""))
        if spell not in SPELL_DATA:
            self.status.setText(f"识别到尚未收录的技能：{spell}")
            return False
        if not english:
            self.status.setText(
                f"已经读到“{spell}”，但英雄名没有读清；请让监控框保留技能左侧的红色英雄名。"
            )
            return False
        # Live OCR supplies an explicit color verdict.  Even a hero that is in
        # the saved enemy roster must not start a timer when the visible target
        # text is ally cyan.  Events from manual/video paths may omit the key
        # and retain their existing roster-based behavior.
        if event.get("enemy_red") is False:
            self.status.setText(
                f"已忽略队友颜色提示：{event.get('hero', english)}—{spell}。"
            )
            return False
        if not self.tracker.contains(english):
            if self.dynamic_mode:
                if event.get("enemy_red") is not True:
                    self.status.setText(
                        f"已忽略队友颜色提示：{event.get('hero', english)}—{spell}。"
                        "无阵容模式只会自动加入红色敌方英雄名。"
                    )
                    return False
                if not self._add_dynamic_hero(event):
                    return False
            else:
                self.status.setText(
                    f"识别到 {event.get('hero', english) or '未知英雄'}—{spell}，但不在当前敌方五人中。"
                )
                return False
        assignments = self.slot_assignments[english]
        if spell not in assignments:
            preferred = 1 if spell == "闪现" else 0
            if assignments[preferred] is None:
                slot_index = preferred
            elif assignments[1 - preferred] is None:
                slot_index = 1 - preferred
            else:
                self.status.setText(
                    f"{self._hero_name(english)} 的两个技能槽已满；点击技能槽可手动纠正。"
                )
                return False
            self.assign_spell(english, slot_index, spell)

        started = self.tracker.trigger(english, spell)
        if started:
            duration = SPELL_DATA[spell].get("charge_recharge_seconds") if spell == "惩戒" else SPELL_DATA[spell].get("base_cooldown_seconds")
            self.status.setText(f"已开始：{self._hero_name(english)}—{spell}（{duration} 秒）")
        else:
            self.status.setText(f"已忽略重复提示：{self._hero_name(english)}—{spell}")
        self.update_countdowns()
        return started

    def _paint_slot(self, english: str, slot_index: int) -> None:
        button = self.slot_buttons.get((english, slot_index))
        if button is None:
            return
        spell = self.slot_assignments.get(english, [None, None])[slot_index]
        hero = self.tracker.roster.get(english, {})
        raw_icons = self.full_spell_icons.get(int(hero.get("slot", -1)), [])
        raw_icon = raw_icons[slot_index] if slot_index < len(raw_icons) else QPixmap()
        # 已知技能时优先显示与名称绑定的正式图标，避免手动纠正后残留旧截图裁片。
        if spell_icon_path(spell) is not None:
            display_icon = make_spell_icon(spell, 48)
        elif not raw_icon.isNull():
            display_icon = raw_icon.scaled(
                48, 48, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
            )
        else:
            display_icon = make_spell_icon(spell, 48)
        button.setIcon(QIcon(display_icon))
        button.setText("")
        if not spell:
            button.set_overlay_text("+")
            button.setToolTip(f"技能槽 {slot_index + 1}：等待识别；点击可手动选择或纠正")
            button.setAccessibleName(f"技能槽 {slot_index + 1}，等待识别")
            button.setStyleSheet("QToolButton { background: #1d2a41; color: #91a0b8; border: 1px dashed #43516a; }")
            return
        status = self.tracker.status_text(english, spell)
        active = self.tracker.is_active(english, spell)
        border = "#f97365" if active else "#45c17b"
        background = "#332532" if active else "#1b3340"
        button.set_overlay_text(compact_spell_status(spell, status))
        data = SPELL_DATA.get(spell, {})
        cooldown = (
            data.get("charge_recharge_seconds")
            if spell == "惩戒"
            else data.get("base_cooldown_seconds")
        )
        english_name = str(data.get("english") or "")
        button.setToolTip(
            f"{spell}{f' ({english_name})' if english_name else ''}\n"
            f"当前状态：{status}\n基础冷却：{cooldown} 秒\n点击可重计、设为就绪或纠正"
        )
        button.setAccessibleName(f"{spell}，{status}")
        button.setStyleSheet(
            f"QToolButton {{ background: {background}; color: #f8fafc; border: 2px solid {border}; border-radius: 7px; padding: 2px; }}"
        )

    def update_countdowns(self) -> None:
        for english, assignments in self.slot_assignments.items():
            for slot_index, _spell in enumerate(assignments):
                self._paint_slot(english, slot_index)

    def reset_all(self) -> None:
        self.tracker.clear_all()
        self.status.setText("全部召唤师技能已设为就绪。")
        self.update_countdowns()

    def clear_roster(self) -> None:
        self.start_dynamic_mode(clear=True)
        self.status.setText("阵容已清空；后续可自动识别或手动批量添加英雄。")

    def show_panel(self) -> None:
        self.adjustSize()
        if not self._positioned:
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                area = screen.availableGeometry()
                self.move(area.right() - self.width() - 20, area.top() + 20)
            self._positioned = True
        self.show()
        self.raise_()
        self.activateWindow()
