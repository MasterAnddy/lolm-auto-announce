"""Review difficult screen frames with two keys: loading or not-loading."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QVBoxLayout, QWidget,
)


ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "models" / "stage_classifier" / "labels.json"
INBOX_DIR = ROOT / "data" / "stage_training" / "inbox"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-labeled", action="store_true")
    return parser.parse_args()


def load_manifest() -> dict:
    if LABELS_PATH.is_file():
        payload = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
            return payload
    return {"schema_version": 1, "samples": []}


class LabelWindow(QMainWindow):
    def __init__(self, include_labeled: bool = False) -> None:
        super().__init__()
        self.setWindowTitle("画面模型样本审核")
        self.resize(1120, 780)
        self.manifest = load_manifest()
        self.by_path = {
            str(row.get("path") or ""): row
            for row in self.manifest["samples"] if isinstance(row, dict)
        }
        inbox = sorted(INBOX_DIR.glob("*.jpg")) if INBOX_DIR.is_dir() else []
        self.images = [path for path in inbox if self.relative(path) not in self.by_path]
        if include_labeled:
            for value in self.by_path:
                path = ROOT / value
                if path.is_file() and path not in self.images:
                    self.images.append(path)
        self.index = 0
        self.history: list[int] = []

        self.title_label = QLabel()
        self.title_label.setStyleSheet("font-size: 18px; font-weight: 700;")
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(760, 500)
        self.image_label.setStyleSheet("background:#080d14;border:1px solid #334155;")
        self.help_label = QLabel("L = 真正加载页　N/D/S/G/R/Q = 非加载页　U = 跳过　Backspace = 上一张")
        self.help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        loading = QPushButton("L　真正加载页")
        loading.clicked.connect(lambda: self.label_current("loading", "loading"))
        not_loading = QPushButton("N　不是加载页")
        not_loading.clicked.connect(lambda: self.label_current("not_loading", "other"))
        skip = QPushButton("U　暂不确定")
        skip.clicked.connect(self.skip)
        previous = QPushButton("返回上一张")
        previous.clicked.connect(self.previous)
        train = QPushButton("保存并自动训练")
        train.clicked.connect(self.finish_and_train)

        row = QHBoxLayout()
        for button in (loading, not_loading, skip, previous, train):
            row.addWidget(button)
        layout = QVBoxLayout()
        layout.addWidget(self.title_label)
        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.help_label)
        layout.addLayout(row)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.shortcuts: list[QShortcut] = []
        for key, callback in {
            "L": lambda: self.label_current("loading", "loading"),
            "N": lambda: self.label_current("not_loading", "other"),
            "D": lambda: self.label_current("not_loading", "draft"),
            "S": lambda: self.label_current("not_loading", "scoreboard"),
            "G": lambda: self.label_current("not_loading", "game"),
            "R": lambda: self.label_current("not_loading", "result"),
            "Q": lambda: self.label_current("not_loading", "queue"),
            "U": self.skip,
            "Backspace": self.previous,
        }.items():
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.show_current()

    @staticmethod
    def relative(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        except ValueError:
            return str(path.resolve())

    def show_current(self) -> None:
        if not self.images or self.index >= len(self.images):
            self.title_label.setText("没有待审核的困难画面。可以直接自动训练。")
            self.image_label.clear()
            return
        path = self.images[self.index]
        current = self.by_path.get(self.relative(path), {})
        label = str(current.get("label") or "未标注")
        stage = str(current.get("stage") or "")
        self.title_label.setText(
            f"{self.index + 1}/{len(self.images)}　{path.name}　当前：{label} {stage}"
        )
        pixmap = QPixmap(str(path))
        self.image_label.setPixmap(pixmap.scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def save(self) -> None:
        self.manifest["samples"] = list(self.by_path.values())
        LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        LABELS_PATH.write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def label_current(self, label: str, stage: str) -> None:
        if not self.images or self.index >= len(self.images):
            return
        path = self.images[self.index]
        relative = self.relative(path)
        existing = dict(self.by_path.get(relative, {}))
        existing.update({
            "path": relative,
            "label": label,
            "stage": stage,
            "split": str(existing.get("split") or "train"),
            "source": "user_reviewed",
        })
        self.by_path[relative] = existing
        metadata = path.with_suffix(".json")
        if metadata.is_file():
            try:
                payload = json.loads(metadata.read_text(encoding="utf-8"))
                payload.update({"label": label, "stage": stage, "label_source": "user_reviewed"})
                metadata.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
        self.save()
        self.history.append(self.index)
        self.index += 1
        self.show_current()

    def skip(self) -> None:
        if self.images and self.index < len(self.images):
            self.history.append(self.index)
            self.index += 1
            self.show_current()

    def previous(self) -> None:
        if self.history:
            self.index = self.history.pop()
            self.show_current()

    def finish_and_train(self) -> None:
        self.save()
        from PySide6.QtCore import QProcess

        result = QProcess.startDetached(
            sys.executable,
            [str(ROOT / "scripts" / "train_stage_classifier.py"), "--activate"],
            str(ROOT),
        )
        started = bool(result[0]) if isinstance(result, tuple) else bool(result)
        if started:
            QMessageBox.information(self, "自动训练", "训练已在后台启动；主程序会显示完成状态。")
        else:
            QMessageBox.warning(self, "自动训练", "无法启动训练脚本。")
        self.close()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.show_current()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    window = LabelWindow(args.include_labeled)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
