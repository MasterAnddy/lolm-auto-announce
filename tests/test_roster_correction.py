from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from cooldown_panel import CooldownPanel


LAUNCHER_PATH = Path(__file__).resolve().parents[1] / "启动新版闪现计时器.py"
SPEC = importlib.util.spec_from_file_location("wr_roster_correction", LAUNCHER_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class _Engine:
    def __init__(self, panel: CooldownPanel) -> None:
        self.cooldown_panel = panel
        self.recognition_language = "zh-Hans"
        self.roster_results = []
        self.results = []
        self.has_current_roster = False


class _Harness:
    _capture_roster_runtime = staticmethod(MODULE.LocalTimerWindow._capture_roster_runtime)
    _restore_roster_runtime = staticmethod(MODULE.LocalTimerWindow._restore_roster_runtime)
    _persisted_roster_items = MODULE.LocalTimerWindow._persisted_roster_items
    _commit_manual_roster = MODULE.LocalTimerWindow._commit_manual_roster
    _replace_hero = MODULE.LocalTimerWindow._replace_hero
    _remove_hero = MODULE.LocalTimerWindow._remove_hero
    _advance_roster_confirmation_after_edit = MODULE.LocalTimerWindow._advance_roster_confirmation_after_edit

    def __init__(self, panel: CooldownPanel) -> None:
        self.engine = _Engine(panel)
        self._discord_observation = {}
        self._discord_status = ""
        self._manual_roster_lock = False
        self._loading_succeeded_episode = False
        self._scoreboard_succeeded_episode = False
        self._roster_recognition = {}
        self._roster_confirmation = None


class ScoreboardReplacementSafetyTests(unittest.TestCase):
    def test_partial_scoreboard_can_seed_empty_midgame_roster(self) -> None:
        self.assertTrue(MODULE.automatic_scoreboard_result_is_safe(3, 0))
        self.assertTrue(MODULE.automatic_scoreboard_result_is_safe(4, 2))

    def test_partial_scoreboard_cannot_downgrade_complete_roster(self) -> None:
        self.assertFalse(MODULE.automatic_scoreboard_result_is_safe(3, 5))
        self.assertFalse(MODULE.automatic_scoreboard_result_is_safe(4, 5))
        self.assertTrue(MODULE.automatic_scoreboard_result_is_safe(5, 5))


class ManualRosterCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.panel = CooldownPanel()
        self.panel.set_enemy_roster([
            {"slot": 0, "english": "Jhin", "chinese": "烬", "source": "paddleocr"},
            {"slot": 1, "english": "Ashe", "chinese": "艾希", "source": "paddleocr"},
        ])
        self.window = _Harness(self.panel)

    def tearDown(self) -> None:
        self.panel.close()

    def test_replace_transfers_that_rows_spells_and_cooldown(self) -> None:
        self.panel.assign_spell("Jhin", 1, "闪现")
        self.panel.tracker.restart("Jhin", "闪现")
        old_deadline = self.panel.tracker.deadline("Jhin", "闪现")

        with patch.object(MODULE, "save_last_roster") as save:
            self.window._replace_hero(0, "Garen")

        self.assertEqual([item["english"] for item in self.panel.enemy_roster], ["Garen", "Ashe"])
        self.assertEqual(self.panel.slot_assignments["Garen"], [None, "闪现"])
        self.assertEqual(self.panel.tracker.deadline("Garen", "闪现"), old_deadline)
        self.assertIsNone(self.panel.tracker.deadline("Jhin", "闪现"))
        self.assertTrue(self.window._manual_roster_lock)
        self.assertEqual(self.window._roster_recognition["status"], "manual_locked")
        self.assertEqual(save.call_args.args[0][0].english, "Garen")

    def test_remove_keeps_slot_editable_and_preserves_other_rows_timer(self) -> None:
        self.panel.assign_spell("Jhin", 1, "闪现")
        self.panel.tracker.restart("Jhin", "闪现")
        old_deadline = self.panel.tracker.deadline("Jhin", "闪现")

        with patch.object(MODULE, "save_last_roster"):
            self.window._remove_hero(1)

        self.assertEqual(len(self.panel.enemy_roster), 2)
        self.assertEqual(self.panel.enemy_roster[1]["english"], "")
        self.assertEqual(self.panel.enemy_roster[1]["chinese"], "待修正")
        self.assertEqual(self.panel.tracker.deadline("Jhin", "闪现"), old_deadline)
        self.assertTrue(self.window._manual_roster_lock)

    def test_duplicate_replacement_is_rejected(self) -> None:
        with patch.object(MODULE, "save_last_roster") as save:
            self.window._replace_hero(0, "Ashe")

        self.assertEqual([item["english"] for item in self.panel.enemy_roster], ["Jhin", "Ashe"])
        self.assertFalse(self.window._manual_roster_lock)
        self.assertFalse(save.called)
        self.assertIn("不能重复", self.panel.status.text())


if __name__ == "__main__":
    unittest.main()
