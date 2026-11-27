"""The offline demo must run without optional packages and tell the truth."""

from __future__ import annotations

import io
import subprocess
import sys
import unittest
from pathlib import Path

import demo_offline

ROOT = Path(__file__).resolve().parents[1]


class OfflineDemoTests(unittest.TestCase):
    def run_demo(self) -> str:
        out = io.StringIO()
        self.assertEqual(demo_offline.main(out), 0)
        return out.getvalue()

    def test_safe_events_start_timers_and_ambiguous_ones_do_not(self):
        text = self.run_demo()
        self.assertIn("ジンのフラッシュの計測開始（150 秒）", text)
        self.assertIn("ガレンのテレポートの計測開始（150 秒）", text)
        self.assertIn("二重に開始しない", text)
        self.assertIn("一瞬のちらつきとして不採用", text)
        self.assertIn("自動では計測せず、確認を依頼", text)
        self.assertIn("敵の陣容にいない → 無視", text)
        self.assertNotIn("誤認：", text)

    def test_lifecycle_rejects_backward_noise_and_clears_roster_once_per_draft(self):
        text = self.run_demo()
        self.assertEqual(text.count("前の試合の陣容をクリア"), 2)
        self.assertIn("却下（ロードからは戻れない）", text)
        self.assertIn("却下（試合中からは戻れない）", text)

    def test_announcement_schedule_matches_cooldowns(self):
        text = self.run_demo()
        self.assertIn("120 秒  🔊 ジンのフラッシュ、残り 30 秒", text)
        self.assertIn("150 秒  🔊 ジンのフラッシュ、使用可能", text)
        self.assertIn("180 秒  🔊 ガレンのテレポート、使用可能", text)
        self.assertIn("計測中の技能：0 件", text)

    def test_demo_needs_only_the_standard_library(self):
        # Block every third-party import the full app uses; the demo must still run.
        blocked = ["PIL", "numpy", "cv2", "onnxruntime", "PySide6", "discord", "edge_tts", "paddleocr"]
        code = (
            "import sys\n"
            f"for name in {blocked!r}: sys.modules[name] = None\n"
            "import demo_offline, io\n"
            "raise SystemExit(demo_offline.main(io.StringIO()))\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
