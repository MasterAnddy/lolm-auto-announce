"""The portfolio zip must never contain private settings, logs or secrets."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("make_portfolio_zip", ROOT / "scripts" / "make_portfolio_zip.py")
packer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = packer  # dataclasses look the module up while loading
SPEC.loader.exec_module(packer)

# Fake secrets are assembled at run time so this file never matches the scan.
FAKE_TOKEN = "A" * 26 + "." + "B" * 6 + "." + "C" * 30
FAKE_WEBHOOK = "https://discord.com/api/" + "webhooks/123456/abcdef"
FAKE_USER_PATH = "C:" + "\\Users\\" + "someone\\project"
FAKE_CHANNEL_ID = "1" * 18


def make_project(base: Path) -> Path:
    root = base / "project"
    for rel in packer.EXTRA_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    (root / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "README.md").write_text("# demo\n", encoding="utf-8")
    (root / "app_config.example.json").write_text('{"bot_token": ""}\n', encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_text("x = 1\n", encoding="utf-8")
    # Private material that must stay out of the zip.
    (root / "REPAIR-20260101.md").write_text(FAKE_USER_PATH + "\n", encoding="utf-8")
    (root / "app_config.json").write_text("{}\n", encoding="utf-8")
    (root / "data" / "discord_voice_config.json").write_text(
        '{"bot_token": "' + FAKE_TOKEN + '"}\n', encoding="utf-8"
    )
    (root / "work").mkdir()
    (root / "work" / "log.txt").write_text("private\n", encoding="utf-8")
    (root / "tests" / "__pycache__").mkdir()
    (root / "tests" / "__pycache__" / "test_x.cpython-312.pyc").write_bytes(b"\0")
    return root


class CollectFilesTests(unittest.TestCase):
    def test_only_allowlisted_files_are_collected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = make_project(Path(temporary))
            files = {path.as_posix() for path in packer.collect_files(root)}
        self.assertIn("app.py", files)
        self.assertIn("app_config.example.json", files)
        self.assertIn("tests/test_x.py", files)
        self.assertIn("data/hero_data.json", files)
        for private in (
            "REPAIR-20260101.md", "app_config.json", "data/discord_voice_config.json",
            "work/log.txt", "tests/__pycache__/test_x.cpython-312.pyc",
        ):
            self.assertNotIn(private, files)

    def test_missing_required_model_is_an_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = make_project(Path(temporary))
            (root / packer.EXTRA_FILES[0]).unlink()
            with self.assertRaises(FileNotFoundError):
                packer.collect_files(root)


class ScanTests(unittest.TestCase):
    def kinds(self, rel: str, text: str, forbidden=()) -> set[str]:
        return {finding.kind for finding in packer.scan_text(rel, text, forbidden)}

    def test_detects_each_secret_kind(self):
        self.assertIn("Discord bot token", self.kinds("a.py", f"TOKEN = '{FAKE_TOKEN}'"))
        self.assertIn("Discord webhook URL", self.kinds("a.md", FAKE_WEBHOOK))
        self.assertIn("Absolute user path", self.kinds("a.md", FAKE_USER_PATH))
        self.assertIn("Saved token in JSON", self.kinds("c.json", '{"bot_token": "abc123"}'))
        self.assertIn("Discord ID in JSON", self.kinds("c.json", '{"voice_channel_id": "' + FAKE_CHANNEL_ID + '"}'))
        self.assertIn("Forbidden personal word", self.kinds("a.py", "name = 'PlayerX'", ("playerx",)))

    def test_empty_example_settings_are_allowed(self):
        self.assertEqual(self.kinds("c.json", '{"bot_token": "", "voice_channel_id": ""}'), set())
        self.assertEqual(self.kinds("a.py", "bot_token: str = ''"), set())


class RunTests(unittest.TestCase):
    def test_clean_project_builds_zip_with_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = make_project(Path(temporary))
            output = Path(temporary) / "out" / "portfolio.zip"
            code = packer.run(root, output, stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(code, 0)
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
                manifest = archive.read(f"{packer.ARCHIVE_ROOT}/MANIFEST.sha256").decode("utf-8")
        self.assertIn(f"{packer.ARCHIVE_ROOT}/app.py", names)
        self.assertNotIn(f"{packer.ARCHIVE_ROOT}/data/discord_voice_config.json", names)
        self.assertIn("  app.py", manifest)

    def test_secret_in_included_file_stops_the_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = make_project(Path(temporary))
            (root / "app.py").write_text(f"TOKEN = '{FAKE_TOKEN}'\n", encoding="utf-8")
            output = Path(temporary) / "out" / "portfolio.zip"
            errors = io.StringIO()
            code = packer.run(root, output, stdout=io.StringIO(), stderr=errors)
            self.assertEqual(code, 1)
            self.assertFalse(output.exists())
            self.assertIn("app.py:1: Discord bot token", errors.getvalue())

    def test_forbidden_word_in_file_name_stops_the_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = make_project(Path(temporary))
            (root / "tests" / "test_playerx.py").write_text("x = 2\n", encoding="utf-8")
            output = Path(temporary) / "portfolio.zip"
            code = packer.run(
                root, output, dry_run=True, forbidden=("PlayerX",),
                stdout=io.StringIO(), stderr=io.StringIO(),
            )
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
