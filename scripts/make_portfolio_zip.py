"""Build a shareable source zip and refuse to build if anything private is found.

Only allowlisted source, docs, tests, models and example configs are packed.
Real Discord settings, logs, caches, virtual environments and verification
records are never included. Every text file is scanned first; any Discord bot
token, webhook URL, real server/channel ID in JSON, API key, private key or
absolute user path aborts the build with exit code 1.

Personal words (account names, real names, e-mail addresses) are passed with
``--forbid`` at build time so that this public script never contains them.

Usage::

    python scripts/make_portfolio_zip.py --dry-run
    python scripts/make_portfolio_zip.py --forbid someone@example.com
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TextIO

ARCHIVE_ROOT = "lolm_auto_announce"

ROOT_PATTERNS = ("*.py", "*.bat", "*.md", "*.ps1", "requirements*.txt", "*.example.json", ".gitignore")
# Internal repair logs carry local machine paths; the manifest is regenerated.
ROOT_EXCLUDED = ("REPAIR-*.md", "MANIFEST.sha256")
ALLOWED_TREES = ("assets", "docs", "local_ui", "scripts", "tests")
EXTRA_FILES = (
    "models/stage_classifier/mobilenetv2-12.onnx",
    "models/stage_classifier/labels.json",
    "models/stage_classifier/current/stage_head.npz",
    "models/stage_classifier/current/stage_meta.json",
    "models/stage_classifier/current/evaluation.json",
    "data/hero_data.json",
    "data/discord_channels.example.json",
    "data/discord_voice_config.example.json",
)
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".ocr_env", "work", "dist"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log", ".zip"}
TEXT_SUFFIXES = {".py", ".md", ".bat", ".ps1", ".txt", ".json", ".js", ".html", ".css", ".yaml", ".yml", ""}

PATTERNS = {
    "Discord bot token": re.compile(r"[A-Za-z\d_-]{24,28}\.[A-Za-z\d_-]{6}\.[A-Za-z\d_-]{27,40}"),
    "Discord webhook URL": re.compile(r"discord(?:app)?\.com/api/webhooks/\d+/", re.IGNORECASE),
    "Private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "API key": re.compile(r"sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}"),
    "Absolute user path": re.compile(
        r"[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)[^\\/\s\"'`<>]+"
        r"|(?:^|(?<=[\s\"'`<(]))/(?:Users|home)/[^\\/\s\"'`<>]+/",
        re.IGNORECASE,
    ),
}
JSON_PATTERNS = {
    "Saved token in JSON": re.compile(r'"(?:bot_token|token|webhook(?:_url)?)"\s*:\s*"[^"\s]+"', re.IGNORECASE),
    "Discord ID in JSON": re.compile(r'"[A-Za-z_]*_id"\s*:\s*"?\d{17,20}\b'),
}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    kind: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.kind}"


def _excluded(rel: PurePosixPath) -> bool:
    return any(part in EXCLUDED_PARTS for part in rel.parts) or rel.suffix.lower() in EXCLUDED_SUFFIXES


def collect_files(root: Path) -> list[PurePosixPath]:
    """Relative paths of every file that goes into the zip, sorted."""
    root = root.resolve()
    selected: set[PurePosixPath] = set()
    for path in root.iterdir():
        if not path.is_file():
            continue
        name = path.name
        if any(fnmatch.fnmatch(name, pattern) for pattern in ROOT_EXCLUDED):
            continue
        if any(fnmatch.fnmatch(name, pattern) for pattern in ROOT_PATTERNS):
            selected.add(PurePosixPath(name))
    for tree in ALLOWED_TREES:
        base = root / tree
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file():
                rel = PurePosixPath(path.relative_to(root).as_posix())
                if not _excluded(rel):
                    selected.add(rel)
    for extra in EXTRA_FILES:
        if not (root / extra).is_file():
            raise FileNotFoundError(f"required file is missing: {extra}")
        selected.add(PurePosixPath(extra))
    return sorted(selected, key=lambda rel: rel.as_posix())


def scan_text(rel: str, text: str, forbidden: tuple[str, ...] = ()) -> list[Finding]:
    findings: list[Finding] = []
    is_json = rel.lower().endswith(".json")
    lowered_terms = [term.lower() for term in forbidden if term]
    for number, line in enumerate(text.splitlines(), start=1):
        kinds = [kind for kind, pattern in PATTERNS.items() if pattern.search(line)]
        if is_json:
            kinds += [kind for kind, pattern in JSON_PATTERNS.items() if pattern.search(line)]
        lowered = line.lower()
        if any(term in lowered for term in lowered_terms):
            kinds.append("Forbidden personal word")
        findings.extend(Finding(rel, number, kind) for kind in dict.fromkeys(kinds))
    return findings


def scan_files(root: Path, files: list[PurePosixPath], forbidden: tuple[str, ...] = ()) -> list[Finding]:
    findings: list[Finding] = []
    lowered_terms = [term.lower() for term in forbidden if term]
    for rel in files:
        rel_text = rel.as_posix()
        if any(term in rel_text.lower() for term in lowered_terms):
            findings.append(Finding(rel_text, 0, "Forbidden personal word in file name"))
        if rel.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        findings.extend(scan_text(rel_text, text, forbidden))
    return findings


def build_zip(root: Path, files: list[PurePosixPath], output: Path) -> int:
    """Write the zip with a fresh SHA-256 manifest; return its size in bytes."""
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in files:
            data = (root / rel).read_bytes()
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {rel.as_posix()}")
            archive.writestr(f"{ARCHIVE_ROOT}/{rel.as_posix()}", data)
        archive.writestr(f"{ARCHIVE_ROOT}/MANIFEST.sha256", "\n".join(manifest) + "\n")
    return output.stat().st_size


def run(
    root: Path,
    output: Path,
    *,
    dry_run: bool = False,
    forbidden: tuple[str, ...] = (),
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    root = root.resolve()
    files = collect_files(root)
    findings = scan_files(root, files, forbidden)
    if findings:
        print("機密情報または個人情報が見つかったため、作成を中止しました：", file=err)
        for finding in findings:
            print(f"  {finding}", file=err)
        return 1
    if dry_run:
        print(f"[確認のみ] スキャン合格。対象 {len(files)} ファイル：", file=out)
        for rel in files:
            print(f"  {ARCHIVE_ROOT}/{rel.as_posix()}", file=out)
        return 0
    size = build_zip(root, files, output)
    print("スキャン合格。zip を作成しました：", file=out)
    print(f"  ファイル数: {len(files)}（＋MANIFEST.sha256）", file=out)
    print(f"  出力先: {output}", file=out)
    print(f"  サイズ: {size} バイト（{size / 1024 / 1024:.1f} MB）", file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build a scanned, shareable source zip.")
    parser.add_argument("--root", default=None, help="project root (default: parent of scripts/)")
    parser.add_argument("--output", "-o", default="dist/lolm_auto_announce.zip")
    parser.add_argument("--dry-run", action="store_true", help="scan and list files without writing the zip")
    parser.add_argument(
        "--forbid", action="append", default=[], metavar="WORD",
        help="personal word that must not appear anywhere (repeatable; not stored)",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else default_root
    output = Path(args.output)
    if not output.is_absolute():
        output = (root / output).resolve()
    return run(root, output, dry_run=args.dry_run, forbidden=tuple(args.forbid))


if __name__ == "__main__":
    sys.exit(main())
