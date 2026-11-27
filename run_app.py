"""ASCII-named launcher for the formal local UI.

The real entry keeps its original Chinese filename. This wrapper lets batch
files remain pure ASCII so Windows PowerShell 5.1 and legacy cmd code pages do
not corrupt the entry path.
"""

from __future__ import annotations

import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def launcher_path() -> Path:
    path = ROOT / "启动新版闪现计时器.py"
    if not path.is_file():
        raise FileNotFoundError(f"Formal launcher is missing: {path}")
    return path


def main() -> None:
    runpy.run_path(str(launcher_path()), run_name="__main__")


if __name__ == "__main__":
    main()

