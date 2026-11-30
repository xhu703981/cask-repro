#!/usr/bin/env python3
"""Forward arguments to the CASK CLI. With no arguments, print the paper-result plan."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cask.cli import main  # noqa: E402


if __name__ == "__main__":
    argv = sys.argv[1:] or ["plan", "--dry-run"]
    raise SystemExit(main(argv))
