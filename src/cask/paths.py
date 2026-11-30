"""Repo-root lookup. Every path the CLI prints is relative to this root."""

from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "cask").is_dir():
            return candidate
    raise RuntimeError("Could not find the repo root from the cask package.")
