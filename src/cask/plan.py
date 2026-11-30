"""Print the paper-result map and whether each input path exists."""

from __future__ import annotations

from pathlib import Path

from cask.config import iter_experiment_paths, load_experiment
from cask.estimate import expand_inputs
from cask.paths import repo_root


def _status(path: Path) -> str:
    return "present" if path.is_file() else "MISSING"


def render_experiment(path: Path, root: Path) -> str:
    cfg = load_experiment(path)
    lines = [
        f"id: {cfg['id']}",
        f"title: {cfg['title']}",
        f"kind: {cfg['kind']}",
        f"api: {cfg['api']}",
        f"command: {cfg['command']}",
        f"shipped_dir: {cfg['shipped_dir']}",
        f"historical_script: {cfg.get('historical_script') or ''}",
        f"note: {cfg.get('note', '')}",
    ]
    if cfg["kind"] == "estimate":
        lines.append(f"formula: {cfg['formula']}")
        lines.append(f"b_definition: {cfg['b_definition']}")
        lines.append(f"evaluation_pool: {cfg.get('evaluation_pool', 'not set')}")
        if "n_ref" in cfg:
            lines.append(f"n_ref: {cfg['n_ref']}")
    lines.append("inputs:")
    missing = 0
    for item in expand_inputs(cfg, root) if cfg["kind"] == "estimate" else _plain_inputs(cfg, root):
        state = _status(item)
        if state == "MISSING":
            missing += 1
        lines.append(f"  {state}  {item.relative_to(root)}")
    lines.append(f"missing_inputs: {missing}")
    if cfg["api"]:
        lines.append("network_calls_from_this_command: no. The command only prints the plan.")
    else:
        lines.append("network_calls_from_this_command: no")
    return "\n".join(lines)


def _plain_inputs(cfg: dict, root: Path) -> list[Path]:
    """Historical experiments list concrete paths, not corpus templates."""
    paths = []
    for item in cfg["inputs"]:
        if "{corpus}" in item or "{qtype}" in item:
            paths.extend(expand_inputs({"inputs": [item]}, root))
        else:
            paths.append(root / item)
    return paths


def render_plan(experiment: str | None = None) -> str:
    root = repo_root()
    blocks = []
    for path in iter_experiment_paths():
        cfg_id = load_experiment(path)["id"]
        if experiment is not None and cfg_id != experiment:
            continue
        blocks.append(render_experiment(path, root))
    if experiment is not None and not blocks:
        raise SystemExit(f"no experiment named {experiment}")
    blocks.append("dry_run: yes")
    blocks.append("files_written: none")
    return "\n\n".join(blocks)


def show_shipped(experiment: str) -> str:
    root = repo_root()
    match = None
    for path in iter_experiment_paths():
        cfg = load_experiment(path)
        if cfg["id"] == experiment:
            match = cfg
            break
    if match is None:
        raise SystemExit(f"no experiment named {experiment}")
    directory = root / match["shipped_dir"]
    if not directory.is_dir():
        raise SystemExit(f"missing shipped directory {match['shipped_dir']}")
    lines = [f"id: {match['id']}", f"shipped_dir: {match['shipped_dir']}"]
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    if not files:
        lines.append("files: none")
        return "\n".join(lines)
    for item in files:
        rel = item.relative_to(root)
        if item.suffix == ".csv":
            # Count rows without loading the whole frame into a report.
            with item.open(encoding="utf-8") as handle:
                rows = sum(1 for _ in handle) - 1
            lines.append(f"csv {rel} data_rows={rows}")
        else:
            lines.append(f"file {rel} bytes={item.stat().st_size}")
    return "\n".join(lines)
