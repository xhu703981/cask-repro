"""CLI for the CASK reproduction repo."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from cask import __version__
from cask.paths import repo_root


def _doctor() -> int:
    root = repo_root()
    missing = []
    for rel in (
        "src/cask/method.py",
        "src/cask/pipeline.py",
        "configs/cask_method.yaml",
        "configs/corpora.yaml",
        "configs/generation.yaml",
        "configs/primary_pipeline.yaml",
        "third_party/taa-k/surprise.py",
        "third_party/taa-k/TAA-k.py",
        "third_party/adaptive-k-retrieval/retriever.py",
    ):
        if not (root / rel).is_file():
            missing.append(rel)
    print(f"cask {__version__}")
    print(f"python {platform.python_version()}")
    print(f"repo {root}")
    for name in ("numpy", "pandas", "scipy", "yaml", "rank_bm25"):
        try:
            module = __import__(name)
        except ImportError:
            print(f"import {name} MISSING")
            missing.append(name)
        else:
            version = getattr(module, "__version__", None)
            if version is None:
                try:
                    version = __import__("importlib.metadata", fromlist=["version"]).version(
                        "rank-bm25" if name == "rank_bm25" else name
                    )
                except __import__("importlib.metadata", fromlist=["PackageNotFoundError"]).PackageNotFoundError:
                    version = "unknown"
            print(f"import {name} {version}")
    key = "set" if __import__("os").environ.get("OPENROUTER_API_KEY") else "unset"
    print(f"OPENROUTER_API_KEY {key}")
    print("network_calls: no")
    if missing:
        print("doctor failed: " + ", ".join(missing))
        return 1
    print("doctor ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cask", description="CASK reproduction commands")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check imports and repo files. Makes no network calls.")

    plan = sub.add_parser("plan", help="Print each paper result, its command, and which inputs exist.")
    plan.add_argument("--experiment", default=None)
    plan.add_argument("--dry-run", action="store_true")

    show = sub.add_parser("show", help="Print row counts for one shipped results/paper directory.")
    show.add_argument("--experiment", required=True)

    estimate = sub.add_parser("estimate", help="Compute K-hat, or print the resolved inputs with --dry-run.")
    estimate.add_argument("--config", required=True, type=Path)
    estimate.add_argument("--output", type=Path)
    estimate.add_argument("--dry-run", action="store_true")

    smoke = sub.add_parser("smoke", help="Run the formula check and the stubbed pipeline. No network.")
    smoke.add_argument("--evidence", required=True, type=Path)

    pipeline = sub.add_parser("pipeline", help="Run every stage, or resolve them with --dry-run.")
    pipeline.add_argument("--config", required=True, type=Path)
    pipeline.add_argument("--dry-run", action="store_true")
    pipeline.add_argument("--run-dir", type=Path)

    for name, help_text in (
        ("corpus", "Resolve passage tables, query packs, and sentence maps."),
        ("embed", "Resolve embedding model ids, revisions, and matrix paths."),
        ("retrieve", "Resolve the dense pool, reranker, hybrid fusion, and baselines."),
        ("generate", "Resolve the generator, prompt, and context limit."),
        ("evaluate", "Resolve judge settings and the shipped-table copy map."),
    ):
        stage = sub.add_parser(name, help=help_text)
        stage.add_argument("--config", required=True, type=Path)
        stage.add_argument("--dry-run", action="store_true")
        stage.add_argument("--run-dir", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return _doctor()
    if args.cmd == "plan":
        from cask.plan import render_plan

        print(render_plan(args.experiment))
        return 0
    if args.cmd == "show":
        from cask.plan import show_shipped

        print(show_shipped(args.experiment))
        return 0
    if args.cmd == "estimate":
        from cask.estimate import run_estimate

        return run_estimate(args.config, args.output, args.dry_run)
    if args.cmd == "smoke":
        from cask.smoke import run_smoke

        return run_smoke(args.evidence)
    if args.cmd in {"pipeline", "corpus", "embed", "retrieve", "generate", "evaluate"}:
        from cask.pipeline import run_stage

        return run_stage(args.cmd, args.config, dry_run=args.dry_run, run_dir=args.run_dir)
    return 2


if __name__ == "__main__":
    sys.exit(main())
