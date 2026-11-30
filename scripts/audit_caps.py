#!/usr/bin/env python3
"""Write docs/CAPS_AUDIT.md from a scan of Python sources.

The disposition is a rule, not a second reading of the paper. The header states
the rules. Every matching line is in the table.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "CAPS_AUDIT.md"
PATTERNS = [
    ("argparse_default", re.compile(r"default\s*=")),
    ("clip", re.compile(r"\bclip\b|np\.clip")),
    ("floor_1e", re.compile(r"1e-12|1e-10")),
    ("n_ref", re.compile(r"N_REF|\b3037\b")),
    ("max_tokens_8192", re.compile(r"\b8192\b")),
    ("judge_char_cut", re.compile(r"12000")),
    ("k_max_name", re.compile(r"K_MAX|TOP_POOL|TOP350|evaluation_pool")),
    ("pool_350", re.compile(r"\b350\b")),
    ("cap_300", re.compile(r"\b300\b")),
    ("max_tokens_kw", re.compile(r"max_tokens")),
    ("bound_call", re.compile(r"np\.(?:minimum|maximum)|\b(?:min|max)\(")),
]
# A bare min or max is recorded only when the same line also names a cap.
CAP_TOKEN = re.compile(r"300|350|8192|12000|3037|1e-1[02]|K_MAX|TOP_POOL|clip|max_tokens|evaluation_pool")


def disposition(rel: str, kind: str, text: str) -> str:
    if rel.startswith("src/cask/method.py"):
        if "max(1" in text or "ceil" in text:
            return "Kept. This is the paper formula max(1, ceil(...))."
        if "executed_k" in text or "evaluation_pool" in text:
            return "Kept as executed_k. The pool is a required argument with no default."
        if "1e-" in text:
            return "Removed behavior. The message says the code does not substitute this floor."
        return "Method source. Not an added cap."
    if rel.startswith("src/cask/"):
        if "default=" in text and "argparse" not in text and "default=None" in text.replace(" ", ""):
            return "CLI default None. The caller must pass the path or the flag."
        if "default=" in text:
            return "CLI store_true or optional flag. It does not set K, temperature, or max_tokens."
        return "Package source. The estimator is src/cask/method.py."
    if "1e-12" in text or "1e-10" in text:
        return "Author decision. Floor remains in the archived script. src/cask raises instead."
    if "12000" in text:
        return "Author decision. Judge text is cut to 12000 characters in the archived runner. Not copied into src/cask."
    if "8192" in text or "max_tokens" in text:
        return "Author decision. Archived call uses this output limit. configs/generation.yaml sets max_tokens to null because the paper does not state a cap."
    if "3037" in text or "N_REF" in text:
        return "Kept as an explicit legacy config. configs/experiments/00_published_budgets.yaml sets n_ref to 3037. The paper formula does not use it. The archived script still has the literal."
    if "cap800" in text or "_cap800" in text:
        return "Kept as the named cap800 dump under benchmarkqed/podcast/eval/_cap800_backup. Not a CASK default."
    if kind in {"cap_300", "clip"} or ("300" in text and ("min(" in text or "clip" in text or "K_MAX" in text)):
        return "Archived. The paper removed the estimator cap of 300. Left in the historical script so a rerun matches that script. Not a default of src/cask. Author decision if a baseline rerun should drop it."
    if "350" in text:
        return "Kept as the named evaluation pool of 350 in configs/primary_pipeline.yaml and estimate configs that request K_eval. Archived scripts still inline 350."
    if kind == "argparse_default":
        return "Archived argparse default. Not copied into the estimator. The new estimate command requires --config and, unless --dry-run, --output."
    return "Archived literal. Listed for review. Not a default of src/cask."


def main() -> None:
    rows: list[tuple[str, int, str, str, str]] = []
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in path.parts for part in (".git", ".venv", "__pycache__")):
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel == "scripts/audit_caps.py":
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            hits = [name for name, pattern in PATTERNS if pattern.search(line)]
            if not hits:
                continue
            if hits == ["bound_call"] and not CAP_TOKEN.search(line):
                continue
            if hits == ["pool_350"] and not CAP_TOKEN.search(line):
                continue
            if hits == ["cap_300"] and not re.search(r"min|max|clip|K|pool|top|cap", line):
                continue
            kind = hits[0]
            snippet = line.strip().replace("|", "/").replace("—", "-").replace("–", "-")
            if len(snippet) > 180:
                snippet = snippet[:177] + "..."
            rows.append((rel, lineno, kind, snippet, disposition(rel, kind, line)))
    lines = [
        "# Cap and default audit",
        "",
        "Scan of Python sources for defaults, clips, floors, and the literals 300, 350, 3037, 8192, and 12000. One row per matching line.",
        "",
        "Rules used for the disposition column:",
        "",
        "- `src/cask/method.py` keeps `max(1, ceil(...))` because that is the paper formula. `executed_k` requires a pool and has no default.",
        "- `configs/cask_method.yaml` is rejected if it contains `evaluation_pool`, `n_ref`, or `max_tokens`. The test is `tests/test_cask.py`.",
        "- The main-experiment pool of 350, fixed K of 10, 100, and 300, self-route 10 and 300, Surprise `p=0.1`, and the hybrid weights are written out in `configs/baselines.yaml` and `configs/primary_pipeline.yaml`.",
        "- `n_ref: 3037` is only in `configs/experiments/00_published_budgets.yaml`.",
        "- Floors `1e-10` and `1e-12`, `max_tokens=8192`, and the 12000-character judge cut stay in `archive/legacy_scripts` until the author decides. They are not in `src/cask`.",
        "- A 300 clip inside an archived baseline runner is the same status. The paper says the estimator cap of 300 was removed. Whether Taguchi, Surprise, and TAA-k should still clip after their own rule is an open question.",
        "",
        f"Matching lines: {len(rows)}.",
        "",
        "| File | Line | Kind | Snippet | Disposition |",
        "|---|---:|---|---|---|",
    ]
    for rel, lineno, kind, snippet, note in rows:
        lines.append(f"| `{rel}` | {lineno} | {kind} | `{snippet}` | {note} |")
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} rows={len(rows)}")


if __name__ == "__main__":
    main()
