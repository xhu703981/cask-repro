"""Retrieval metrics, the v2 judge, token sums, and the paper aggregation.

Retrieval scoring matches evaluate_gte_top500_annotation_pilot.score. A label
of at least relevant_label_min counts as relevant. Judge parsing and the
two-direction resolution match run_aq_k_ablation.py. Context tokens are the
sum of passage n_tokens, which is the protocol definition. Bootstrap size and
seed come from the evaluation config. Shipped CSVs are written only when
overwrite_shipped is true.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cask.config import load_yaml
from cask.paths import repo_root


def load_eval_config(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "evaluation.yaml")
    cfg = load_yaml(path)
    for key in (
        "seed",
        "bootstrap_draws",
        "relevant_label_min",
        "judge_answer_char_limit",
        "criteria",
        "win_score",
        "mixture_pi_local",
        "analysis_dir",
        "shipped_copy",
        "overwrite_shipped",
        "judge_prompt_file",
        "judge_model",
        "judge_temperature",
        "judge_max_tokens",
    ):
        if key not in cfg:
            raise ValueError(f"evaluation config is missing {key}")
    return cfg


def dcg(labels: np.ndarray) -> float:
    return float(np.sum((2.0 ** labels - 1.0) / np.log2(np.arange(2, len(labels) + 2))))


def retrieval_score(order: list[int], labels: dict[int, int], k: int, relevant_min: int) -> dict:
    chosen = order[: min(k, len(order))]
    vals = np.asarray([labels[i] for i in chosen], dtype=int)
    relevant = vals >= relevant_min
    total_rel = sum(v >= relevant_min for v in labels.values())
    precision = float(relevant.mean()) if len(vals) else 0.0
    recall = float(relevant.sum() / total_rel) if total_rel else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ideal = np.sort(np.asarray(list(labels.values()), dtype=int))[::-1][: len(vals)]
    ideal_dcg = dcg(ideal)
    return {
        "k_scored": len(vals),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ndcg": dcg(vals) / ideal_dcg if ideal_dcg else float("nan"),
    }


def context_tokens(units: list[dict], chunk_ids: list[int]) -> int:
    by_row = {unit["row"]: unit["n_tokens"] for unit in units}
    return int(sum(by_row[chunk_id] for chunk_id in chunk_ids))


def clip_answer(text: str, limit) -> str:
    if limit is None:
        return text or ""
    return (text or "")[: int(limit)]


def parse_judge(text: str, criteria: list[str]) -> dict | None:
    text = text.strip()
    out = {}
    for criterion in criteria:
        match = re.search(
            rf'["\']?{criterion}["\']?\s*:\s*(?:\{{[^}}]*?["\']winner["\']\s*:\s*)?["\'](A|B|TIE)["\']',
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            out[criterion] = match.group(1).upper()
    if len(out) == len(criteria):
        return out
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for criterion in criteria:
        val = obj.get(criterion, "TIE")
        if isinstance(val, dict):
            winner = str(val.get("winner", "TIE")).upper()
        else:
            winner = str(val).upper()
        if winner not in {"A", "B", "TIE"}:
            winner = "TIE"
        out[criterion] = winner
    return out


def resolve_pair(forward: dict, reverse: dict, criteria: list[str]) -> dict:
    resolved = {}
    for criterion in criteria:
        left, right = forward[criterion], reverse[criterion]
        if left == "TIE" or right == "TIE":
            resolved[criterion] = "TIE"
        elif left == "A" and right == "B":
            resolved[criterion] = "adaptive"
        elif left == "B" and right == "A":
            resolved[criterion] = "baseline"
        else:
            resolved[criterion] = "TIE"
    counts = {"adaptive": 0, "baseline": 0, "TIE": 0}
    for criterion in criteria:
        counts[resolved[criterion]] += 1
    if counts["adaptive"] > counts["baseline"] and counts["adaptive"] >= 2:
        overall = "adaptive"
    elif counts["baseline"] > counts["adaptive"] and counts["baseline"] >= 2:
        overall = "baseline"
    else:
        overall = "TIE"
    return {"per_criterion": resolved, "overall": overall, "counts": counts}


def holm_adjust(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(values) - rank) * float(values[idx]))
        adjusted[idx] = min(1.0, running)
    return adjusted


def bootstrap_mean(values: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("bootstrap needs at least one value")
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def token_rows(frame: pd.DataFrame, draws: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for baseline, group in frame.groupby("baseline"):
        savings = group["tokens_baseline"].to_numpy(float) - group["tokens_method"].to_numpy(float)
        mean, lo, hi = bootstrap_mean(savings, draws, rng)
        nonzero = savings[savings != 0]
        p_value = 1.0 if len(nonzero) == 0 else float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue)
        rows.append(
            {
                "baseline": baseline,
                "n": len(group),
                "mean_tokens_method": float(group["tokens_method"].mean()),
                "mean_tokens_baseline": float(group["tokens_baseline"].mean()),
                "mean_token_savings": mean,
                "savings_ci_lo": lo,
                "savings_ci_hi": hi,
                "wilcoxon_p": p_value,
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out["holm_p"] = holm_adjust(out["wilcoxon_p"].to_numpy())
    return out


def quality_rows(frame: pd.DataFrame, draws: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for baseline, group in frame.groupby("baseline"):
        scores = group["score"].to_numpy(float)
        mean, lo, hi = bootstrap_mean(scores, draws, rng)
        wins = int((group["overall"] == "adaptive").sum())
        losses = int((group["overall"] == "baseline").sum())
        ties = int((group["overall"] == "TIE").sum())
        rows.append(
            {
                "baseline": baseline,
                "n": len(group),
                "win_rate": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "wins": wins,
                "losses": losses,
                "ties": ties,
            }
        )
    return pd.DataFrame(rows)


def mixture_rows(frame: pd.DataFrame, pi_values: list[float], draws: int, rng: np.random.Generator) -> pd.DataFrame:
    """Stratified redraw from paper_significance_and_mixture.mixture_draws.

    Each corpus keeps its row count. Within a corpus the local share is pi.
    """
    rows = []
    for baseline, group in frame.groupby("baseline"):
        for pi in pi_values:
            score_sums = np.zeros(draws)
            total_n = 0
            for corpus in sorted(group["corpus"].unique()):
                block = group[group["corpus"] == corpus]
                n = len(block)
                n_local = int(round(float(pi) * n))
                n_global = n - n_local
                total_n += n
                for scope, take in (("local", n_local), ("global", n_global)):
                    if take == 0:
                        continue
                    subset = block[block["scope"] == scope]
                    if subset.empty:
                        raise ValueError(f"{baseline} {corpus} has no {scope} rows for pi={pi}")
                    idx = rng.integers(0, len(subset), size=(draws, take))
                    score_sums += subset["score"].to_numpy(float)[idx].sum(1)
            win_rate = score_sums / total_n
            lo, hi = np.quantile(win_rate, [0.025, 0.975])
            rows.append(
                {
                    "baseline": baseline,
                    "pi_local": pi,
                    "n_per_draw": total_n,
                    "win_rate": float(win_rate.mean()),
                    "wr_ci_lo": float(lo),
                    "wr_ci_hi": float(hi),
                }
            )
    return pd.DataFrame(rows)


def write_tables(tables: dict[str, pd.DataFrame], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in tables.items():
        path = directory / name
        frame.to_csv(path, index=False)
        written.append(path)
    return written


def copy_shipped(cfg: dict, analysis_dir: Path, root: Path) -> list[str]:
    notes = []
    for item in cfg["shipped_copy"]:
        source = analysis_dir / item["from"]
        dest = root / item["to"]
        if not source.is_file():
            notes.append(f"skip missing {item['from']}")
            continue
        if dest.exists() and not cfg["overwrite_shipped"]:
            notes.append(f"keep existing {item['to']}")
            continue
        if not cfg["overwrite_shipped"]:
            notes.append(f"not copying {item['to']}: overwrite_shipped is false")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
        notes.append(f"wrote {item['to']}")
    return notes


def describe(cfg: dict, root: Path) -> str:
    prompt = root / cfg["judge_prompt_file"]
    lines = [
        "stage: evaluate",
        f"judge_model: {cfg['judge_model']}",
        f"judge_temperature: {cfg['judge_temperature']}",
        f"judge_max_tokens: {cfg['judge_max_tokens']}",
        f"judge_prompt_file: {'present' if prompt.is_file() else 'MISSING'} {cfg['judge_prompt_file']}",
        f"judge_answer_char_limit: {cfg['judge_answer_char_limit']}",
        f"relevant_label_min: {cfg['relevant_label_min']}",
        f"bootstrap_draws: {cfg['bootstrap_draws']}",
        f"seed: {cfg['seed']}",
        f"mixture_pi_local: {cfg['mixture_pi_local']}",
        f"analysis_dir: {cfg['analysis_dir']}",
        f"overwrite_shipped: {cfg['overwrite_shipped']}",
        "criteria: " + ",".join(cfg["criteria"]),
    ]
    for item in cfg["shipped_copy"]:
        lines.append(f"shipped_copy: {item['from']} -> {item['to']}")
    lines.append("network_calls: no")
    lines.append("files_written: none")
    return "\n".join(lines)
