#!/usr/bin/env python3
"""Significance for cross-embedding-model agreement of per-query K (no API calls).

For every model pair: Spearman rho with asymptotic p-value and a 95% bootstrap CI
(queries resampled within corpus strata), pooled over 360 queries and within each
corpus. Within-corpus rows remove corpus-level K offsets that can inflate the
pooled correlation. Holm correction is applied across the six pairs per group.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

PKG = _REPO / "results" / "paper"
SRC = PKG / "01_embedding_robustness" / "per_query_cross_model.csv"
OUT = PKG / "01_embedding_robustness" / "spearman_k_significance.csv"
MODELS = ["GTE", "BGE-M3", "mGTE", "Qwen3"]
B = 10_000
SEED = 20260930


def rank_rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def boot_ci(df: pd.DataFrame, a: str, b: str, rng: np.random.Generator) -> tuple[float, float]:
    groups = [g[[a, b]].to_numpy(float) for _, g in df.groupby("corpus")]
    stats = np.empty(B)
    for i in range(B):
        sample = np.vstack([g[rng.integers(0, len(g), len(g))] for g in groups])
        stats[i] = rank_rho(sample[:, 0], sample[:, 1])
    return tuple(np.percentile(stats, [2.5, 97.5]))


def main() -> None:
    df = pd.read_csv(SRC)
    if len(df) != 360:
        raise RuntimeError(f"expected 360 rows, got {len(df)}")
    rng = np.random.default_rng(SEED)
    rows = []
    for group in ["pooled", "ap_news", "podcast", "ect_qa"]:
        d = df if group == "pooled" else df[df.corpus == group]
        for a, b in combinations(MODELS, 2):
            res = spearmanr(d[a], d[b])
            lo, hi = boot_ci(d, a, b, rng)
            rows.append(dict(group=group, model_a=a, model_b=b, n=len(d),
                             spearman_rho=float(res.statistic), ci_lo=lo, ci_hi=hi,
                             p_value=float(res.pvalue),
                             primary_three_model_pair=int("Qwen3" not in (a, b))))
    out = pd.DataFrame(rows)
    out["holm_p_within_group"] = np.nan
    for group, idx in out.groupby("group").groups.items():
        out.loc[idx, "holm_p_within_group"] = multipletests(out.loc[idx, "p_value"], method="holm")[1]
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
