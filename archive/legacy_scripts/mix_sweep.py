#!/usr/bin/env python3
"""Does the best fixed K also move with the traffic mix? (no API calls)

For each main corpus and local share pi in {0.2, 0.5, 0.8}, the expected retrieval F1 of a budget is
pi * mean_F1(local) + (1 - pi) * mean_F1(global) (exact reweighting, no resampling). Reranked order,
primary LLM labels. Reports the best fixed K per (corpus, pi), its F1, the F1 of the K tuned at the
balanced mix when traffic shifts, and untuned CASK. Writes result for paper/12_reviewer_checks/.
"""
import sys
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cask_reviewer_checks import Evaluator  # noqa: E402

PKG = _REPO / "results" / "paper"
KS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
PIS = (0.2, 0.5, 0.8)

E = Evaluator()
ab = pd.read_csv(PKG / "11_ablation" / "per_query_ablation.csv", dtype={"question_id": str})
for k in KS:
    ab[f"F1_{k}"] = [E.f1((r.corpus, r.qtype, r.question_id), k) for r in ab.itertuples()]

rows = []
for c, g in ab.groupby("corpus"):
    m = g.groupby("scope")[[f"F1_{k}" for k in KS] + ["F1_CASK"]].mean()
    curves = {pi: pi * m.loc["local"] + (1 - pi) * m.loc["global"] for pi in PIS}
    k_bal = max(KS, key=lambda k: curves[0.5][f"F1_{k}"])
    for pi in PIS:
        cur = curves[pi]
        k_best = max(KS, key=lambda k: cur[f"F1_{k}"])
        rows.append(dict(corpus=c, local_share=pi, best_fixed_K=k_best, best_fixed_F1=cur[f"F1_{k_best}"],
                         K_tuned_at_50=k_bal, F1_K_tuned_at_50=cur[f"F1_{k_bal}"], CASK_F1=cur["F1_CASK"],
                         **{f"F1_K{k}": cur[f"F1_{k}"] for k in KS}))
d = pd.DataFrame(rows)
d.to_csv(PKG / "12_reviewer_checks" / "mix_fixedk_sweep.csv", index=False)
pd.set_option("display.width", 220)
print(d[["corpus", "local_share", "best_fixed_K", "best_fixed_F1", "K_tuned_at_50", "F1_K_tuned_at_50", "CASK_F1"]]
      .round(3).to_string(index=False))
