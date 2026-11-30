#!/usr/bin/env python3
"""Empirical intuition for the two calibration terms (no API calls).

1. Temperature: how far below the best match (in standard deviations, z) do the *relevant* passages of
   a question lie? Compare corpora before and after dividing by the corpus temperature T.
2. Multiplier: ratio of the number of relevant passages to the soft support S_T, per corpus, vs T^2.
Relevant = primary LLM label >= 2 within the labelled top-500 pool. Writes
result for paper/12_reviewer_checks/intuition_*.csv.
"""
import math
import sys
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
from cask_reviewer_checks import Evaluator, load_corpora  # noqa: E402

PKG = _REPO / "results" / "paper"
OUT = PKG / "12_reviewer_checks"
C, E = load_corpora(), Evaluator()
rel_rows, q_rows = [], []
for c, x in C.items():
    D = x["D"]
    b = (np.linalg.norm(D.sum(0)) ** 2 - len(D)) / (len(D) * (len(D) - 1))   # all-pairs b
    T = math.sqrt(b / (1 - b))
    S = D @ x["Q"].T
    Z = (S.max(0) - S) / S.std(0)
    for j, key in enumerate(x["keys"]):
        rel = [cid for cid, l in E.lab[key].items() if l >= 2]
        z = Z[rel, j]
        scope = "global" if "global" in key[1] else "local"
        for v in z:
            rel_rows.append(dict(corpus=c, scope=scope, z=v, z_over_T=v / T))
        s1, sT = np.exp(-Z[:, j]).sum(), np.exp(-Z[:, j] / T).sum()
        q_rows.append(dict(corpus=c, scope=scope, b=b, T=T, T2=T * T, n_rel=len(rel), S1=s1, ST=sT,
                           median_rel_z=float(np.median(z)) if len(z) else np.nan))
R, Qd = pd.DataFrame(rel_rows), pd.DataFrame(q_rows)
R.to_csv(OUT / "intuition_relevant_z.csv", index=False)
Qd.to_csv(OUT / "intuition_per_query.csv", index=False)
pd.set_option("display.width", 200)
summ = R.groupby("corpus").agg(n=("z", "size"), z_q25=("z", lambda v: v.quantile(.25)), z_med=("z", "median"),
                               z_q75=("z", lambda v: v.quantile(.75)), zT_med=("z_over_T", "median"))
summ = summ.join(Qd.groupby("corpus").agg(b=("b", "first"), T=("T", "first"), T2=("T2", "first"),
                                          ratio_rel_over_S1=("n_rel", lambda v: np.nan)))
for c, g in Qd.groupby("corpus"):
    g = g[g.n_rel > 0]
    summ.loc[c, "median_rel_over_S1"] = float(np.median(g.n_rel / g.S1))
    summ.loc[c, "median_rel_over_ST"] = float(np.median(g.n_rel / g.ST))
    summ.loc[c, "median_rel_over_T2ST"] = float(np.median(g.n_rel / (g.T2 * g.ST)))
summ = summ.drop(columns="ratio_rel_over_S1")
print(summ.round(3).to_string())
print("\nby scope, median z of relevant passages:")
print(R.groupby(["corpus", "scope"]).z.median().unstack().round(2))
