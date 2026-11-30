#!/usr/bin/env python3
"""Does a signal track the oracle depth *within* a scope (local vs local, global vs global)?

Every AutoQ global question contains "Across the dataset", so local/global AUC can be read off the
question wording. Correlating with the F1-optimal oracle depth inside each corpus x scope cell removes
that artifact. Writes result for paper/12_reviewer_checks/within_scope_oracle.csv. No API calls.
"""
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PKG = _REPO / "results" / "paper"
abl = pd.read_csv(PKG / "11_ablation" / "per_query_ablation.csv", dtype={"question_id": str})
llm = pd.read_csv(PKG / "13_llm_k_baseline" / "per_query_llm_k.csv", dtype={"question_id": str})
q = pd.read_csv(PKG / "00_key_tables" / "gte_budgets_360.csv", dtype={"question_id": str})
d = abl.merge(llm[["question_id", "K_llm"]], on="question_id").merge(q[["question_id", "question"]], on="question_id")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cask_reviewer_checks import load_corpora  # noqa: E402

sig = {}
for c, x in load_corpora().items():
    S = x["D"] @ x["Q"].T
    srt = -np.sort(-S, axis=0)
    mu = S.mean(0)
    for i, k in enumerate(x["keys"]):
        sig[k[2]] = dict(top1=srt[0, i], NQC_100=srt[:100, i].std() / abs(mu[i]), WIG_10=srt[:10, i].mean() - mu[i])
d = d.join(pd.DataFrame.from_dict(sig, orient="index"), on="question_id")
d["query_words"] = d.question.str.split().str.len()

signals = {"CASK": "K_CASK", "S1 (no calibration)": "K_S1", "LLM-K": "K_llm", "top-1 similarity": "top1",
           "NQC@100": "NQC_100", "WIG@10": "WIG_10", "query length": "query_words"}
rows = []
for name, col in signals.items():
    cells = {f"{c}/{s}": spearmanr(g[col], g.K_oracle).statistic for (c, s), g in d.groupby(["corpus", "scope"])}
    rows.append(dict(signal=name, mean_within_scope_rho=np.mean(list(cells.values())),
                     local_mean=np.mean([v for k, v in cells.items() if k.endswith("local")]),
                     global_mean=np.mean([v for k, v in cells.items() if k.endswith("global")]), **cells))
out = pd.DataFrame(rows)
out.to_csv(PKG / "12_reviewer_checks" / "within_scope_oracle.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
print("\n'Across the dataset' in global questions:", d[d.scope == "global"].question.str.contains("Across the dataset", case=False).mean(),
      " in local:", d[d.scope == "local"].question.str.contains("Across the dataset", case=False).mean())
