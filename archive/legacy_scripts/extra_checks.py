#!/usr/bin/env python3
"""Small follow-up checks (no API calls). Writes into result for paper/12_reviewer_checks/.

1. LLM-K rescaled: LLM budgets multiplied by one constant so their mean equals CASK's (scale-free
   comparison), and rank-matched (LLM order, CASK's budget distribution).
2. Topic sub-corpora: bootstrap CI of rho(b, bias_S1) resampling sub-corpora within parent corpus;
   within-parent correlations; partial Spearman controlling for log N and for question count.
3. External corpora: median K and median K/oracle ratio for the appendix table.
"""
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cask_reviewer_checks import Evaluator  # noqa: E402

PKG = _REPO / "results" / "paper"
OUT = PKG / "12_reviewer_checks"
rng = np.random.default_rng(20260930)
out = {}

# 1 ---------------------------------------------------------------- LLM-K rescaled
d = pd.read_csv(PKG / "13_llm_k_baseline" / "per_query_llm_k.csv", dtype={"question_id": str})
E = Evaluator()
c = d.K_CASK.mean() / d.K_llm.mean()
d["K_llm_scaled"] = np.minimum(np.ceil(c * d.K_llm), 350).astype(int)
ranks = rankdata(d.K_llm, method="ordinal") - 1
d["K_llm_rankmatched"] = np.sort(d.K_CASK.to_numpy())[ranks]
for col in ("K_llm_scaled", "K_llm_rankmatched"):
    d["F1_" + col] = [E.f1((r.corpus, r.qtype, r.question_id), getattr(r, col)) for r in d.itertuples()]
    delta = (d.F1_CASK - d["F1_" + col]).to_numpy()
    bs = [rng.choice(delta, len(delta)).mean() for _ in range(10_000)]
    out[f"llm_{col}"] = dict(scale=c, F1=d["F1_" + col].mean(), F1_CASK=d.F1_CASK.mean(), delta=delta.mean(),
                             ci=list(np.percentile(bs, [2.5, 97.5])))

# 2 ---------------------------------------------------------------- sub-corpus robustness
m = pd.read_csv(PKG / "16_subcorpus" / "topic_subcorpora_summary.csv").drop_duplicates(
    ["corpus", "n_chunks", "n_queries", "b"]).reset_index(drop=True)
groups = [np.flatnonzero(m.corpus == p) for p in m.corpus.unique()]
boot_s1, boot_sd = [], []
for _ in range(10_000):
    idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
    s = m.iloc[idx]
    if s.b.nunique() > 2:
        boot_s1.append(spearmanr(s.b, s.bias_S1).statistic)
        boot_sd.append(1 - s.bias_CASK.std() / s.bias_S1.std())


def partial_spearman(x, y, z):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(v) for v in z])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


out["subcorpus"] = dict(
    n=len(m), rho_b_biasS1=spearmanr(m.b, m.bias_S1).statistic,
    rho_ci_stratified=list(np.nanpercentile(boot_s1, [2.5, 97.5])),
    sd_reduction=1 - m.bias_CASK.std() / m.bias_S1.std(),
    sd_reduction_ci_stratified=list(np.percentile(boot_sd, [2.5, 97.5])),
    rho_logN_biasS1=spearmanr(np.log(m.n_chunks), m.bias_S1).statistic,
    rho_b_logN=spearmanr(m.b, np.log(m.n_chunks)).statistic,
    partial_rho_b_biasS1_given_logN=partial_spearman(m.b, m.bias_S1, [np.log(m.n_chunks)]),
    partial_rho_b_biasS1_given_logN_nq=partial_spearman(m.b, m.bias_S1, [np.log(m.n_chunks), m.n_queries]),
    within_parent_rho={p: spearmanr(g.b, g.bias_S1).statistic for p, g in m.groupby("corpus")},
)

# 3 ---------------------------------------------------------------- external medians
ext = {}
mh = pd.read_csv(PKG / "14_multihop_rag" / "per_query.csv")
ext["MultiHop"] = dict(median_K=float(mh.K_CASK.median()), median_ratio=float(2 ** np.median(np.log2(mh.K_CASK / mh.K_oracle))))
for n in ("novel", "medical"):
    g = pd.read_csv(PKG / "15_graphrag_bench" / f"{n}_per_query.csv")
    h = g[g.K_oracle_silver > 0]
    ext[n] = dict(median_K=float(g.K_CASK.median()),
                  median_ratio=float(2 ** np.median(np.log2(h.K_CASK / h.K_oracle_silver))))
out["external"] = ext

import json
(OUT / "extra_checks.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
print(json.dumps(out, indent=2, default=float))
