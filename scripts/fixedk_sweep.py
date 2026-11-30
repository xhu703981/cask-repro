#!/usr/bin/env python3
"""Is there one fixed K that works everywhere? Retrieval-F1 sweep over fixed budgets (no API calls).

Main corpora: reranked order + primary LLM labels. MultiHop-RAG: dense order + gold evidence.
GraphRAG-Bench: dense order + mapped (silver) evidence. Also reports F1 along the exponent ridge on
the 21 topic sub-corpora. Writes result for paper/12_reviewer_checks/fixedk_sweep.csv and ridge_f1.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
import graphrag_bench_ir as grb  # noqa: E402
import multihop_rag_ir as mh  # noqa: E402
from cask_reviewer_checks import Evaluator  # noqa: E402

PKG = Path(__file__).resolve().parents[1] / "result for paper"
OUT = PKG / "12_reviewer_checks"
KS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
rows = []

# main corpora
E = Evaluator()
ab = pd.read_csv(PKG / "11_ablation" / "per_query_ablation.csv", dtype={"question_id": str})
for c, g in ab.groupby("corpus"):
    keys = [(r.corpus, r.qtype, r.question_id) for r in g.itertuples()]
    rec = dict(corpus=c, ranking="reranked", labels="LLM", CASK=g.F1_CASK.mean())
    for k in KS:
        rec[k] = np.mean([E.f1(key, k) for key in keys])
    rows.append(rec)


def f1_curve(order, rel, ks):
    return {k: np.mean([mh.f1_at(o, r, k) for o, r in zip(order, rel)]) for k in ks}


# MultiHop-RAG
ch = mh.build_chunks()
q, _ = mh.gold(ch)
q = q[q.relevant.map(len) > 0].reset_index(drop=True)
D = cc.norm(np.load(mh.WORK / "gte_doc_emb.npy"))
Q = cc.norm(np.load(mh.WORK / "gte_query_emb.npy"))
order = np.argsort(-(D @ Q.T), axis=0).T
rel = [set(r) for r in q.relevant]
per = pd.read_csv(PKG / "14_multihop_rag" / "per_query.csv")
rows.append({"corpus": "multihop_rag", "ranking": "dense", "labels": "gold",
             "CASK": np.mean([mh.f1_at(o, r, k) for o, r, k in zip(order, rel, per.K_CASK)]), **f1_curve(order, rel, KS)})

# GraphRAG-Bench
for name in ("novel", "medical"):
    chunks, qq = grb.load(name)
    D = cc.norm(np.load(grb.WORK / f"{name}_doc_emb.npy"))
    Q = cc.norm(np.load(grb.WORK / f"{name}_query_emb.npy"))
    has = qq.relevant.map(len).to_numpy() > 0
    order = np.argsort(-(D @ Q.T), axis=0).T[has]
    rel = [set(r) for r in qq.relevant[has]]
    per = pd.read_csv(PKG / "15_graphrag_bench" / f"{name}_per_query.csv")[has]
    rows.append({"corpus": f"graphrag_{name}", "ranking": "dense", "labels": "silver",
                 "CASK": np.mean([mh.f1_at(o, r, k) for o, r, k in zip(order, rel, per.K_CASK)]), **f1_curve(order, rel, KS)})

d = pd.DataFrame(rows)
d["best_fixed_K"] = d[KS].idxmax(axis=1)
d["best_fixed_F1"] = d[KS].max(axis=1)
main = d[d.corpus.isin(["ap_news", "podcast", "ect_qa"])]
d["global_best_K_main"] = main[KS].mean().idxmax()          # one K tuned on the three main corpora
d["F1_at_global_best"] = [r[d.global_best_K_main.iloc[0]] for _, r in d.iterrows()]
d.to_csv(OUT / "fixedk_sweep.csv", index=False)
pd.set_option("display.width", 250)
print(d.round(3).to_string(index=False))

# F1 along the exponent ridge (21 distinct topic sub-corpora)
keep = pd.read_csv(PKG / "16_subcorpus" / "topic_subcorpora_summary.csv").drop_duplicates(
    ["corpus", "n_chunks", "n_queries", "b"]).subcorpus
t = pd.read_csv(PKG / "16_subcorpus" / "topic_subcorpora_per_query.csv")
t = t[t.subcorpus.isin(keep)]
ridge = []
for aT in (0.0, 0.25, 0.5, 0.75, 1.0):
    for aM in (0.0, 0.5, 1.0, 1.5, 2.0):
        bias = t.groupby("subcorpus").apply(lambda h: np.median(np.log2(h[f"K_{aT}_{aM}"] / h.K_oracle)), include_groups=False)
        ridge.append(dict(alpha_T=aT, alpha_M=aM, bias_sd=bias.std(), F1=t[f"F1_{aT}_{aM}"].mean()))
r = pd.DataFrame(ridge).sort_values("bias_sd")
r.to_csv(OUT / "ridge_f1.csv", index=False)
print(r.head(8).round(3).to_string(index=False))
