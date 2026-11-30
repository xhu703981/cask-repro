#!/usr/bin/env python3
"""Sub-corpus analysis of CASK (no API calls). Writes result for paper/16_subcorpus/.

Relevance labels are query-chunk judgments and stay valid inside any sub-corpus; chunks that were
outside a query's labelled full-corpus top-500 count as non-relevant (conservative). All rankings are
GTE dense order restricted to the sub-corpus; the F1-optimal oracle depth is recomputed there.

A. Random document subsampling (25/50/75/100%, 3 seeds): does K scale with the evidence that remains?
B. Topic sub-corpora (k-means on document-mean embeddings, k = 2, 3, 4 per corpus): many corpora with
   different b from the same labels. Tests whether the calibration equalises scale bias across them and
   which (alpha_T, alpha_M) in T = g^a_T, multiplier g^a_M (g = b/(1-b)) does so best.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
from cask_reviewer_checks import Evaluator, load_corpora, scope  # noqa: E402

PKG = _REPO / "results" / "paper"
OUT = PKG / "16_subcorpus"
CAP, MAXK, SEED = 350, 300, 20260930
ALPHAS = [(aT, aM) for aT in (0.0, 0.25, 0.5, 0.75, 1.0) for aM in (0.0, 0.5, 1.0, 1.5, 2.0)]


def taguchi(s):
    s = np.sort(s)[::-1]
    n = len(s)
    tail = int((n - 1) * 0.1)
    gaps = s[:n - 1 - tail] - s[1:n - tail]
    return int(min(max(int(np.argmax(gaps)) + 1 + 5, 1), 300))


def evaluate_sub(D, docs, idx, queries):
    """idx: chunk indices (global ids) of the sub-corpus; queries: list of (key, q_emb, relevant_global_ids).
    Returns per-query rows for every alpha variant plus Adaptive-k."""
    Ds = D[idx]
    b = cc.exact_between_mean(Ds, docs[idx])
    g = b / (1 - b)
    Qm = np.vstack([q for _, q, _ in queries])
    S = Ds @ Qm.T
    z = (S.max(0) - S) / S.std(0)
    sup = {aT: np.exp(-z / g ** aT).sum(0) for aT in {a for a, _ in ALPHAS}}
    pos = {int(c): i for i, c in enumerate(idx)}
    rows = []
    for j, (key, _, rel) in enumerate(queries):
        R = {pos[c] for c in rel if c in pos}
        if not R:
            continue
        order = np.argsort(-S[:, j])[:MAXK]
        hits = np.cumsum(np.isin(order, list(R)))
        ks = np.arange(1, len(order) + 1)
        f1s = np.where(hits > 0, 2 * hits / (ks + len(R)), 0.0)
        orc = int(np.argmax(f1s)) + 1

        def f1(k):
            k = min(int(k), len(order))
            return float(f1s[k - 1])

        rec = dict(corpus=key[0], qtype=key[1], question_id=key[2], scope=scope(key), n_rel=len(R),
                   K_oracle=orc, b=b, N=len(idx))
        for aT, aM in ALPHAS:
            k = min(max(math.ceil(g ** aM * sup[aT][j]), 1), CAP)
            rec[f"K_{aT}_{aM}"], rec[f"F1_{aT}_{aM}"] = k, f1(k)
        k = taguchi(S[:, j])
        rec["K_adaptive_k"], rec["F1_adaptive_k"] = k, f1(k)
        for fk in (10, 100):
            rec[f"F1_fixed_{fk}"] = f1(fk)
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = load_corpora()
    E = Evaluator()
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------ A. random document subsampling
    arows = []
    for c, x in C.items():
        D, docs = x["D"], x["docs"]
        rel = {k: {cid for cid, l in E.lab[k].items() if l >= 2} for k in x["keys"]}
        queries = [(k, x["Q"][i], rel[k]) for i, k in enumerate(x["keys"])]
        udocs = np.unique(docs)
        full = evaluate_sub(D, docs, np.arange(len(D)), queries).set_index("question_id")
        for frac in (0.25, 0.5, 0.75, 1.0):
            for seed in range(3 if frac < 1 else 1):
                keep = rng.choice(udocs, max(2, int(round(frac * len(udocs)))), replace=False)
                idx = np.flatnonzero(np.isin(docs, keep))
                r = evaluate_sub(D, docs, idx, queries)
                r["frac"], r["seed"] = frac, seed
                r["K_full"] = full.loc[r.question_id, "K_0.5_1.0"].to_numpy()
                r["n_rel_full"] = full.loc[r.question_id, "n_rel"].to_numpy()
                arows.append(r)
    A = pd.concat(arows, ignore_index=True)
    A.to_csv(OUT / "random_subsample_per_query.csv", index=False)
    sub = A[A.frac < 1]
    summ = []
    for (c, frac), gdf in A.groupby(["corpus", "frac"]):
        rec = dict(corpus=c, frac=frac, n_query_evals=len(gdf), mean_b=gdf.b.mean(), mean_N=gdf.N.mean())
        for s in ("local", "global"):
            h = gdf[gdf.scope == s]
            rec[f"K_ratio_{s}"] = float(np.median(h["K_0.5_1.0"] / h.K_full))
            rec[f"rel_ratio_{s}"] = float(np.median(h.n_rel / h.n_rel_full))
        rec["bias_log2_CASK"] = float(np.median(np.log2(gdf["K_0.5_1.0"] / gdf.K_oracle)))
        rec["F1_CASK"], rec["F1_adaptive_k"] = gdf["F1_0.5_1.0"].mean(), gdf.F1_adaptive_k.mean()
        rec["F1_fixed_10"], rec["F1_fixed_100"] = gdf.F1_fixed_10.mean(), gdf.F1_fixed_100.mean()
        summ.append(rec)
    As = pd.DataFrame(summ)
    As.to_csv(OUT / "random_subsample_summary.csv", index=False)
    lk = np.log(sub["K_0.5_1.0"] / sub.K_full)
    lr = np.log(sub.n_rel / sub.n_rel_full)
    scaling = dict(spearman_logK_ratio_vs_log_evidence_ratio=spearmanr(lk, lr).statistic,
                   by_scope={s: spearmanr(lk[sub.scope == s], lr[sub.scope == s]).statistic for s in ("local", "global")})

    # ------------------------------------------------ B. topic sub-corpora
    brows, meta = [], []
    for c, x in C.items():
        D, docs = x["D"], x["docs"]
        udocs, inv = np.unique(docs, return_inverse=True)
        cent = np.zeros((len(udocs), D.shape[1]))
        np.add.at(cent, inv, D)
        cent = cc.norm(cent)
        rel = {k: {cid for cid, l in E.lab[k].items() if l >= 2} for k in x["keys"]}
        top1 = (D @ x["Q"].T).argmax(0)
        for k in (2, 3, 4):
            lab_doc = KMeans(k, n_init=10, random_state=SEED).fit_predict(cent)
            lab_chunk = lab_doc[inv]
            for cl in range(k):
                idx = np.flatnonzero(lab_chunk == cl)
                qs = [(key, x["Q"][i], rel[key]) for i, key in enumerate(x["keys"]) if lab_chunk[top1[i]] == cl]
                if len(idx) < 200 or len(qs) < 15:
                    continue
                r = evaluate_sub(D, docs, idx, qs)
                name = f"{c}/k{k}/c{cl}"
                r["subcorpus"] = name
                brows.append(r)
                meta.append(dict(subcorpus=name, corpus=c, n_chunks=len(idx), n_docs=int(np.unique(docs[idx]).size),
                                 n_queries=len(r), b=r.b.iloc[0] if len(r) else np.nan))
    B = pd.concat(brows, ignore_index=True)
    B.to_csv(OUT / "topic_subcorpora_per_query.csv", index=False)
    M = pd.DataFrame(meta)
    grid = []
    per_sub = B.groupby("subcorpus")
    for aT, aM in ALPHAS:
        bias = per_sub.apply(lambda h: float(np.median(np.log2(h[f"K_{aT}_{aM}"] / h.K_oracle))), include_groups=False)
        bvals = per_sub.b.first()
        grid.append(dict(alpha_T=aT, alpha_M=aM, is_cask=int((aT, aM) == (0.5, 1.0)),
                         bias_sd_across_subcorpora=float(bias.std()), bias_range=float(bias.max() - bias.min()),
                         mean_bias=float(bias.mean()), spearman_b_vs_bias=spearmanr(bvals, bias).statistic,
                         F1=float(B[f"F1_{aT}_{aM}"].mean())))
    G = pd.DataFrame(grid)
    G.to_csv(OUT / "topic_alpha_grid.csv", index=False)
    M = M.merge(per_sub.apply(lambda h: pd.Series(dict(
        bias_S1=float(np.median(np.log2(h["K_0.0_0.0"] / h.K_oracle))),
        bias_CASK=float(np.median(np.log2(h["K_0.5_1.0"] / h.K_oracle))),
        F1_CASK=h["F1_0.5_1.0"].mean(), F1_S1=h["F1_0.0_0.0"].mean(), F1_adaptive_k=h.F1_adaptive_k.mean(),
        F1_fixed_10=h.F1_fixed_10.mean(), F1_fixed_100=h.F1_fixed_100.mean())), include_groups=False),
        left_on="subcorpus", right_index=True)
    M.to_csv(OUT / "topic_subcorpora_summary.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("# A. random subsampling\n", As.round(3).to_string(index=False))
    print("scaling:", {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in scaling.items()})
    print("\n# B. topic sub-corpora\n", M.round(3).to_string(index=False))
    print("\nb range:", round(M.b.min(), 3), "-", round(M.b.max(), 3),
          "| spearman(b, bias_S1) =", round(spearmanr(M.b, M.bias_S1).statistic, 3),
          "| spearman(b, bias_CASK) =", round(spearmanr(M.b, M.bias_CASK).statistic, 3))
    print("\n# alpha grid on topic sub-corpora (sorted by bias sd)\n",
          G.sort_values("bias_sd_across_subcorpora").round(3).to_string(index=False))
    pd.Series(scaling).to_json(OUT / "random_subsample_scaling.json")


if __name__ == "__main__":
    main()
