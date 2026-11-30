#!/usr/bin/env python3
"""NFCorpus with the main-experiment reranker (no API calls).

Reranks each test query's dense top-350 with BAAI/bge-reranker-v2-m3 (sentence-transformers CrossEncoder,
fp32, default max_length, batch 4: identical to gte_k0_vs_k3_aq.py). The ranked list is the reranked
top-350 followed by the dense order. Budgets are unchanged (they are computed before retrieval).
Also tests a semantic broad/narrow split: questions split by the number of relevant documents that lie
in the dense top-350 (the part of the relevance set an embedding can see).
Writes result for paper/17_nfcorpus/reranked_*.csv.
"""
import json
import sys
import time
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402

WS = _REPO
RAW = WS.parent / "data" / "_raw" / "nfcorpus"
WORK = WS / "results" / "nfcorpus"
OUT = WS / "results" / "paper" / "17_nfcorpus"
CACHE = WORK / "rerank_top350.json"
POOL, MAXK, SEED = 350, 600, 20260930
KS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300]


def main():
    corpus = pd.read_parquet(RAW / "corpus" / "corpus-00000-of-00001.parquet")
    queries = pd.read_parquet(RAW / "queries" / "queries-00000-of-00001.parquet").set_index("_id").text
    qrels = pd.read_csv(RAW / "qrels" / "test.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
    pos = {d: i for i, d in enumerate(corpus["_id"])}
    qids = sorted(qrels["query-id"].unique())
    texts = (corpus.title.fillna("") + "\n\n" + corpus.text.fillna("")).str.strip().tolist()
    D = cc.norm(np.load(WORK / "gte_doc_emb.npy"))
    Q = cc.norm(np.load(WORK / "gte_query_emb.npy"))
    S = D @ Q.T
    dense = np.argsort(-S, axis=0).T

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if "--eval-cached" in sys.argv:  # evaluate only the queries already reranked, no model loading
        qids = [q for q in qids if q in cache]
        S = D @ Q.T
        keep = [i for i, q in enumerate(sorted(qrels["query-id"].unique())) if q in cache]
        dense = np.argsort(-S, axis=0).T[keep]
        print(f"evaluating {len(qids)} cached queries (partial)")
    todo = [j for j, q in enumerate(qids) if q not in cache]
    if todo:
        from sentence_transformers import CrossEncoder
        import torch
        model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        for n, j in enumerate(todo, 1):
            top = dense[j][:POOL]
            sc = model.predict([(queries[qids[j]], texts[i]) for i in top], batch_size=4, show_progress_bar=False)
            cache[qids[j]] = [float(x) for x in sc]
            if n % 25 == 0 or n == len(todo):
                CACHE.write_text(json.dumps(cache))
                print(f"reranked {n}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)

    K = pd.read_csv(OUT / "per_query_K.csv", index_col=0)
    K.index = K.index.astype(str)
    rng = np.random.default_rng(SEED)
    rows, sweeps = [], []
    for label, thr in (("all_relevant", 1), ("directly_cited", 2)):
        recs = []
        for j, q in enumerate(qids):
            rel = {pos[d] for d in qrels[(qrels["query-id"] == q) & (qrels.score >= thr)]["corpus-id"] if d in pos}
            if not rel:
                continue
            top = dense[j][:POOL]
            order = np.r_[top[np.argsort(-np.asarray(cache[q]))], dense[j][POOL:MAXK]]
            hits = np.cumsum(np.isin(order, list(rel)))
            ks = np.arange(1, MAXK + 1)
            f1 = np.where(hits > 0, 2 * hits / (ks + len(rel)), 0.0)
            recs.append(dict(q=q, f1=f1, orc=int(np.argmax(f1)) + 1, n_rel=len(rel),
                             n_rel_top350=int(np.isin(top, list(rel)).sum())))
        n_sem = np.array([r["n_rel_top350"] for r in recs])
        orc = np.array([r["orc"] for r in recs])
        broad, narrow = n_sem >= np.percentile(n_sem, 75), n_sem <= np.percentile(n_sem, 25)
        f1s = {}
        for m in K.columns:
            k = K.loc[[r["q"] for r in recs], m].to_numpy()
            f1s[m] = np.array([r["f1"][min(kk, MAXK) - 1] for r, kk in zip(recs, k)])
            const = np.ptp(k) == 0
            rows.append(dict(relevance=label, method=m, F1_reranked=f1s[m].mean(),
                             rho_oracle_reranked=np.nan if const else spearmanr(k, orc).statistic,
                             rho_n_rel_in_top350=np.nan if const else spearmanr(k, n_sem).statistic,
                             auc_broad_vs_narrow_semantic=np.nan if const else roc_auc_score(
                                 np.r_[np.ones(broad.sum()), np.zeros(narrow.sum())], np.r_[k[broad], k[narrow]]),
                             median_log2_K_over_oracle=float(np.median(np.log2(k / orc)))))
        for m in K.columns:
            if m != "CASK":
                d = f1s["CASK"] - f1s[m]
                bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
                rows[[i for i, r in enumerate(rows) if r["relevance"] == label and r["method"] == m][0]].update(
                    F1_CASK_minus=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5))
        sweeps.append({"relevance": label, "CASK": f1s["CASK"].mean(), "median_oracle_K": float(np.median(orc)),
                       "n_rel_in_top350_quantiles": np.percentile(n_sem, [0, 25, 50, 75, 100]).tolist(),
                       **{k: float(np.mean([r["f1"][k - 1] for r in recs])) for k in KS}})
    out, sw = pd.DataFrame(rows), pd.DataFrame(sweeps)
    sw["best_fixed_K"] = sw[KS].idxmax(axis=1)
    sw["best_fixed_F1"] = sw[KS].max(axis=1)
    out.to_csv(OUT / "reranked_summary.csv", index=False)
    sw.to_csv(OUT / "reranked_fixedk_sweep.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for label, gdf in out.groupby("relevance", sort=False):
        print(f"\n== {label} (reranked)")
        print(gdf.drop(columns="relevance").set_index("method").round(3).T.to_string())
    print("\n== fixed-K sweep, reranked")
    print(sw.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
