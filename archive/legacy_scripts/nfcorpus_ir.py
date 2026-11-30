#!/usr/bin/env python3
"""Fourth corpus: NFCorpus (BEIR test split), retrieval metrics only, no API calls.

3,633 PubMed documents (one passage each, ~340 tokens), 323 test queries with human-curated
relevance (NutritionFacts.org citation links). The number of relevant documents per query ranges
from 1 to 475. Main relevance: score >= 1; strict variant: score >= 2. Ranking is full-corpus GTE
dense order; there is no candidate pool, so budgets are not capped at 350 (sweep and oracle go to
600). Writes result for paper/17_nfcorpus/.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
from multihop_rag_ir import embed, evt_cutoffs, taguchi  # noqa: E402

WS = _REPO
RAW = WS.parent / "data" / "_raw" / "nfcorpus"
WORK = WS / "results" / "nfcorpus"
OUT = WS / "results" / "paper" / "17_nfcorpus"
MAXK = 600
KS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500]
SEED = 20260930


def f1_curve(order, rel):
    hits = np.cumsum(np.isin(order[:MAXK], list(rel)))
    ks = np.arange(1, MAXK + 1)
    return np.where(hits > 0, 2 * hits / (ks + len(rel)), 0.0)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_parquet(RAW / "corpus" / "corpus-00000-of-00001.parquet")
    queries = pd.read_parquet(RAW / "queries" / "queries-00000-of-00001.parquet").set_index("_id").text
    qrels = pd.read_csv(RAW / "qrels" / "test.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
    pos = {d: i for i, d in enumerate(corpus["_id"])}
    qids = sorted(qrels["query-id"].unique())
    texts = (corpus.title.fillna("") + "\n\n" + corpus.text.fillna("")).str.strip().tolist()

    D = cc.norm(embed(texts, WORK / "gte_doc_emb.npy"))
    Q = cc.norm(embed([queries[q] for q in qids], WORK / "gte_query_emb.npy"))
    b = (np.linalg.norm(D.sum(0)) ** 2 - len(D)) / (len(D) * (len(D) - 1))   # all-pairs b
    g = b / (1 - b)
    S = D @ Q.T
    z = (S.max(0) - S) / S.std(0)
    order = np.argsort(-S, axis=0).T
    top = -np.sort(-S, axis=0)[:350].T
    with ProcessPoolExecutor(8) as ex:
        evt = list(ex.map(evt_cutoffs, top, chunksize=16))
    N = len(D)
    K = pd.DataFrame({
        "CASK": np.minimum(np.maximum(np.ceil(g * np.exp(-z / math.sqrt(g)).sum(0)), 1), N).astype(int),
        "S1 (uncalibrated)": np.minimum(np.maximum(np.ceil(np.exp(-z).sum(0)), 1), N).astype(int),
        "Adaptive-k": [taguchi(S[:, j]) for j in range(S.shape[1])],
        "TAA-k": [a for a, _ in evt], "Surprise": [s_ for _, s_ in evt],
        **{f"Fixed-{k}": k for k in (10, 100, 300)},
    }, index=qids)

    summary, sweep_rows, info = [], [], dict(n_docs=N, n_queries=len(qids), b=b, T=math.sqrt(g), T2=g)
    rng = np.random.default_rng(SEED)
    for label, thr in (("all_relevant", 1), ("directly_cited", 2)):
        rel = {q: {pos[d] for d in qrels[(qrels["query-id"] == q) & (qrels.score >= thr)]["corpus-id"] if d in pos}
               for q in qids}
        keep = [j for j, q in enumerate(qids) if rel[q]]
        curves = {j: f1_curve(order[j], rel[qids[j]]) for j in keep}
        n_rel = np.array([len(rel[qids[j]]) for j in keep])
        orc = np.array([int(np.argmax(curves[j])) + 1 for j in keep])
        info[f"{label}_n_queries"] = len(keep)
        info[f"{label}_n_rel_quantiles_0_25_50_75_100"] = np.percentile(n_rel, [0, 25, 50, 75, 100]).tolist()
        info[f"{label}_oracle_K_median"] = float(np.median(orc))
        broad = n_rel >= np.percentile(n_rel, 75)
        narrow = n_rel <= np.percentile(n_rel, 25)
        f1s = {}
        for m in K.columns:
            k = K[m].to_numpy()[keep]
            f1s[m] = np.array([curves[j][min(kk, MAXK) - 1] for j, kk in zip(keep, k)])
            const = np.ptp(k) == 0
            rec = dict(relevance=label, method=m, mean_K=k.mean(), median_K=float(np.median(k)), F1=f1s[m].mean(),
                       rho_n_relevant=np.nan if const else spearmanr(k, n_rel).statistic,
                       rho_oracle=np.nan if const else spearmanr(k, orc).statistic,
                       auc_broad_vs_narrow=np.nan if const else roc_auc_score(
                           np.r_[np.ones(broad.sum()), np.zeros(narrow.sum())], np.r_[k[broad], k[narrow]]),
                       mae_oracle=float(np.mean(np.abs(k - orc))),
                       median_log2_K_over_oracle=float(np.median(np.log2(k / orc))),
                       median_K_over_n_relevant=float(np.median(k / n_rel)))
            summary.append(rec)
        for m in K.columns:
            if m != "CASK":
                d = f1s["CASK"] - f1s[m]
                bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
                summary[[i for i, r in enumerate(summary) if r["relevance"] == label and r["method"] == m][0]].update(
                    F1_CASK_minus=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5))
        sweep_rows.append({"relevance": label, "CASK": f1s["CASK"].mean(),
                           **{k: float(np.mean([curves[j][k - 1] for j in keep])) for k in KS}})
    summ, sweep = pd.DataFrame(summary), pd.DataFrame(sweep_rows)
    sweep["best_fixed_K"] = sweep[KS].idxmax(axis=1)
    sweep["best_fixed_F1"] = sweep[KS].max(axis=1)
    summ.to_csv(OUT / "summary.csv", index=False)
    sweep.to_csv(OUT / "fixedk_sweep.csv", index=False)
    K.to_csv(OUT / "per_query_K.csv")
    (OUT / "corpus_info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(info, indent=2, default=float))
    for label, gdf in summ.groupby("relevance", sort=False):
        print(f"\n== relevance: {label}")
        print(gdf.drop(columns="relevance").set_index("method").round(3).T.to_string())
    print("\n== fixed-K sweep (F1)")
    print(sweep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
