#!/usr/bin/env python3
"""Incomplete-qrel IR diagnostic for the GTE common-component mainline.

The available AP/Podcast labels were collected on the old BGE dense top-350
pool.  This script evaluates the current GTE top-350 -> BGE-reranker order while
explicitly separating pooled (unjudged=nonrelevant) and judged-only precision.
These numbers are diagnostics, not complete-qrel IR claims.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

sys.path.insert(0, str(WS / "ir_baselines_20260925"))
import run_ir_baselines as legacy_ir  # noqa: E402

R = WS / "results" / "gte_mainline"
EMB = WS / "embeddings_gte-large-en-v1.5"
QROOT = WS / "benchmarkqed"
CACHE = WS / "caches" / "bge_m3_rerank_gte_top350.json"
OUT = R / "ir_diagnostic_incomplete_qrels"
CORPORA = ["ap_news", "podcast"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
METHOD_PATHS = {
    "common-component": R / "full_common_component_vs_surprise" / "answers_K0_common_component.jsonl",
    "Taguchi": R / "baselines_gen" / "answers_taguchi.jsonl",
    "TAA-k": R / "baselines_gen" / "answers_taa_k_top350.jsonl",
    "Surprise": R / "baselines_gen" / "answers_surprise_top350.jsonl",
    "Self-Route": R / "baselines_gen" / "answers_self_route.jsonl",
    "fixed-10": R / "fixed_baselines_gen" / "answers_fixed_10.jsonl",
    "fixed-100": R / "fixed_baselines_gen" / "answers_fixed_100.jsonl",
    "fixed-300": R / "fixed_baselines_gen" / "answers_fixed_300.jsonl",
    "fixed-matched": R / "fixed_baselines_gen" / "answers_fixed_matched_mean.jsonl",
}


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def jread(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def k_maps() -> dict[str, dict[tuple[str, str, str], int]]:
    out = {}
    for method, path in METHOD_PATHS.items():
        rows = jread(path)
        out[method] = {(r["corpus"], r["qtype"], str(r["question_id"])): int(r["k"])
                       for r in rows if r.get("answer")}
    return out


def dcg(gains: np.ndarray) -> float:
    if not len(gains):
        return 0.0
    return float(np.sum((2.0 ** gains - 1.0) / np.log2(np.arange(2, len(gains) + 2))))


def metrics(order: np.ndarray, labels: dict[int, int], k: int) -> dict:
    picked = order[: min(int(k), len(order))]
    vals = np.asarray([labels.get(int(i), -1) for i in picked], dtype=int)
    judged = vals >= 0
    rel = vals >= 2
    n_known_rel = sum(v >= 2 for v in labels.values())
    rel_n = int(rel.sum())
    pooled_p = rel_n / len(picked) if len(picked) else 0.0
    judged_p = rel_n / int(judged.sum()) if judged.any() else np.nan
    known_r = rel_n / n_known_rel if n_known_rel else np.nan
    f1_pooled = 2 * pooled_p * known_r / (pooled_p + known_r) if pooled_p + known_r else 0.0
    gains = np.where(vals >= 0, vals, 0)
    ideal = np.sort(np.asarray(list(labels.values()), dtype=int))[::-1][:len(picked)]
    idcg = dcg(ideal)
    return dict(k_scored=len(picked), judged_n=int(judged.sum()), judged_fraction=float(judged.mean()),
                relevant_retrieved=rel_n, pooled_precision=pooled_p, judged_precision=judged_p,
                known_recall=known_r, pooled_f1=f1_pooled, pooled_ndcg=dcg(gains) / idcg if idcg else np.nan,
                known_relevant=n_known_rel)


def bootstrap_delta(x: np.ndarray, seed: int = 20260927) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(axis=1)
    lo, hi = np.quantile(b, [.025, .975])
    return float(x.mean()), float(lo), float(hi)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ann = legacy_ir.load_annotations()
    ann = ann[ann.corpus.isin(CORPORA)].copy()
    km = k_maps()
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    rows, coverage = [], []
    for corpus in CORPORA:
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        for qtype in QTYPES:
            Q = norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            qs = json.loads((QROOT / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            for q, qe in zip(qs, Q):
                qid = str(q["id"])
                key = (corpus, qtype, qid)
                a = ann[(ann.corpus == corpus) & (ann.qtype == qtype) & (ann.query_id == qid)]
                if len(a) != 350 or any(key not in x for x in km.values()):
                    continue
                labels = {int(r.original_chunk_index): int(r.label) for r in a.itertuples()}
                dense = np.argsort(-(D @ qe))[:350]
                rr_score = np.asarray([cache[f"{corpus}|{qtype}|{qid}|{int(i)}"] for i in dense], float)
                reranked = dense[np.argsort(-rr_score)]
                annotated = set(labels)
                relset = {i for i, v in labels.items() if v >= 2}
                coverage.append(dict(corpus=corpus, qtype=qtype, question_id=qid,
                                     pool_overlap=len(set(dense) & annotated) / 350,
                                     known_relevant=len(relset),
                                     known_relevant_in_gte=len(set(dense) & relset),
                                     known_relevant_pool_coverage=len(set(dense) & relset) / len(relset)))
                for ranker, order in (("gte_dense", dense), ("gte_to_bge_rerank", reranked)):
                    for method, mp in km.items():
                        rows.append(dict(corpus=corpus, qtype=qtype,
                                         scope="global" if "global" in qtype else "local",
                                         question_id=qid, ranker=ranker, method=method,
                                         **metrics(order, labels, mp[key])))
    pq, cov = pd.DataFrame(rows), pd.DataFrame(coverage)
    pq.to_csv(OUT / "per_query.csv", index=False)
    cov.to_csv(OUT / "qrel_coverage.csv", index=False)
    summary = pq.groupby(["corpus", "ranker", "method"], as_index=False).agg(
        n=("question_id", "size"), mean_K=("k_scored", "mean"), judged_fraction=("judged_fraction", "mean"),
        pooled_precision=("pooled_precision", "mean"), judged_precision=("judged_precision", "mean"),
        known_recall=("known_recall", "mean"), pooled_f1=("pooled_f1", "mean"),
        pooled_ndcg=("pooled_ndcg", "mean"))
    summary.to_csv(OUT / "summary.csv", index=False)

    rr = pq[pq.ranker == "gte_to_bge_rerank"]
    wide = rr.pivot_table(index=["corpus", "qtype", "question_id"], columns="method", values="pooled_f1")
    comparisons = []
    for corpus in ["pooled"] + CORPORA:
        w = wide if corpus == "pooled" else wide.loc[wide.index.get_level_values(0) == corpus]
        for method in METHOD_PATHS:
            if method == "common-component":
                continue
            delta = (w["common-component"] - w[method]).dropna().to_numpy()
            mean, lo, hi = bootstrap_delta(delta)
            comparisons.append(dict(corpus=corpus, baseline=method, n=len(delta), f1_delta=mean, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(comparisons).to_csv(OUT / "paired_f1_deltas.csv", index=False)

    csum = cov.groupby("corpus", as_index=False).agg(
        n=("question_id", "size"), pool_overlap=("pool_overlap", "mean"),
        known_relevant=("known_relevant", "mean"),
        known_relevant_pool_coverage=("known_relevant_pool_coverage", "mean"))
    primary = summary[summary.ranker == "gte_to_bge_rerank"]
    lines = ["# GTE IR diagnostic with incomplete legacy qrels", "",
             "The labels cover the old BGE dense top-350, not the current GTE top-350. Therefore these are pooled diagnostics, not complete-qrel IR metrics.", "",
             "## Qrel coverage", "", "| corpus | n | GTE/annotated pool overlap | mean known relevant | known-relevant coverage in GTE top-350 |",
             "|---|---:|---:|---:|---:|"]
    for r in csum.itertuples():
        lines.append(f"| {r.corpus} | {r.n} | {r.pool_overlap:.3f} | {r.known_relevant:.1f} | {r.known_relevant_pool_coverage:.3f} |")
    lines += ["", "## Current GTE -> BGE-reranker order", "",
              "Pooled precision/F1/nDCG treat unjudged passages as non-relevant; judged precision ignores unjudged passages.", "",
              "| corpus | method | n | mean K | judged@K | pooled P | judged P | known recall | pooled F1 | pooled nDCG |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = list(METHOD_PATHS)
    for corpus in CORPORA:
        for method in order:
            r = primary[(primary.corpus == corpus) & (primary.method == method)].iloc[0]
            lines.append(f"| {corpus} | {method} | {int(r.n)} | {r.mean_K:.1f} | {r.judged_fraction:.3f} | "
                         f"{r.pooled_precision:.3f} | {r.judged_precision:.3f} | {r.known_recall:.3f} | "
                         f"{r.pooled_f1:.3f} | {r.pooled_ndcg:.3f} |")
    lines += ["", "## Interpretation limits", "",
              "- About 43-46% of current GTE top-350 candidates are unjudged, so standard pooled precision and nDCG are biased against content newly retrieved by GTE.",
              "- The labels were produced by an LLM passage-support annotator rather than adjudicated human qrels.",
              "- Methods share the same ranking and differ only in K, so these metrics primarily diagnose cutoff depth, not retrieval ranking quality.",
              "- Use only as appendix/error-analysis evidence unless the current GTE pool is re-annotated.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(csum.round(4).to_string(index=False))
    print(primary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
