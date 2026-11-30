#!/usr/bin/env python3
"""Compute Taguchi Adaptive-k budgets for residual-k3 mainline queries.

Paper-faithful gap rule from benchmarkqed/136_taguchi_adaptive_k_retrieve_answer.py:
  largest adjacent gap with ignore_extreme=0.0, ignore_extreme_tail=0.1,
  retrieve_more=5, then K = raw_threshold_index + 1 + retrieve_more, clip to [1,300].

Candidate pool: FULL corpus dense scores (same as residual-k3 K selection in
compute_residual_k3_new.py / METHOD.md). Embeddings from residual_k3_workspace
benchmarkqed/embeddings. Query keys filtered to per_query_k3.csv for
ap_news, podcast, ect_qa only.
"""
from __future__ import annotations

import json
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

ROOT = _REPO
WS = _REPO
B = WS / "benchmarkqed"
EMB = B / "embeddings"
OUT = WS / "archive" / "residual_k3" / "k_budgets"
K3_CSV = OUT / "per_query_k3.csv"

# Reuse paper-faithful defaults from 136_taguchi_adaptive_k_retrieve_answer.py
IGNORE_EXTREME = 0.0
IGNORE_EXTREME_TAIL = 0.1
RETRIEVE_MORE = 5
K_MIN, K_MAX = 1, 300

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def taguchi_largest_gap_k(
    sorted_scores: np.ndarray,
    ignore_extreme: float | int = IGNORE_EXTREME,
    ignore_extreme_tail: float | int = IGNORE_EXTREME_TAIL,
    retrieve_more: int | float = RETRIEVE_MORE,
) -> tuple[int, int, float]:
    """Return (final_k_before_global_clip, raw_threshold_index, largest_gap)."""
    n = len(sorted_scores)
    if n < 2:
        return n, 0, 0.0

    if isinstance(ignore_extreme, float):
        cut_head = int((n - 1) * ignore_extreme)
    else:
        cut_head = int(ignore_extreme)
    if isinstance(ignore_extreme_tail, float):
        cut_tail = int((n - 1) * ignore_extreme_tail)
    else:
        cut_tail = int(ignore_extreme_tail)

    gaps = np.diff(sorted_scores)
    if cut_tail == 0:
        search = gaps[cut_head:]
        offset = cut_head
    else:
        search = gaps[cut_head:-cut_tail]
        offset = cut_head
    if len(search) == 0:
        raw_threshold = int(np.argmin(gaps))
    else:
        raw_threshold = int(np.argmin(search) + offset)

    threshold = raw_threshold
    if retrieve_more:
        if isinstance(retrieve_more, float):
            threshold = int(threshold * retrieve_more)
        else:
            threshold = threshold + int(retrieve_more)

    # Official inclusive cutoff: indices while i <= threshold => +1 docs
    k = max(1, min(n, threshold + 1))
    gap = (
        float(sorted_scores[raw_threshold] - sorted_scores[raw_threshold + 1])
        if raw_threshold + 1 < n
        else 0.0
    )
    return k, raw_threshold, gap


def main() -> None:
    k3 = pd.read_csv(K3_CSV)
    k3 = k3[k3.corpus.isin(CORPORA)].copy()
    k3["question_id"] = k3["question_id"].astype(str)
    key_set = set(zip(k3.corpus, k3.qtype, k3.question_id))
    print(f"Target keys from per_query_k3.csv: {len(key_set)}")

    rows = []
    for corpus in CORPORA:
        D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
        n_docs = int(D.shape[0])
        print(f"{corpus} full-corpus pool N={n_docs}", flush=True)
        for qtype in QTYPES:
            qpath = B / corpus / "queries" / f"{qtype}.json"
            epath = EMB / f"{corpus}_{qtype}_q_emb.npy"
            qs = json.loads(qpath.read_text(encoding="utf-8"))
            Q = l2_normalize(np.load(epath))
            assert len(qs) == len(Q), (corpus, qtype, len(qs), len(Q))
            scope = "local" if "local" in qtype else "global"
            for qobj, qe in zip(qs, Q):
                qid = str(qobj["id"])
                if (corpus, qtype, qid) not in key_set:
                    continue
                scores = D @ qe
                order = np.argsort(-scores)
                # FULL corpus candidate pool (residual-k3 K-selection pool)
                sorted_scores = scores[order]
                k_raw, raw_thr, gap = taguchi_largest_gap_k(sorted_scores)
                K = int(min(K_MAX, max(K_MIN, k_raw)))
                rows.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        scope=scope,
                        question_id=qid,
                        K=K,
                        raw_threshold_index=int(raw_thr),
                        largest_gap=gap,
                        candidate_pool=n_docs,
                        retrieve_more=RETRIEVE_MORE,
                    )
                )
            print(f"  {qtype}: done", flush=True)

    df = pd.DataFrame(rows)
    # Preserve k3 key order
    order_df = k3[["corpus", "qtype", "question_id"]].drop_duplicates()
    df = order_df.merge(df, on=["corpus", "qtype", "question_id"], how="left")
    assert df["K"].notna().all(), "missing Taguchi K for some k3 keys"
    assert len(df) == len(key_set), (len(df), len(key_set))

    out_csv = OUT / "per_query_taguchi.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} rows)")

    # Summary mean/median by corpus x scope
    lines = [
        "# Taguchi Adaptive-k summary",
        "",
        "Rule: largest adjacent gap; `ignore_extreme=0.0`, `ignore_extreme_tail=0.1`,",
        f"`retrieve_more={RETRIEVE_MORE}`; `K = clip(raw_threshold_index + 1 + retrieve_more, {K_MIN}, {K_MAX})`.",
        "",
        "**Candidate pool:** full corpus dense cosine scores (same pool residual-k3 uses",
        "for K selection in `compute_residual_k3_new.py`). Not top-350 (that pool is for",
        "reranking at answer time).",
        "",
        "Embeddings: `benchmarkqed/embeddings/{corpus}_doc_emb.npy`",
        "and `{corpus}_{qtype}_q_emb.npy`.",
        "",
        "Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for",
        "ap_news / podcast / ect_qa only.",
        "",
        "## Mean / median K by corpus × scope",
        "",
        "| corpus | scope | n | mean_K | median_K | min_K | max_K |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    g = (
        df.groupby(["corpus", "scope"], sort=True)["K"]
        .agg(n="count", mean_K="mean", median_K="median", min_K="min", max_K="max")
        .reset_index()
    )
    for r in g.itertuples(index=False):
        lines.append(
            f"| {r.corpus} | {r.scope} | {int(r.n)} | {r.mean_K:.2f} | {r.median_K:.1f} | {int(r.min_K)} | {int(r.max_K)} |"
        )

    lines += [
        "",
        "## Mean K by corpus (all scopes)",
        "",
        "| corpus | n | mean_K | median_K |",
        "|---|---:|---:|---:|",
    ]
    gc = (
        df.groupby("corpus", sort=True)["K"]
        .agg(n="count", mean_K="mean", median_K="median")
        .reset_index()
    )
    for r in gc.itertuples(index=False):
        lines.append(f"| {r.corpus} | {int(r.n)} | {r.mean_K:.2f} | {r.median_K:.1f} |")

    lines += [
        "",
        f"Overall mean K: **{df['K'].mean():.2f}**, median: **{df['K'].median():.1f}** (n={len(df)}).",
        "",
    ]
    summary = OUT / "SUMMARY_taguchi.md"
    summary.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {summary}")
    print(gc.to_string(index=False))
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
