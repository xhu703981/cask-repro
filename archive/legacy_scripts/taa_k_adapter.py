#!/usr/bin/env python3
"""Thin adapter: TAA-k cutoff from dense similarity scores -> per_query_taa_k.csv.

Upstream: third_party/taa-k/ (MIT, 37-ailab).

How to call from sorted descending dense cosine scores `score_list` (list[float]):

  1. kneedle = _knee_detection(score_list, min_topn=MIN_TOPN)   # from reranker.py
  2. windowRadius = int(sqrt(n * log10(max(n, 2))))
  3. windowMin = max(MIN_TOPN, kneedle - windowRadius)
     windowMax = min(n, kneedle + windowRadius)
  4. K = evtCvmWindowTruncation(score_list, windowMin, windowMax, step=1)
     # GPD fit + Cramér-von Mises over tails scores[k:] for k in [windowMin, windowMax]

This script reuses those two functions via importlib (no package install).
Deps: numpy, scipy (already present). Does NOT call embedding APIs.

Candidate pool (default): FULL corpus dense cosine scores — same as Taguchi /
residual-k3 K selection. Optional --also-top350 writes a cheaper variant CSV
over the dense top-350 scores only (answer-stage rerank pool).

Default: dry-run / smoke on 1 query. Pass --emit to write full per_query_taa_k.csv
and SUMMARY_taa_k.md. Clip K to [1, 300].
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

ROOT = _REPO
WS = _REPO
TAA_ROOT = _REPO / "third_party" / "taa-k"
B = WS / "benchmarkqed"
EMB = B / "embeddings"
OUT = WS / "archive" / "residual_k3" / "k_budgets"
K3_CSV = OUT / "per_query_k3.csv"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
MIN_TOPN = 0
WINDOW_STEP = 1
K_MIN, K_MAX = 1, 300
TOP350 = 350

_RERANKER = None
_TAA = None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_taa():
    global _RERANKER, _TAA
    if _TAA is not None:
        return _RERANKER, _TAA
    if str(TAA_ROOT) not in sys.path:
        sys.path.insert(0, str(TAA_ROOT))
    # Register as 'reranker' so TAA-k.py's `from reranker import ...` works
    _RERANKER = _load_module("reranker", TAA_ROOT / "reranker.py")
    _TAA = _load_module("taa_k_mod", TAA_ROOT / "TAA-k.py")
    return _RERANKER, _TAA


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def taa_k_from_sorted_scores(score_list: list[float], min_topn: int = MIN_TOPN) -> dict:
    """Core cutoff API: sorted descending dense scores -> adaptive K + diagnostics."""
    reranker, taa = _ensure_taa()
    n = len(score_list)
    if n == 0:
        return dict(K=0, kneedle_topn=0, window_min=0, window_max=0, candidate_pool=0, raw_topn=0)

    kneedle = int(reranker._knee_detection(score_list, min_topn=min_topn))
    kneedle = min(kneedle, n)
    window_radius = int(np.sqrt(n * np.log10(max(n, 2))))
    window_min = max(min_topn, kneedle - window_radius)
    window_max = min(n, kneedle + window_radius)
    topn = int(taa.evtCvmWindowTruncation(score_list, window_min, window_max, WINDOW_STEP))
    topn = min(topn, n)
    K = int(min(K_MAX, max(K_MIN, topn))) if topn > 0 else 0
    return dict(
        K=K,
        kneedle_topn=kneedle,
        window_min=int(window_min),
        window_max=int(window_max),
        window_radius=int(window_radius),
        candidate_pool=n,
        raw_topn=topn,
        clipped_to_max=int(topn > K_MAX),
    )


def _write_summary(df: pd.DataFrame, path: Path, pool_label: str) -> None:
    n_clip = int((df["K"] == K_MAX).sum()) if "K" in df.columns else 0
    n_raw_clip = int(df["clipped_to_max"].sum()) if "clipped_to_max" in df.columns else n_clip
    lines = [
        "# TAA-k (Tail-Aware Adaptive-k) summary",
        "",
        "Upstream: `work/taa-k/` (MIT, 37-ailab). Adapter: `scripts/taa_k_adapter.py`.",
        "",
        "Cutoff: Kneedle knee → EVT/GPD + Cramér-von Mises window search",
        f"(`evtCvmWindowTruncation`); `K = clip(raw_topn, {K_MIN}, {K_MAX})`.",
        "",
        f"**Candidate pool:** {pool_label}",
        "",
        "Embeddings: `benchmarkqed/embeddings/{corpus}_doc_emb.npy`",
        "and `{corpus}_{qtype}_q_emb.npy`.",
        "",
        "Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for",
        "ap_news / podcast / ect_qa only.",
        "",
        f"**Clip risk:** {n_clip}/{len(df)} queries have K={K_MAX} after clip;",
        f"{n_raw_clip}/{len(df)} had raw_topn > {K_MAX} before clip.",
        (
            "High clip rate on the full-corpus pool is expected when the Kneedle knee "
            "sits far into the long tail; see optional top-350 variant CSV if emitted."
            if n_clip > len(df) // 10
            else "Clip rate is modest."
        ),
        "",
        "## Mean / median K by corpus × scope",
        "",
        "| corpus | scope | n | mean_K | median_K | min_K | max_K | n_at_300 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    g = (
        df.groupby(["corpus", "scope"], sort=True)["K"]
        .agg(n="count", mean_K="mean", median_K="median", min_K="min", max_K="max")
        .reset_index()
    )
    clip_g = df.assign(_c=(df["K"] == K_MAX).astype(int)).groupby(["corpus", "scope"], sort=True)["_c"].sum()
    for r in g.itertuples(index=False):
        n300 = int(clip_g.loc[(r.corpus, r.scope)])
        lines.append(
            f"| {r.corpus} | {r.scope} | {int(r.n)} | {r.mean_K:.2f} | {r.median_K:.1f} | "
            f"{int(r.min_K)} | {int(r.max_K)} | {n300} |"
        )

    lines += [
        "",
        "## Mean K by corpus (all scopes)",
        "",
        "| corpus | n | mean_K | median_K | n_at_300 |",
        "|---|---:|---:|---:|---:|",
    ]
    gc = (
        df.groupby("corpus", sort=True)["K"]
        .agg(n="count", mean_K="mean", median_K="median")
        .reset_index()
    )
    clip_c = df.assign(_c=(df["K"] == K_MAX).astype(int)).groupby("corpus", sort=True)["_c"].sum()
    for r in gc.itertuples(index=False):
        n300 = int(clip_c.loc[r.corpus])
        lines.append(
            f"| {r.corpus} | {int(r.n)} | {r.mean_K:.2f} | {r.median_K:.1f} | {n300} |"
        )

    lines += [
        "",
        "## Mean K by scope (all corpora)",
        "",
        "| scope | n | mean_K | median_K | n_at_300 |",
        "|---|---:|---:|---:|---:|",
    ]
    gs = (
        df.groupby("scope", sort=True)["K"]
        .agg(n="count", mean_K="mean", median_K="median")
        .reset_index()
    )
    clip_s = df.assign(_c=(df["K"] == K_MAX).astype(int)).groupby("scope", sort=True)["_c"].sum()
    for r in gs.itertuples(index=False):
        n300 = int(clip_s.loc[r.scope])
        lines.append(
            f"| {r.scope} | {int(r.n)} | {r.mean_K:.2f} | {r.median_K:.1f} | {n300} |"
        )

    lines += [
        "",
        f"Overall mean K: **{df['K'].mean():.2f}**, median: **{df['K'].median():.1f}** (n={len(df)}).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


def _emit_pool(k3: pd.DataFrame, key_set: set, pool_size: int | None, out_csv: Path, summary_path: Path | None) -> pd.DataFrame:
    """pool_size=None -> full corpus; else truncate sorted scores to top pool_size."""
    rows = []
    t_start = time.time()
    done = 0
    for corpus in CORPORA:
        D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
        n_docs = int(D.shape[0])
        label = f"full N={n_docs}" if pool_size is None else f"top-{pool_size} of N={n_docs}"
        print(f"{corpus} pool={label}", flush=True)
        for qtype in QTYPES:
            qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            Q = l2_normalize(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            scope = "local" if "local" in qtype else "global"
            for qobj, qe in zip(qs, Q):
                qid = str(qobj["id"])
                if (corpus, qtype, qid) not in key_set:
                    continue
                scores = D @ qe
                order = np.argsort(-scores)
                sorted_scores = scores[order]
                if pool_size is not None:
                    sorted_scores = sorted_scores[: min(pool_size, len(sorted_scores))]
                score_list = sorted_scores.astype(np.float64).tolist()
                meta = taa_k_from_sorted_scores(score_list)
                rows.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        scope=scope,
                        question_id=qid,
                        K=meta["K"],
                        kneedle_topn=meta["kneedle_topn"],
                        window_min=meta["window_min"],
                        window_max=meta["window_max"],
                        window_radius=meta["window_radius"],
                        candidate_pool=meta["candidate_pool"],
                        raw_topn=meta["raw_topn"],
                        clipped_to_max=meta["clipped_to_max"],
                    )
                )
                done += 1
                if done % 20 == 0:
                    elapsed = time.time() - t_start
                    rate = done / max(elapsed, 1e-6)
                    eta = (len(key_set) - done) / max(rate, 1e-6)
                    print(
                        f"  progress {done}/{len(key_set)} "
                        f"({rate:.2f} q/s, ETA {eta/60:.1f} min)",
                        flush=True,
                    )
            print(f"  {qtype}: done", flush=True)

    df = pd.DataFrame(rows)
    order_df = k3[["corpus", "qtype", "question_id"]].drop_duplicates()
    df = order_df.merge(df, on=["corpus", "qtype", "question_id"], how="left")
    assert df["K"].notna().all(), "missing TAA-k for some k3 keys"
    assert len(df) == len(key_set), (len(df), len(key_set))
    df.to_csv(out_csv, index=False)
    n_clip = int((df["K"] == K_MAX).sum())
    print(
        f"Wrote {out_csv} ({len(df)} rows); mean K={df['K'].mean():.2f}; "
        f"K=={K_MAX}: {n_clip}/{len(df)}; elapsed {(time.time()-t_start)/60:.1f} min"
    )
    if summary_path is not None:
        pool_label = (
            "full corpus dense cosine scores (same pool residual-k3 / Taguchi use for K selection)."
            if pool_size is None
            else f"dense top-{pool_size} scores only (answer-stage rerank pool; not the residual K-selection pool)."
        )
        _write_summary(df, summary_path, pool_label)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true", help="Write full per_query_taa_k.csv + SUMMARY")
    ap.add_argument("--smoke", action="store_true", help="Smoke-test on 1 query (default if no --emit)")
    ap.add_argument(
        "--also-top350",
        action="store_true",
        help="Also emit per_query_taa_k_top350.csv (cheaper top-350 pool variant)",
    )
    args = ap.parse_args()
    if not args.emit:
        args.smoke = True

    if not (TAA_ROOT / "TAA-k.py").exists():
        raise SystemExit(f"TAA-k not found at {TAA_ROOT}")

    k3 = pd.read_csv(K3_CSV)
    k3 = k3[k3.corpus.isin(CORPORA)].copy()
    k3["question_id"] = k3["question_id"].astype(str)
    row0 = k3.iloc[0]
    corpus, qtype, qid = row0.corpus, row0.qtype, str(row0.question_id)
    D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
    qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
    Q = l2_normalize(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
    qi = next(i for i, q in enumerate(qs) if str(q["id"]) == qid)
    scores = (D @ Q[qi]).astype(np.float64)
    score_list = scores[np.argsort(-scores)].tolist()
    meta = taa_k_from_sorted_scores(score_list)
    print(f"SMOKE {corpus}/{qtype}/{qid}: {meta}")

    if not args.emit:
        print("Smoke only. Re-run with --emit to write per_query_taa_k.csv")
        return

    key_set = set(zip(k3.corpus, k3.qtype, k3.question_id))
    print(f"Target keys from per_query_k3.csv: {len(key_set)}")
    OUT.mkdir(parents=True, exist_ok=True)

    df_full = _emit_pool(
        k3,
        key_set,
        pool_size=None,
        out_csv=OUT / "per_query_taa_k.csv",
        summary_path=OUT / "SUMMARY_taa_k.md",
    )

    n_clip = int((df_full["K"] == K_MAX).sum())
    # Emit top-350 if requested, or automatically when clip rate is high (cheap).
    if args.also_top350 or n_clip > len(df_full) // 10:
        print(
            f"Emitting top-350 variant (clip={n_clip}/{len(df_full)}, "
            f"also_top350={args.also_top350})",
            flush=True,
        )
        _emit_pool(
            k3,
            key_set,
            pool_size=TOP350,
            out_csv=OUT / "per_query_taa_k_top350.csv",
            summary_path=OUT / "SUMMARY_taa_k_top350.md",
        )


if __name__ == "__main__":
    main()
