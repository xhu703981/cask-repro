#!/usr/bin/env python3
"""Thin adapter: Bahri TrueSurpriseTruncation from dense cosine scores -> per_query_surprise.csv.

Upstream: C:\\Users\\xhu70\\Documents\\adaptive-k\\work\\taa-k\\surprise.py
(peer method in the TAA-k comparison suite; Bahri-style EVT surprise truncation).

How to call from sorted descending dense cosine scores `score_list` (list[float]):

  1. truncator = TrueSurpriseTruncation(
         score_list,
         leftTrimRatio=LEFT_TRIM_RATIO,      # 0.05
         rightTrimRatio=RIGHT_TRIM_RATIO,    # 0.05
         minNoiseRatio=MIN_NOISE_RATIO,      # 0.30
         minExcessCount=MIN_EXCESS_COUNT,    # 5
     )
  2. topn, keepMask, sScores = truncator.truncate(
         pValueThreshold=P_VALUE_THRESHOLD,  # 0.1
         minTopn=MIN_TOPN,                   # 0
     )
  3. K = clip(topn, 1, 300)

This script imports TrueSurpriseTruncation via sys.path to work/taa-k/.
Deps: numpy, scipy (already present). Does NOT call embedding APIs / OpenRouter / HF.

Candidate pool (default): FULL corpus dense cosine scores — same as Taguchi /
residual-k3 K selection. Auto-emits top-350 variant when full-pool clip rate
is high (same lesson as TAA-k). Emit uses ProcessPoolExecutor (CPU-bound GPD).

Default: dry-run / smoke on 1 query. Pass --emit to write full CSVs + SUMMARY.
Clip K to [1, 300].
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k")
WS = ROOT / "residual_k3_workspace"
TAA_ROOT = ROOT / "work" / "taa-k"
B = WS / "benchmarkqed"
EMB = B / "embeddings"
OUT = WS / "k_budgets"
K3_CSV = OUT / "per_query_k3.csv"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
K_MIN, K_MAX = 1, 300
TOP350 = 350

# Defaults mirrored from surprise.py
P_VALUE_THRESHOLD = 0.1
LEFT_TRIM_RATIO = 0.05
RIGHT_TRIM_RATIO = 0.05
MIN_NOISE_RATIO = 0.30
MIN_EXCESS_COUNT = 5
MIN_TOPN = 0

DEFAULT_WORKERS = max(1, min(12, (os.cpu_count() or 4) - 2))

_SURPRISE = None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_surprise():
    global _SURPRISE
    if _SURPRISE is not None:
        return _SURPRISE
    if str(TAA_ROOT) not in sys.path:
        sys.path.insert(0, str(TAA_ROOT))
    _SURPRISE = _load_module("surprise_mod", TAA_ROOT / "surprise.py")
    return _SURPRISE


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def surprise_k_from_sorted_scores(score_list: list[float]) -> dict:
    """Core cutoff API: sorted descending dense scores -> adaptive K + diagnostics."""
    surprise = _ensure_surprise()
    n = len(score_list)
    if n == 0:
        return dict(
            K=0,
            raw_topn=0,
            candidate_pool=0,
            best_noise_threshold=None,
            best_noise_cvm=None,
            max_surprise=0.0,
            keep_count_by_mask=0,
            clipped_to_max=0,
        )

    truncator = surprise.TrueSurpriseTruncation(
        score_list,
        leftTrimRatio=LEFT_TRIM_RATIO,
        rightTrimRatio=RIGHT_TRIM_RATIO,
        minNoiseRatio=MIN_NOISE_RATIO,
        minExcessCount=MIN_EXCESS_COUNT,
    )
    topn, keep_mask, s_scores = truncator.truncate(
        pValueThreshold=P_VALUE_THRESHOLD,
        minTopn=MIN_TOPN,
    )
    topn = int(min(topn, n))
    # Floor to K_MIN when raw_topn==0 so budgets stay in [1, 300]
    if topn <= 0:
        K = K_MIN if n > 0 else 0
    else:
        K = int(min(K_MAX, max(K_MIN, topn)))
    return dict(
        K=K,
        raw_topn=topn,
        candidate_pool=n,
        best_noise_threshold=(
            float(truncator.bestThreshold) if truncator.bestThreshold is not None else None
        ),
        best_noise_cvm=float(truncator.bestCvm) if truncator.bestCvm is not None else None,
        max_surprise=float(np.max(s_scores)) if s_scores.size else 0.0,
        keep_count_by_mask=int(np.sum(keep_mask)) if keep_mask.size else 0,
        clipped_to_max=int(topn > K_MAX),
    )


def _worker_cutoff(job: tuple) -> dict:
    """Process-pool worker: (corpus, qtype, scope, qid, score_list) -> row dict."""
    corpus, qtype, scope, qid, score_list = job
    meta = surprise_k_from_sorted_scores(score_list)
    return dict(
        corpus=corpus,
        qtype=qtype,
        scope=scope,
        question_id=qid,
        K=meta["K"],
        raw_topn=meta["raw_topn"],
        candidate_pool=meta["candidate_pool"],
        best_noise_threshold=meta["best_noise_threshold"],
        best_noise_cvm=meta["best_noise_cvm"],
        max_surprise=meta["max_surprise"],
        keep_count_by_mask=meta["keep_count_by_mask"],
        clipped_to_max=meta["clipped_to_max"],
    )


def _write_summary(df: pd.DataFrame, path: Path, pool_label: str) -> None:
    n_clip = int((df["K"] == K_MAX).sum()) if "K" in df.columns else 0
    n_raw_clip = int(df["clipped_to_max"].sum()) if "clipped_to_max" in df.columns else n_clip
    lines = [
        "# Surprise (TrueSurpriseTruncation / Bahri) summary",
        "",
        "Upstream: `work/taa-k/surprise.py` (peer baseline in TAA-k suite).",
        "Adapter: `scripts/surprise_adapter.py`.",
        "",
        "Cutoff: fit GPD noise on middle-trimmed score mass -> per-doc surprise",
        "`-log(1 - GPD_cdf(excess))`; keep prefix while surprise > `-log(p)`.",
        f"`K = clip(raw_topn, {K_MIN}, {K_MAX})` (floor K={K_MIN} if raw_topn=0).",
        "",
        "Params (surprise.py defaults):",
        f"- P_VALUE_THRESHOLD={P_VALUE_THRESHOLD}",
        f"- LEFT_TRIM_RATIO={LEFT_TRIM_RATIO}, RIGHT_TRIM_RATIO={RIGHT_TRIM_RATIO}",
        f"- MIN_NOISE_RATIO={MIN_NOISE_RATIO}, MIN_EXCESS_COUNT={MIN_EXCESS_COUNT}",
        f"- MIN_TOPN={MIN_TOPN}",
        "",
        f"**Candidate pool:** {pool_label}",
        "",
        "Embeddings: `residual_k3_workspace/benchmarkqed/embeddings/{corpus}_doc_emb.npy`",
        "and `{corpus}_{qtype}_q_emb.npy`.",
        "",
        "Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for",
        "ap_news / podcast / ect_qa only.",
        "",
        f"**Clip risk:** {n_clip}/{len(df)} queries have K={K_MAX} after clip;",
        f"{n_raw_clip}/{len(df)} had raw_topn > {K_MAX} before clip.",
        (
            "High clip rate on the full-corpus pool is expected when many docs "
            "exceed the surprise p-threshold deep into the long tail; see optional "
            "top-350 variant CSV if emitted."
            if n_clip > len(df) // 10
            else "Clip rate is modest."
        ),
        "",
        "## Mean / median K by corpus x scope",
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


def _build_jobs(k3: pd.DataFrame, key_set: set, pool_size: int | None) -> list:
    """Precompute sorted score lists (fast matmul); return jobs for cutoff workers."""
    jobs = []
    for corpus in CORPORA:
        D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
        n_docs = int(D.shape[0])
        label = f"full N={n_docs}" if pool_size is None else f"top-{pool_size} of N={n_docs}"
        print(f"{corpus} building scores pool={label}", flush=True)
        for qtype in QTYPES:
            qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            Q = l2_normalize(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            scope = "local" if "local" in qtype else "global"
            n_before = len(jobs)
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
                jobs.append((corpus, qtype, scope, qid, score_list))
            print(f"  {qtype}: {len(jobs) - n_before} jobs", flush=True)
    return jobs


def _emit_pool(
    k3: pd.DataFrame,
    key_set: set,
    pool_size: int | None,
    out_csv: Path,
    summary_path: Path | None,
    workers: int = DEFAULT_WORKERS,
) -> pd.DataFrame:
    """pool_size=None -> full corpus; else truncate sorted scores to top pool_size."""
    t_start = time.time()
    jobs = _build_jobs(k3, key_set, pool_size)
    assert len(jobs) == len(key_set), (len(jobs), len(key_set))
    print(f"Running surprise cutoff on {len(jobs)} queries with {workers} workers...", flush=True)

    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker_cutoff, job): i for i, job in enumerate(jobs)}
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(jobs):
                elapsed = time.time() - t_start
                rate = done / max(elapsed, 1e-6)
                eta = (len(jobs) - done) / max(rate, 1e-6)
                print(
                    f"  progress {done}/{len(jobs)} "
                    f"({rate:.2f} q/s, ETA {eta/60:.1f} min)",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    order_df = k3[["corpus", "qtype", "question_id"]].drop_duplicates()
    df = order_df.merge(df, on=["corpus", "qtype", "question_id"], how="left")
    assert df["K"].notna().all(), "missing surprise K for some k3 keys"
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
    ap.add_argument("--emit", action="store_true", help="Write full per_query_surprise.csv + SUMMARY")
    ap.add_argument("--smoke", action="store_true", help="Smoke-test on 1 query (default if no --emit)")
    ap.add_argument(
        "--also-top350",
        action="store_true",
        help="Also emit per_query_surprise_top350.csv (kept for CLI parity; --emit always writes both)",
    )
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="ProcessPool workers")
    args = ap.parse_args()
    if not args.emit:
        args.smoke = True

    if not (TAA_ROOT / "surprise.py").exists():
        raise SystemExit(f"surprise.py not found at {TAA_ROOT}")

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
    meta = surprise_k_from_sorted_scores(score_list)
    print(f"SMOKE full-pool {corpus}/{qtype}/{qid}: {meta}")
    meta350 = surprise_k_from_sorted_scores(score_list[:TOP350])
    print(f"SMOKE top350 {corpus}/{qtype}/{qid}: {meta350}")

    if not args.emit:
        print("Smoke only. Re-run with --emit to write per_query_surprise.csv")
        return

    key_set = set(zip(k3.corpus, k3.qtype, k3.question_id))
    print(f"Target keys from per_query_k3.csv: {len(key_set)}; workers={args.workers}")
    OUT.mkdir(parents=True, exist_ok=True)

    # Emit top-350 first (fast; likely mainline if full saturates), then full.
    print("=== Emitting full-corpus pool (mainline K-selection) ===", flush=True)
    df_full = _emit_pool(
        k3,
        key_set,
        pool_size=None,
        out_csv=OUT / "per_query_surprise.csv",
        summary_path=OUT / "SUMMARY_surprise.md",
        workers=args.workers,
    )

    print("=== Emitting top-350 pool (diagnostic) ===", flush=True)
    df_350 = _emit_pool(
        k3,
        key_set,
        pool_size=TOP350,
        out_csv=OUT / "per_query_surprise_top350.csv",
        summary_path=OUT / "SUMMARY_surprise_top350.md",
        workers=args.workers,
    )

    n_clip_full = int((df_full["K"] == K_MAX).sum())
    n_clip_350 = int((df_350["K"] == K_MAX).sum())
    print(
        f"DONE. full clip={n_clip_full}/{len(df_full)} meanK={df_full['K'].mean():.2f}; "
        f"top350 clip={n_clip_350}/{len(df_350)} meanK={df_350['K'].mean():.2f}",
        flush=True,
    )
    if n_clip_full == len(df_full):
        print(
            "NOTE: full-corpus surprise saturated (all K=300). "
            "Mainline remains per_query_surprise.csv for fairness vs Taguchi/"
            "residual K shell; per_query_surprise_top350.csv is diagnostic only "
            "(do not force K-selection onto top-350 just to match 350).",
            flush=True,
        )
    elif n_clip_full > len(df_full) // 10:
        print(
            "NOTE: elevated full-corpus clip rate, but distribution may still be "
            "usable. Prefer per_query_surprise.csv (full) as mainline; top-350 is "
            "diagnostic only.",
            flush=True,
        )
    else:
        print(
            "RECOMMENDATION: per_query_surprise.csv (full corpus) is mainline "
            "(non-degenerate; matches residual/Taguchi K-selection shell).",
            flush=True,
        )


if __name__ == "__main__":
    main()
