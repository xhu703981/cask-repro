#!/usr/bin/env python3
"""Offline Podcast pilot for paragraph-window pooling with GTE embeddings.

The original chunks remain the retrieval/generation units. Natural paragraphs are
embedded only as multiple local representations of each original chunk. For each
query and chunk, this script compares:

  full              existing full-chunk GTE cosine
  window_mean       mean query-window cosine
  window_max        maximum query-window cosine
  window_self_weighted
                    sum(max(s,0) * s) / sum(max(s,0)); when all similarities
                    are non-negative this is sum(s**2) / sum(s)
  window_inverse_weighted
                    sum((1/s) * s) / sum(1/s), i.e. the harmonic mean; lower
                    similarity windows receive greater weight
  window_complement_weighted
                    sum((1-s) * s) / sum(1-s), a bounded low-score emphasis
  window_reverse_gap_weighted
                    weight by the within-chunk gap from the maximum, max(s)-s
  window_reverse_softmax
                    exponentially upweight below-average windows after within-chunk
                    standardisation, softmax(-z)

K0 is then the unchanged soft-support rule over the 1,829 chunk-level scores.
No LLM, reranker, generation, or judge calls are made.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = _REPO
WS = _REPO
SCRIPTS = WS / "archive" / "legacy_scripts"
DATA = WS / "data" / "podcast" / "text_units.parquet"
QUERIES = WS / "benchmarkqed" / "podcast" / "queries"
GTE = WS / "embeddings_gte-large-en-v1.5"
BGE_K = WS / "archive" / "residual_k3" / "k_budgets" / "per_query_k3.csv"
GTE_K = WS / "results" / "embedding_swap_gte-large-en-v1.5" / "per_query_residual_k3_k0.csv"
OUT = WS / "results" / "podcast_window_pooling_pilot"
W_EMB = OUT / "paragraph_window_embeddings.npy"
W_META = OUT / "paragraph_windows.csv"
PER_QUERY = OUT / "per_query.csv"
SUMMARY_CSV = OUT / "summary.csv"
SUMMARY_MD = OUT / "SUMMARY.md"

QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
METHODS = ["full", "window_mean", "window_max", "window_self_weighted",
           "window_inverse_weighted", "window_complement_weighted",
           "window_reverse_gap_weighted", "window_reverse_softmax"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def support(scores: np.ndarray) -> float:
    sd = float(np.std(scores))
    return float(np.exp((scores - scores.max()) / sd).sum()) if sd > 1e-10 else 1.0


def budget(k: float) -> int:
    return int(min(300, max(1, math.ceil(k)))) if np.isfinite(k) else 1


def auc_global(scope: pd.Series, score: pd.Series) -> float:
    y = (scope == "global").to_numpy(dtype=int)
    x = score.to_numpy(dtype=float)
    r = rankdata(x)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def split_natural_paragraphs(text: str) -> list[str]:
    """Use paragraph boundaries already present in the source; do not rechunk by size."""
    parts = [p.strip() for p in re.split(r"\n\s*\n+", str(text)) if p.strip()]
    return parts or [str(text).strip()]


def build_window_table() -> tuple[pd.DataFrame, list[str]]:
    docs = pd.read_parquet(DATA).reset_index(drop=True)
    rows, texts = [], []
    for doc_row, text in enumerate(docs["text"].astype(str)):
        parts = split_natural_paragraphs(text)
        for window_idx, part in enumerate(parts):
            rows.append(dict(doc_row=doc_row, window_idx=window_idx, n_chars=len(part), n_words=len(part.split())))
            texts.append(part)
    return pd.DataFrame(rows), texts


def stage_embed(batch: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wm, texts = build_window_table()
    if W_EMB.exists() and W_META.exists():
        old = pd.read_csv(W_META)
        emb = np.load(W_EMB, mmap_mode="r")
        if len(old) == len(wm) == len(emb) and old[["doc_row", "window_idx"]].equals(wm[["doc_row", "window_idx"]]):
            log(f"window cache valid: {len(wm):,} paragraphs; skip embedding")
            return
        raise SystemExit("existing window cache does not match current paragraph split")

    sys.path.insert(0, str(SCRIPTS))
    import embedding_swap_k_selection as es

    es.set_low_priority()
    model, dev = es.load_model("gte-large-en-v1.5")
    ref = es.check_model(model)
    log(f"loaded GTE on {dev}; model-card check={ref}; embedding {len(texts):,} natural paragraphs")
    import torch

    with torch.inference_mode():
        emb = model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    assert emb.shape == (len(wm), 1024), emb.shape
    np.save(W_EMB, emb)
    wm.to_csv(W_META, index=False)
    meta = dict(n_docs=int(wm.doc_row.nunique()), n_windows=len(wm), mean_windows_per_doc=float(len(wm) / wm.doc_row.nunique()),
                median_windows_per_doc=float(wm.groupby("doc_row").size().median()), model="Alibaba-NLP/gte-large-en-v1.5",
                revision=es.MODELS["gte-large-en-v1.5"][1], device=dev, model_card_check=ref,
                segmentation="natural blank-line paragraphs; original chunks unchanged")
    (OUT / "embed_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"saved {W_EMB} {emb.shape}")


def stage_analyze() -> None:
    if not W_EMB.exists() or not W_META.exists():
        raise SystemExit("missing window cache; run --stage embed or all")
    OUT.mkdir(parents=True, exist_ok=True)
    wm = pd.read_csv(W_META)
    W = norm(np.load(W_EMB))
    D = norm(np.load(GTE / "podcast_doc_emb.npy"))
    assert len(D) == wm.doc_row.nunique() == 1829
    groups = [g.index.to_numpy() for _, g in wm.groupby("doc_row", sort=True)]
    rows = []
    negative_count = total_count = 0

    for qtype in QTYPES:
        qs = json.loads((QUERIES / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(GTE / f"podcast_{qtype}_q_emb.npy"))
        assert len(qs) == len(Q)
        for q, qe in zip(qs, Q):
            sw = W @ qe
            sf = D @ qe
            negative_count += int((sw < 0).sum())
            total_count += len(sw)
            mean_scores = np.empty(len(groups), dtype=float)
            max_scores = np.empty(len(groups), dtype=float)
            self_scores = np.empty(len(groups), dtype=float)
            inverse_scores = np.empty(len(groups), dtype=float)
            complement_scores = np.empty(len(groups), dtype=float)
            reverse_gap_scores = np.empty(len(groups), dtype=float)
            reverse_softmax_scores = np.empty(len(groups), dtype=float)
            for doc_row, idx in enumerate(groups):
                s = sw[idx]
                mean_scores[doc_row] = float(s.mean())
                max_scores[doc_row] = float(s.max())
                w = np.maximum(s, 0.0)
                self_scores[doc_row] = float((w * s).sum() / w.sum()) if w.sum() > 1e-12 else float(s.mean())
                wi = 1.0 / np.maximum(s, 1e-12)
                inverse_scores[doc_row] = float((wi * s).sum() / wi.sum())
                wc = np.maximum(1.0 - s, 0.0)
                complement_scores[doc_row] = float((wc * s).sum() / wc.sum()) if wc.sum() > 1e-12 else float(s.mean())
                wg = s.max() - s
                reverse_gap_scores[doc_row] = float((wg * s).sum() / wg.sum()) if wg.sum() > 1e-12 else float(s.mean())
                sd = float(s.std())
                if sd > 1e-12:
                    wr = np.exp(-(s - s.mean()) / sd)
                    reverse_softmax_scores[doc_row] = float((wr * s).sum() / wr.sum())
                else:
                    reverse_softmax_scores[doc_row] = float(s.mean())
            scores = dict(full=sf, window_mean=mean_scores, window_max=max_scores, window_self_weighted=self_scores,
                          window_inverse_weighted=inverse_scores, window_complement_weighted=complement_scores,
                          window_reverse_gap_weighted=reverse_gap_scores, window_reverse_softmax=reverse_softmax_scores)
            rec = dict(corpus="podcast", qtype=qtype, scope="global" if "global" in qtype else "local",
                       question_id=str(q["id"]), question=q["text"])
            for method, vals in scores.items():
                rec[f"ksup_{method}"] = support(vals)
                rec[f"K_{method}"] = budget(rec[f"ksup_{method}"])
                rec[f"score_mean_{method}"] = float(vals.mean())
                rec[f"score_std_{method}"] = float(vals.std())
                rec[f"score_top1_{method}"] = float(vals.max())
            # Rank diagnostics: does pooling preserve the existing retrieval surface?
            full_top10 = set(np.argsort(-sf)[:10])
            for method, vals in scores.items():
                rec[f"top10_overlap_{method}"] = len(full_top10 & set(np.argsort(-vals)[:10])) / 10
            rows.append(rec)

    d = pd.DataFrame(rows)
    old = pd.read_csv(BGE_K, dtype={"question_id": str})
    old = old[old.corpus == "podcast"][["qtype", "question_id", "K0"]].rename(columns={"K0": "K_bge_old"})
    new = pd.read_csv(GTE_K, dtype={"question_id": str})
    new = new[new.corpus == "podcast"][["qtype", "question_id", "K0"]].rename(columns={"K0": "K_gte_existing"})
    d = d.merge(old, on=["qtype", "question_id"], how="left", validate="one_to_one")
    d = d.merge(new, on=["qtype", "question_id"], how="left", validate="one_to_one")
    assert d.K_bge_old.notna().all() and d.K_gte_existing.notna().all()
    assert (d.K_full == d.K_gte_existing).all(), "full-score recomputation must match existing GTE K0"
    d.to_csv(PER_QUERY, index=False)

    out = []
    for method in METHODS:
        kcol = f"K_{method}"
        for group, x in [("pooled", d), ("local", d[d.scope == "local"]), ("global", d[d.scope == "global"])]:
            out.append(dict(method=method, group=group, n=len(x), mean_K=x[kcol].mean(), median_K=x[kcol].median(),
                            q10=x[kcol].quantile(.1), q90=x[kcol].quantile(.9), auc_global=auc_global(d.scope, d[kcol]) if group == "pooled" else np.nan,
                            rho_vs_bge=spearmanr(x[kcol], x.K_bge_old).statistic,
                            rho_vs_full_gte=spearmanr(x[kcol], x.K_gte_existing).statistic,
                            mean_top10_overlap=x[f"top10_overlap_{method}"].mean()))
    s = pd.DataFrame(out)
    s.to_csv(SUMMARY_CSV, index=False)

    pooled = s[s.group == "pooled"].set_index("method")
    lines = ["# Podcast natural-window pooling pilot (GTE, no LLM)", "",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M')}. Original retrieval/generation units remain the 1,829 chunks; "
             f"natural blank-line paragraphs are representation-only windows ({len(wm):,} windows, mean {len(wm) / 1829:.1f}/chunk).", "",
             "## Aggregators", "",
             "- `full`: existing full-chunk GTE cosine.",
             "- `window_mean`: ordinary mean of query-window similarities.",
             "- `window_max`: raw maximum.",
             "- `window_self_weighted`: query similarity is also its own non-negative weight, "
             "`sum(max(s,0)*s)/sum(max(s,0))`; if all scores are non-negative, `sum(s^2)/sum(s)`.",
             "- `window_inverse_weighted`: lower similarities get larger weights, `w=1/s`; this is the harmonic mean "
             "`n/sum(1/s)` (all observed window cosines are positive).",
             "- `window_complement_weighted`: a milder bounded version, `w=1-s`.",
             "- `window_reverse_gap_weighted`: relative low-score emphasis within each chunk, `w=max(s)-s`.",
             "- `window_reverse_softmax`: stronger relative low-score emphasis, `w=softmax(-(s-mean(s))/std(s))`.",
             "- The unchanged K0 soft-support rule is applied to the resulting 1,829 chunk scores.", "",
             "## Main diagnostics", "",
             "| aggregation | mean K | median K | local mean K | global mean K | global/local | AUC(global) | rho vs old BGE K0 | rho vs full GTE K0 | top-10 overlap vs full |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        p = pooled.loc[method]; lo = s[(s.method == method) & (s.group == "local")].iloc[0]; gl = s[(s.method == method) & (s.group == "global")].iloc[0]
        lines.append(f"| {method} | {p.mean_K:.1f} | {p.median_K:.1f} | {lo.mean_K:.1f} | {gl.mean_K:.1f} | {gl.mean_K / lo.mean_K:.2f} | "
                     f"{p.auc_global:.3f} | {p.rho_vs_bge:.3f} | {p.rho_vs_full_gte:.3f} | {p.mean_top10_overlap:.3f} |")
    neg_rate = negative_count / total_count if total_count else 0
    lines += ["", f"Window cosine negative rate: {neg_rate:.6f} ({negative_count:,}/{total_count:,}).", "",
              "Reference: old BGE Podcast K0 mean 93.9, local 68.4, global 119.5, AUC 0.774; existing full GTE mean 51.3, local 39.3, global 63.3, AUC 0.689.", "",
              "This is a K/ranking diagnostic only. It does not establish answer quality and makes no API calls.", ""]
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    log(f"wrote {PER_QUERY}, {SUMMARY_CSV}, {SUMMARY_MD}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["embed", "analyze", "all"], default="all")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    if args.stage in ("embed", "all"):
        stage_embed(args.batch)
    if args.stage in ("analyze", "all"):
        stage_analyze()


if __name__ == "__main__":
    main()
