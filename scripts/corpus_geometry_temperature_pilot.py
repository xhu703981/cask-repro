#!/usr/bin/env python3
"""Offline self-supervised calibration of corpus temperatures for K0.

Each original chunk is used as a pseudo-query.  Its target source extent is the
number of *other* chunks with the same document_id (floored at one).  A single
temperature per corpus is fitted by document-balanced log-squared error between
soft support and source extent.  No query labels, QA judgments, or API calls.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
N_REF = 3037
EVAL_POOL = 350
EMB = WS / "embeddings_gte-large-en-v1.5"
DATA = WS / "data"
OUT = WS / "results" / "corpus_geometry_temperature_pilot"


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def exact_between_mean(D: np.ndarray, labels: np.ndarray) -> float:
    """Exact mean cosine over unordered pairs from different documents, O(Nd)."""
    n = len(D)
    total_sum = (float(np.dot(D.sum(0), D.sum(0))) - n) / 2
    total_pairs = n * (n - 1) / 2
    within_sum = 0.0
    within_pairs = 0
    for label in np.unique(labels):
        x = D[labels == label]
        within_sum += (float(np.dot(x.sum(0), x.sum(0))) - len(x)) / 2
        within_pairs += len(x) * (len(x) - 1) // 2
    return (total_sum - within_sum) / (total_pairs - within_pairs)


def pseudo_geometry(D: np.ndarray, labels: np.ndarray):
    """Return standardized gaps, targets, and document-balanced row weights."""
    scores = np.asarray(D @ D.T, dtype=np.float32)
    np.fill_diagonal(scores, -np.inf)
    finite = np.where(np.isfinite(scores), scores, np.nan)
    row_max = np.nanmax(finite, axis=1)
    row_sd = np.nanstd(finite, axis=1)
    z = (row_max[:, None] - scores) / np.maximum(row_sd[:, None], 1e-8)
    np.fill_diagonal(z, np.inf)
    counts = pd.Series(labels).value_counts().to_dict()
    target = np.asarray([max(1, counts[x] - 1) for x in labels], dtype=np.float64)
    n_docs = len(counts)
    weights = np.asarray([1.0 / (n_docs * counts[x]) for x in labels], dtype=np.float64)
    return z, target, weights


def support_rows(z: np.ndarray, temperature: float) -> np.ndarray:
    return np.exp(-z / temperature).sum(axis=1, dtype=np.float64)


def fit_temperature(z: np.ndarray, target: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    def objective(log_t: float) -> float:
        t = math.exp(log_t)
        pred = np.maximum(support_rows(z, t), 1e-12)
        return float(np.sum(weights * (np.log(pred) - np.log(target)) ** 2))

    # Broad numerical bounds, not data-dependent method parameters.
    result = minimize_scalar(objective, bounds=(math.log(0.03), math.log(6.0)), method="bounded",
                             options={"xatol": 1e-5})
    return math.exp(float(result.x)), float(result.fun)


def query_support(D: np.ndarray, Q: np.ndarray, temperature: float) -> np.ndarray:
    out = []
    for q in Q:
        s = D @ q
        sd = float(s.std())
        z = (s.max() - s) / max(sd, 1e-10)
        out.append(float(np.exp(-z / temperature).sum()))
    return np.asarray(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    temps, analytic_temps, calib_rows, query_rows = {}, {}, [], []
    docs = {}
    for corpus in CORPORA:
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        labels = pd.read_parquet(DATA / corpus / "text_units.parquet", columns=["document_id"])["document_id"].astype(str).to_numpy()
        docs[corpus] = D
        z, target, weights = pseudo_geometry(D, labels)
        temperature, loss = fit_temperature(z, target, weights)
        pred1 = support_rows(z, 1.0)
        predt = support_rows(z, temperature)
        b = exact_between_mean(D, labels)
        analytic_temperature = math.sqrt(b / max(1.0 - b, 1e-12))
        temps[corpus] = temperature
        analytic_temps[corpus] = analytic_temperature
        counts = pd.Series(labels).value_counts()
        calib_rows.append(dict(
            corpus=corpus, n_chunks=len(D), n_documents=counts.size,
            mean_chunks_per_document=len(D) / counts.size,
            chunk_weighted_target_mean=float(np.mean([max(1, counts[x] - 1) for x in labels])),
            document_balanced_target_geomean=float(np.exp(np.sum(weights * np.log(target)))),
            between_document_mean_cosine=b, fitted_temperature=temperature, objective=loss,
            common_to_specific_amplitude_temperature=analytic_temperature,
            pseudo_K_T1_doc_balanced_geomean=float(np.exp(np.sum(weights * np.log(np.maximum(pred1, 1e-12))))),
            pseudo_K_Tfit_doc_balanced_geomean=float(np.exp(np.sum(weights * np.log(np.maximum(predt, 1e-12))))),
            at_lower_bound=int(temperature < 0.031), at_upper_bound=int(temperature > 5.99)))
        for qtype in QTYPES:
            Q = norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            for method, t in (("K0_T1", 1.0), ("K0_selfcal", temperature),
                              ("K0_common_amplitude", analytic_temperature)):
                raw = query_support(D, Q, t)
                estimated = np.maximum(np.ceil(raw * N_REF / len(D)), 1).astype(int)
                kval = np.minimum(estimated, EVAL_POOL)
                for i, (r, k_est, k) in enumerate(zip(raw, estimated, kval)):
                    query_rows.append(dict(corpus=corpus, qtype=qtype,
                                           scope="local" if "local" in qtype else "global",
                                           query_index=i, method=method, temperature=t,
                                           raw_support=r, K_estimated=int(k_est), K=int(k),
                                           evaluation_pool=EVAL_POOL))

    # Apply the learned Podcast temperature to the separate strict-local query pack.
    D = docs["podcast"]
    strict_dir = WS / "results" / "gte_mainline" / "podcast_strict_local_k0norm_vs_surprise" / "query_embeddings"
    if strict_dir.exists():
        for qtype in ("data_local", "activity_local"):
            Q = norm(np.load(strict_dir / f"{qtype}.npy"))
            for method, t in (("K0_T1", 1.0), ("K0_selfcal", temps["podcast"]),
                              ("K0_common_amplitude", analytic_temps["podcast"])):
                raw = query_support(D, Q, t)
                estimated = np.maximum(np.ceil(raw * N_REF / len(D)), 1).astype(int)
                kval = np.minimum(estimated, EVAL_POOL)
                for i, (r, k_est, k) in enumerate(zip(raw, estimated, kval)):
                    query_rows.append(dict(corpus="podcast_strict", qtype=qtype, scope="local",
                                           query_index=i, method=method, temperature=t,
                                           raw_support=r, K_estimated=int(k_est), K=int(k),
                                           evaluation_pool=EVAL_POOL))

    calib = pd.DataFrame(calib_rows)
    query = pd.DataFrame(query_rows)
    calib.to_csv(OUT / "corpus_calibration.csv", index=False)
    query.to_csv(OUT / "per_query_budgets.csv", index=False)
    summary = query.groupby(["corpus", "scope", "method"], as_index=False).agg(
        n=("K", "size"), mean_K=("K", "mean"), median_K=("K", "median"),
        min_K=("K", "min"), max_K=("K", "max"), at_300=("K", lambda x: int((x == 300).sum())))
    by_type = query.groupby(["corpus", "qtype", "method"], as_index=False).agg(
        n=("K", "size"), mean_K=("K", "mean"), median_K=("K", "median"), at_300=("K", lambda x: int((x == 300).sum())))
    summary.to_csv(OUT / "summary_scope.csv", index=False)
    by_type.to_csv(OUT / "summary_qtype.csv", index=False)

    lines = ["# Self-supervised corpus-temperature pilot (GTE, no API)", "",
             "Each chunk is a pseudo-query. The target is the number of other chunks in its original document, floored at one. "
             "One temperature per corpus minimizes document-balanced squared log error between soft support and target source extent.", "",
             "## Calibration", "",
             "| corpus | chunks | documents | chunks/doc | between-doc cosine | analytic T | target geometric mean | pseudo-K T=1 | fitted T | pseudo-K fitted | objective |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in calib.itertuples():
        lines.append(f"| {r.corpus} | {r.n_chunks} | {r.n_documents} | {r.mean_chunks_per_document:.2f} | "
                     f"{r.between_document_mean_cosine:.4f} | {r.common_to_specific_amplitude_temperature:.4f} | "
                     f"{r.document_balanced_target_geomean:.2f} | "
                     f"{r.pseudo_K_T1_doc_balanced_geomean:.2f} | {r.fitted_temperature:.4f} | "
                     f"{r.pseudo_K_Tfit_doc_balanced_geomean:.2f} | {r.objective:.4f} |")
    lines += ["", "## Actual-query budgets by scope", "",
              "| corpus | scope | method | n | mean K | median K | min | max | at 300 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.corpus} | {r.scope} | {r.method} | {r.n} | {r.mean_K:.1f} | {r.median_K:.1f} | "
                     f"{r.min_K} | {r.max_K} | {r.at_300} |")
    lines += ["", "This is an offline geometry test only. It does not establish answer quality.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(calib.round(4).to_string(index=False))
    print("\n", summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
