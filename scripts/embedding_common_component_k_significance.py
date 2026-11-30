#!/usr/bin/env python3
"""K-only embedding-model robustness test for common-component K0.

Consumes locally cached Qwen3 embeddings.  It makes no API, annotation, answer
generation, or LLM calls.  The script reproduces the common-component
temperature and K rule, then tests whether global queries receive larger K
than local queries within each corpus and in a corpus-stratified pooled test.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

DATA = WS / "data"
QUERIES = WS / "benchmarkqed"
CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
N_REF = 3037
B = 20_000
SEED = 20260929


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def exact_between_mean(D: np.ndarray, labels: np.ndarray) -> float:
    """Exact mean cosine over unordered pairs belonging to different documents."""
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


def query_support(D: np.ndarray, Q: np.ndarray, temperature: float) -> np.ndarray:
    out = []
    for q in Q:
        s = D @ q
        z = (s.max() - s) / max(float(s.std()), 1e-10)
        out.append(float(np.exp(-z / temperature).sum(dtype=np.float64)))
    return np.asarray(out)


def audit_embedding_metadata(emb: Path, model: str) -> dict:
    p = emb / "embed_meta.json"
    if not p.exists():
        raise FileNotFoundError(f"missing embedding metadata: {p}")
    meta = json.loads(p.read_text(encoding="utf-8"))
    if meta.get("model") != model:
        raise RuntimeError(f"wrong embedding model in metadata: {meta.get('model')}")
    offenders = []
    for corpus, row in meta.get("doc_token_stats", {}).items():
        if int(row.get("n_over_max_seq", -1)) != 0:
            offenders.append(f"{corpus} documents")
    for corpus, qtypes in meta.get("query_token_stats", {}).items():
        for qtype, row in qtypes.items():
            if int(row.get("n_over_max_seq", -1)) != 0:
                offenders.append(f"{corpus}/{qtype} queries")
    if offenders:
        raise RuntimeError("embedding metadata reports truncation: " + ", ".join(offenders))
    return meta


def holm_adjust(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty_like(p, dtype=float)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * float(p[idx]))
        adjusted[idx] = min(1.0, running)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-embedding-0.6b")
    args = parser.parse_args()
    model = args.model
    emb = WS / f"embeddings_{model}"
    out = WS / "results" / f"embedding_swap_{model}" / "common_component_k_significance"
    out.mkdir(parents=True, exist_ok=True)
    meta = audit_embedding_metadata(emb, model)
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []
    calibration: list[dict] = []

    for corpus in CORPORA:
        D = norm(np.load(emb / f"{corpus}_doc_emb.npy"))
        labels = pd.read_parquet(
            DATA / corpus / "text_units.parquet", columns=["document_id"]
        )["document_id"].astype(str).to_numpy()
        b = exact_between_mean(D, labels)
        if not 0 < b < 1:
            raise RuntimeError(f"invalid between-document cosine for {corpus}: {b}")
        temperature = math.sqrt(b / (1.0 - b))
        calibration.append(dict(
            corpus=corpus, n_chunks=len(D), n_documents=len(np.unique(labels)),
            between_document_mean_cosine=b, temperature=temperature,
            embedding_dimension=D.shape[1],
        ))
        for qtype in QTYPES:
            Q = norm(np.load(emb / f"{corpus}_{qtype}_q_emb.npy"))
            qobjects = json.loads((QUERIES / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            if len(Q) != len(qobjects):
                raise RuntimeError(f"query count mismatch for {corpus}/{qtype}")
            raw = query_support(D, Q, temperature)
            raw_t1 = query_support(D, Q, 1.0)
            K_estimated = np.maximum(np.ceil(raw * N_REF / len(D)), 1).astype(int)
            K_t1_estimated = np.maximum(np.ceil(raw_t1 * N_REF / len(D)), 1).astype(int)
            # 350 is the shared reranking pool used by the evaluation pipeline;
            # it is not a parameter of the estimator.
            K = np.minimum(K_estimated, 350)
            K_t1 = np.minimum(K_t1_estimated, 350)
            scope = "global" if "global" in qtype else "local"
            for obj, support, k_est, kval, support_t1, k_t1_est, kval_t1 in zip(
                    qobjects, raw, K_estimated, K, raw_t1, K_t1_estimated, K_t1):
                rows.append(dict(corpus=corpus, qtype=qtype, scope=scope,
                                 question_id=str(obj["id"]), raw_support=support,
                                 K_estimated=int(k_est), K_common_component=int(kval),
                                 evaluation_pool=350, temperature=temperature,
                                 raw_support_T1=support_t1, K_T1_estimated=int(k_t1_est),
                                 K_T1=int(kval_t1)))

    per_query = pd.DataFrame(rows)
    calib = pd.DataFrame(calibration)
    summary = per_query.groupby(["corpus", "scope"], as_index=False).agg(
        n=("question_id", "size"), mean_K=("K_common_component", "mean"),
        median_K=("K_common_component", "median"), std_K=("K_common_component", "std"),
        min_K=("K_common_component", "min"), max_K=("K_common_component", "max"),
        mean_K_T1=("K_T1", "mean"),
    )
    qtype_summary = per_query.groupby(["corpus", "qtype"], as_index=False).agg(
        n=("question_id", "size"), mean_K=("K_common_component", "mean"),
        median_K=("K_common_component", "median"), std_K=("K_common_component", "std"),
        mean_K_T1=("K_T1", "mean"),
    )

    tests = []
    groups = {}
    for corpus in CORPORA:
        d = per_query[per_query.corpus == corpus]
        local = d.loc[d.scope == "local", "K_common_component"].to_numpy(float)
        glob = d.loc[d.scope == "global", "K_common_component"].to_numpy(float)
        u = stats.mannwhitneyu(glob, local, alternative="two-sided")
        auc = float(u.statistic / (len(glob) * len(local)))
        boot = glob[rng.integers(0, len(glob), (B, len(glob)))].mean(1) - local[
            rng.integers(0, len(local), (B, len(local)))
        ].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        groups[corpus] = (local, glob, auc)
        tests.append(dict(group=corpus, n_local=len(local), n_global=len(glob),
                          mean_K_local=local.mean(), mean_K_global=glob.mean(),
                          mean_difference=glob.mean() - local.mean(), ci_lo=lo, ci_hi=hi,
                          auc_global_vs_local=auc, cliffs_delta=2 * auc - 1,
                          p_value=float(u.pvalue), test="Mann-Whitney U"))

    raw_ps = np.asarray([r["p_value"] for r in tests])
    for row, p_adj in zip(tests, holm_adjust(raw_ps)):
        row["holm_p_three_corpora"] = p_adj

    macro_diff = float(np.mean([g.mean() - l.mean() for l, g, _ in groups.values()]))
    boot_parts = []
    for local, glob, _ in groups.values():
        boot_parts.append(glob[rng.integers(0, len(glob), (B, len(glob)))].mean(1) - local[
            rng.integers(0, len(local), (B, len(local)))
        ].mean(1))
    boot_macro = np.mean(np.vstack(boot_parts), axis=0)
    lo, hi = np.quantile(boot_macro, [0.025, 0.975])
    perm = np.empty(B)
    for i in range(B):
        diffs = []
        for local, glob, _ in groups.values():
            z = rng.permutation(np.concatenate([local, glob]))
            diffs.append(z[len(local):].mean() - z[:len(local)].mean())
        perm[i] = np.mean(diffs)
    pooled_p = (np.sum(np.abs(perm) >= abs(macro_diff)) + 1) / (B + 1)
    tests.insert(0, dict(
        group="pooled-macro", n_local=180, n_global=180,
        mean_K_local=np.mean([l.mean() for l, _, _ in groups.values()]),
        mean_K_global=np.mean([g.mean() for _, g, _ in groups.values()]),
        mean_difference=macro_diff, ci_lo=lo, ci_hi=hi,
        auc_global_vs_local=np.mean([a for _, _, a in groups.values()]),
        cliffs_delta=np.mean([2 * a - 1 for _, _, a in groups.values()]),
        p_value=pooled_p, holm_p_three_corpora=np.nan,
        test="corpus-stratified permutation",
    ))
    test_df = pd.DataFrame(tests)

    calib.to_csv(out / "corpus_calibration.csv", index=False)
    per_query.to_csv(out / "per_query.csv", index=False)
    summary.to_csv(out / "scope_summary.csv", index=False)
    qtype_summary.to_csv(out / "qtype_summary.csv", index=False)
    test_df.to_csv(out / "scope_significance.csv", index=False)

    doc_stats = meta["doc_token_stats"]
    lines = [
        f"# {model} embedding robustness: common-component K significance", "",
        "This is a K-only offline experiment. It made no LLM/API calls and used no answer or relevance annotations.", "",
        f"Model: `{meta['hf_id']}` at revision `{meta.get('revision')}`; embedding dimension {int(calib.embedding_dimension.iloc[0])}; configured context {meta['max_seq_length']} tokens.",
        "The untruncated tokenizer audit passed for every document and query before encoding.", "",
        "## Truncation audit", "",
        "| corpus | documents | mean tokens | max tokens | over model context | over 512 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for corpus in CORPORA:
        s = doc_stats[corpus]
        lines.append(f"| {corpus} | {s['n']} | {s['mean']:.1f} | {s['max']} | {s['n_over_max_seq']} | {s['n_over_512']} |")
    lines += ["", "## Local/global K separation", "",
              "| group | K local | K global | difference [95% CI] | AUC | Cliff delta | p | Holm p |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in test_df.itertuples():
        hp = "—" if pd.isna(r.holm_p_three_corpora) else f"{r.holm_p_three_corpora:.3g}"
        lines.append(f"| {r.group} | {r.mean_K_local:.1f} | {r.mean_K_global:.1f} | "
                     f"{r.mean_difference:+.1f} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}] | "
                     f"{r.auc_global_vs_local:.3f} | {r.cliffs_delta:.3f} | {r.p_value:.3g} | {hp} |")
    lines += ["", "Positive differences mean the method assigns a larger retrieval budget to global questions. "
              "The pooled p-value permutes local/global labels within each corpus; corpus p-values use a two-sided Mann–Whitney U test, with Holm correction across the three corpus tests.", ""]
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(test_df.round(5).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
