"""Evaluate adaptive K on the complete, current-GTE top-500 pilot qrels."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

R = WS / "results" / "gte_mainline"
PILOT_DIR = R / "relevance_annotations" / "pilot_top500_stratified"
REMAINING_DIR = R / "relevance_annotations" / "full_top500_remaining"
CACHE = WS / "caches" / "bge_m3_rerank_gte_top350.json"

METHOD_PATHS = {
    "common-component": R / "full_common_component_vs_surprise" / "answers_K0_common_component.jsonl",
    "Surprise": R / "baselines_gen" / "answers_surprise_top350.jsonl",
    "Taguchi": R / "baselines_gen" / "answers_taguchi.jsonl",
    "TAA-k": R / "baselines_gen" / "answers_taa_k_top350.jsonl",
    "Self-Route": R / "baselines_gen" / "answers_self_route.jsonl",
    "fixed-10": R / "fixed_baselines_gen" / "answers_fixed_10.jsonl",
    "fixed-100": R / "fixed_baselines_gen" / "answers_fixed_100.jsonl",
    "fixed-300": R / "fixed_baselines_gen" / "answers_fixed_300.jsonl",
}


def jread(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def k_maps() -> dict[str, dict[tuple[str, str, str], int]]:
    result = {}
    for method, path in METHOD_PATHS.items():
        result[method] = {
            (r["corpus"], r["qtype"], str(r["question_id"])): int(r["k"])
            for r in jread(path)
            if r.get("answer")
        }
    return result


def dcg(labels: np.ndarray) -> float:
    return float(np.sum((2.0 ** labels - 1.0) / np.log2(np.arange(2, len(labels) + 2))))


def score(order: list[int], labels: dict[int, int], k: int) -> dict:
    chosen = order[: min(k, len(order))]
    vals = np.asarray([labels[i] for i in chosen], dtype=int)
    relevant = vals >= 2
    total_rel = sum(v >= 2 for v in labels.values())
    p = float(relevant.mean()) if len(vals) else 0.0
    r = float(relevant.sum() / total_rel) if total_rel else np.nan
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    ideal = np.sort(np.asarray(list(labels.values()), dtype=int))[::-1][: len(vals)]
    return {
        "k_scored": len(vals),
        "precision": p,
        "recall_at_top500": r,
        "f1_at_top500": f1,
        "ndcg_at_k": dcg(vals) / dcg(ideal) if dcg(ideal) else np.nan,
        "relevant_retrieved": int(relevant.sum()),
        "relevant_in_top500": total_rel,
    }


def oracle_k(order: list[int], labels: dict[int, int], max_k: int = 300) -> tuple[int, float]:
    rel = np.asarray([labels[i] >= 2 for i in order[:max_k]], dtype=int)
    total = sum(v >= 2 for v in labels.values())
    if not total:
        return 1, 0.0
    ks = np.arange(1, len(rel) + 1)
    hits = np.cumsum(rel)
    p = hits / ks
    r = hits / total
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p, dtype=float), where=(p + r) > 0)
    best = int(np.argmax(f1))
    return best + 1, float(f1[best])


def bootstrap_delta(values: np.ndarray, seed: int = 20260928) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(20000, len(values)))].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    if args.scope == "full":
        annotation_paths = [PILOT_DIR / "annotations.jsonl", REMAINING_DIR / "annotations.jsonl"]
        expected_queries = 360
        out = R / "relevance_annotations" / "full_top500_evaluation"
    else:
        annotation_paths = [PILOT_DIR / "annotations.jsonl"]
        expected_queries = 60
        out = PILOT_DIR / "evaluation"

    by_query: dict[tuple[str, str, str], dict[int, int]] = {}
    rank_by_query: dict[tuple[str, str, str], dict[int, int]] = {}
    for path in annotation_paths:
        for r in iter_jsonl(path):
            key = (r["corpus"], r["qtype"], str(r["query_id"]))
            by_query.setdefault(key, {})[int(r["chunk_id"])] = int(r["label"])
            rank_by_query.setdefault(key, {})[int(r["chunk_id"])] = int(r["chunk_rank"])
    if len(by_query) != expected_queries or any(len(v) != 500 for v in by_query.values()):
        counts = sorted(len(v) for v in by_query.values())
        raise RuntimeError(f"{args.scope} incomplete: queries={len(by_query)}, label counts={counts[:3]}...{counts[-3:]}")

    kmaps = k_maps()
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    cached_pools: dict[tuple[str, str, str], list[tuple[int, float]]] = defaultdict(list)
    for raw_key, value in cache.items():
        corpus, qtype, qid, cid = raw_key.split("|")
        cached_pools[(corpus, qtype, qid)].append((int(cid), float(value)))
    rows, oracle_rows = [], []
    for key, labels in by_query.items():
        corpus, qtype, qid = key
        dense = [cid for cid, _ in sorted(rank_by_query[key].items(), key=lambda x: x[1])]
        cached = cached_pools[key]
        if len(cached) != 350 or any(cid not in labels for cid, _ in cached):
            raise RuntimeError(f"incomplete reranker pool for {key}: cached={len(cached)}")
        # Use the exact candidate pool used by answer generation.  It is fully
        # contained in the newly annotated current-GTE top-500, even though a
        # few boundary items differ from the present dense top-350.
        reranked = [cid for cid, _ in sorted(cached, key=lambda x: x[1], reverse=True)]
        for ranker, order in (("gte_dense", dense), ("gte_to_bge_rerank", reranked)):
            ok, of1 = oracle_k(order, labels)
            oracle_rows.append({"corpus": corpus, "qtype": qtype, "scope": "global" if "global" in qtype else "local",
                                "question_id": qid, "ranker": ranker, "oracle_k_f1_1to300": ok,
                                "oracle_f1": of1, "relevant_in_top500": sum(v >= 2 for v in labels.values())})
            for method, mapping in kmaps.items():
                rows.append({"corpus": corpus, "qtype": qtype, "scope": "global" if "global" in qtype else "local",
                             "question_id": qid, "ranker": ranker, "method": method,
                             **score(order, labels, mapping[key])})

    pq = pd.DataFrame(rows)
    oq = pd.DataFrame(oracle_rows)
    out.mkdir(parents=True, exist_ok=True)
    pq.to_csv(out / "per_query_metrics.csv", index=False)
    oq.to_csv(out / "per_query_oracle.csv", index=False)
    summary = pq.groupby(["ranker", "corpus", "method"], as_index=False).agg(
        n=("question_id", "size"), mean_k=("k_scored", "mean"),
        precision=("precision", "mean"), recall=("recall_at_top500", "mean"),
        f1=("f1_at_top500", "mean"), ndcg=("ndcg_at_k", "mean"),
        relevant_in_top500=("relevant_in_top500", "mean"))
    summary.to_csv(out / "summary.csv", index=False)

    comparisons = []
    for ranker in pq.ranker.unique():
        p = pq[pq.ranker == ranker]
        wide = p.pivot(index=["corpus", "qtype", "question_id"], columns="method", values="f1_at_top500")
        for corpus in ["pooled", *sorted(p.corpus.unique())]:
            w = wide if corpus == "pooled" else wide[wide.index.get_level_values("corpus") == corpus]
            for baseline in METHOD_PATHS:
                if baseline == "common-component":
                    continue
                mean, lo, hi = bootstrap_delta((w["common-component"] - w[baseline]).to_numpy())
                comparisons.append({"ranker": ranker, "corpus": corpus, "baseline": baseline,
                                    "n": len(w), "f1_delta": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(comparisons).to_csv(out / "paired_f1_deltas.csv", index=False)

    correlations = []
    main = pq[pq.method == "common-component"].merge(
        oq, on=["corpus", "qtype", "scope", "question_id", "ranker", "relevant_in_top500"])
    for ranker in main.ranker.unique():
        for corpus in ["pooled", *sorted(main.corpus.unique())]:
            x = main[main.ranker == ranker]
            if corpus != "pooled":
                x = x[x.corpus == corpus]
            rho, pvalue = stats.spearmanr(x.k_scored, x.oracle_k_f1_1to300)
            correlations.append({"ranker": ranker, "corpus": corpus, "n": len(x),
                                 "spearman_k_vs_oracle": rho, "p_value": pvalue,
                                 "mae_k_vs_oracle": float(np.mean(np.abs(x.k_scored - x.oracle_k_f1_1to300)))})
    pd.DataFrame(correlations).to_csv(out / "k_oracle_alignment.csv", index=False)

    primary = summary[summary.ranker == "gte_to_bge_rerank"]
    deltas = pd.DataFrame(comparisons)
    title = "Complete-current-pool IR full evaluation" if args.scope == "full" else "Complete-current-pool IR pilot"
    description = (f"{expected_queries} questions have complete LLM relevance labels for the current GTE dense top-500. "
                   "Relevant means label >= 2. Recall is relative to relevant passages within that annotated pool.")
    lines = [f"# {title}", "", description, "",
             "## GTE top-350 -> BGE reranker", "",
             "| corpus | method | n | mean K | P | R@pool | F1@pool | nDCG@K | mean relevant/pool |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    order = list(METHOD_PATHS)
    for corpus in sorted(primary.corpus.unique()):
        for method in order:
            r = primary[(primary.corpus == corpus) & (primary.method == method)].iloc[0]
            lines.append(f"| {corpus} | {method} | {int(r.n)} | {r.mean_k:.1f} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | {r.ndcg:.3f} | {r.relevant_in_top500:.1f} |")
    lines += ["", "## Paired F1: common-component minus baseline", "",
              "| corpus | baseline | delta | 95% bootstrap CI |", "|---|---|---:|---:|"]
    d = deltas[deltas.ranker == "gte_to_bge_rerank"]
    for r in d.itertuples():
        lines.append(f"| {r.corpus} | {r.baseline} | {r.f1_delta:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    sample_limit = (
        "- Each corpus has 120 questions in the full evaluation."
        if args.scope == "full"
        else "- With only 20 questions per corpus, corpus-level intervals are intentionally treated as pilot evidence."
    )
    lines += ["", "## Limits", "",
              "- These are LLM relevance judgments, not human qrels.",
              "- All methods share the same ranking and differ mainly in K, so this evaluates cutoff/budget quality rather than the retrieval model itself.",
              sample_limit, ""]
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(primary.round(4).to_string(index=False))
    print("\nPaired deltas\n", d.round(4).to_string(index=False))
    print("\nK-oracle alignment\n", pd.DataFrame(correlations).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
