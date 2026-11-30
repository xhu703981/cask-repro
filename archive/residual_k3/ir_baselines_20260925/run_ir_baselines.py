"""IR baselines 20260925: residual-k3 + Taguchi + TAA-top350 + surprise-top350 + fixed K + K_sup.
AP News + Podcast. Reuses label merge + BGE cache from analysis/ksup_rerank_ir_20260919.
No answer generation. Prefer cache-only (no CrossEncoder load if complete).
"""
from __future__ import annotations
import io, json, sys, time
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = _REPO
B = ROOT / "benchmarkqed"
OUT = Path(__file__).resolve().parent
ANN = B / "relevance_annotations"
EMB = B / "embeddings"
DATA = ROOT / "data"
V2 = ROOT / "analysis" / "adaptive_k_v2"
OLD_IR = ROOT / "analysis" / "ksup_rerank_ir_20260919"
BUDGETS = _REPO / "archive" / "residual_k3" / "k_budgets"

LATER = ANN / "run_ap_news-podcast_activity_global-activity_local-data_global-data_local_top350_ab427dc25b"
CACHE = OLD_IR / "bge_m3_cache.json"
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
CORPORA = ["ap_news", "podcast"]
CE_POOL = 350


def log(msg: str) -> None:
    print(msg, flush=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def support(c: np.ndarray) -> float:
    s = float(c.std())
    return float(np.exp((c - c.max()) / s).sum()) if s > 1e-10 else 1.0


def norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def prf(rel_flags_in_rank_order: np.ndarray, k: int, n_rel: int) -> tuple[float, float, float]:
    k = int(max(1, min(k, len(rel_flags_in_rank_order))))
    tp = float(rel_flags_in_rank_order[:k].sum())
    p = tp / k
    r = tp / n_rel if n_rel else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def load_annotations() -> pd.DataFrame:
    """Same merge as run_ir_table.py: repaired earlier + later ab427dc25b, complete top-350."""
    later = pd.read_csv(LATER / "annotations.csv")
    repaired = pd.read_csv(V2 / "legacy_repaired_labels.csv")
    for df in (later, repaired):
        df["query_id"] = df["query_id"].astype(str)
        df["corpus"] = df["corpus"].astype(str)
        df["qtype"] = df["qtype"].astype(str)
    later = later[later.corpus.isin(CORPORA)].copy()
    repaired = repaired[repaired.corpus.isin(CORPORA)].copy()

    def keep_complete(df):
        sizes = df.groupby(["corpus", "qtype", "query_id"]).size()
        ok = sizes[sizes == 350].index
        return df.set_index(["corpus", "qtype", "query_id"]).loc[ok].reset_index()

    later = keep_complete(later)
    repaired = keep_complete(repaired)
    later_keys = set(zip(later.corpus, later.qtype, later.query_id))
    mask = [k not in later_keys for k in zip(repaired.corpus, repaired.qtype, repaired.query_id)]
    repaired = repaired.loc[mask]
    ann = pd.concat([repaired, later], ignore_index=True)
    need = ["corpus", "qtype", "query_id", "original_chunk_index", "label"]
    missing = [c for c in need if c not in ann.columns]
    if missing:
        raise SystemExit(f"annotation missing columns: {missing}")
    return ann


def load_k_maps() -> dict[str, dict[tuple[str, str, str], int]]:
    """Map method -> {(corpus, qtype, query_id): K}."""
    maps: dict[str, dict[tuple[str, str, str], int]] = {}

    def _load(path: Path, kcol: str, method: str, idcol: str = "question_id"):
        df = pd.read_csv(path)
        df = df[df.corpus.isin(CORPORA)].copy()
        df[idcol] = df[idcol].astype(str)
        df["qtype"] = df["qtype"].astype(str)
        df["corpus"] = df["corpus"].astype(str)
        m = {}
        for row in df.itertuples(index=False):
            m[(row.corpus, row.qtype, getattr(row, idcol))] = int(getattr(row, kcol))
        maps[method] = m
        log(f"loaded {method}: {len(m)} keys from {path.name} (col={kcol})")

    _load(BUDGETS / "per_query_k3.csv", "K3", "residual-k3")
    _load(BUDGETS / "per_query_taguchi.csv", "K", "Taguchi")
    _load(BUDGETS / "per_query_taa_k_top350.csv", "K", "TAA-k-top350")
    _load(BUDGETS / "per_query_surprise_top350.csv", "K", "surprise-top350")
    return maps


def main():
    (OUT / "run_log.txt").write_text("", encoding="utf-8")
    t0 = time.time()
    log(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    ann = load_annotations()
    nq = ann.groupby(["corpus", "qtype", "query_id"]).ngroups
    log(f"annotations queries={nq} rows={len(ann)}")
    log(repr(ann.groupby("corpus").query_id.nunique().to_dict()))

    k_maps = load_k_maps()

    # embeddings for dense order + K_sup continuity
    states = {}
    for corpus in CORPORA:
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        qmap = {}
        for qt in QTYPES:
            Q = norm(np.load(EMB / f"{corpus}_{qt}_q_emb.npy"))
            qs = json.loads((B / corpus / "queries" / f"{qt}.json").read_text(encoding="utf-8"))
            assert len(qs) == len(Q)
            for q, qe in zip(qs, Q):
                c = D @ qe
                order = np.argsort(-c)
                ranks = np.empty(len(D), int)
                ranks[order] = np.arange(1, len(D) + 1)
                qmap[(qt, str(q["id"]))] = dict(c=c, order=order, ranks=ranks)
        states[corpus] = dict(D=D, qmap=qmap)
        log(f"embeddings {corpus}: docs={len(D)} queries={len(qmap)}")

    skip_pool = []
    skip_zero = []
    skip_k = []
    records = []
    for (corpus, qt, qid), g in ann.groupby(["corpus", "qtype", "query_id"], sort=True):
        key = (corpus, qt, str(qid))
        st = states[corpus]["qmap"].get((qt, str(qid)))
        if st is None:
            skip_pool.append((*key, "missing_embedding_query"))
            continue
        ids = g.original_chunk_index.to_numpy(int)
        ranks = st["ranks"]
        if set(ranks[ids]) != set(range(1, CE_POOL + 1)):
            skip_pool.append((*key, "pool_mismatch"))
            continue
        labels = np.zeros(CE_POOL, int)
        labels[ranks[ids] - 1] = g.label.to_numpy(int)
        rel = labels >= 2
        n_rel = int(rel.sum())
        if n_rel == 0:
            skip_zero.append(key)
            continue
        # require all adaptive K sources present
        missing_methods = [m for m, mp in k_maps.items() if key not in mp]
        if missing_methods:
            skip_k.append((*key, ",".join(missing_methods)))
            continue
        c = st["c"]
        order = st["order"]
        ksup = support(c)
        k_ceil = int(np.clip(np.ceil(ksup), 1, 300))
        records.append(
            dict(
                corpus=corpus,
                qtype=qt,
                query_id=str(qid),
                k_sup=ksup,
                k_ceil=k_ceil,
                n_rel=n_rel,
                top350=order[:CE_POOL],
                rel350=rel.astype(bool),
                k_by_method={
                    "residual-k3": k_maps["residual-k3"][key],
                    "Taguchi": k_maps["Taguchi"][key],
                    "TAA-k-top350": k_maps["TAA-k-top350"][key],
                    "surprise-top350": k_maps["surprise-top350"][key],
                    "fixed-10": 10,
                    "fixed-50": 50,
                    "fixed-100": 100,
                    "fixed-300": 300,
                    "K_sup": k_ceil,
                },
            )
        )

    log(f"usable queries={len(records)}")
    log(f"skip_pool={len(skip_pool)} skip_zero_rel={len(skip_zero)} skip_missing_k={len(skip_k)}")
    for s in skip_pool:
        log(f"  SKIP pool {s}")
    for s in skip_zero:
        log(f"  SKIP zero_rel {s}")
    for s in skip_k:
        log(f"  SKIP missing_k {s}")

    # coverage vs 120/120
    cov = pd.Series([r["corpus"] for r in records]).value_counts().to_dict()
    for c in CORPORA:
        log(f"coverage {c}: {cov.get(c, 0)}/120")

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    log(f"cache entries={len(cache)}")

    methods_order = [
        "fixed-10",
        "fixed-50",
        "fixed-100",
        "fixed-300",
        "K_sup",
        "residual-k3",
        "Taguchi",
        "TAA-k-top350",
        "surprise-top350",
    ]

    per_query_rows = []
    cache_miss_queries = []

    for i, r in enumerate(records):
        rel_dense = r["rel350"]
        # dense metrics
        for method in methods_order:
            k = int(r["k_by_method"][method])
            # clip K to annotated pool size for scoring
            k_score = int(max(1, min(k, CE_POOL)))
            p, rec, f1 = prf(rel_dense, k_score, r["n_rel"])
            per_query_rows.append(
                dict(
                    corpus=r["corpus"],
                    qtype=r["qtype"],
                    query_id=r["query_id"],
                    method=method,
                    ranker="dense",
                    k=k,
                    k_scored=k_score,
                    precision=p,
                    recall=rec,
                    f1=f1,
                    n_rel=r["n_rel"],
                    k_sup=r["k_sup"],
                )
            )

        # bge-rerank order from cache
        top350 = r["top350"]
        scores = np.empty(CE_POOL, float)
        missing = 0
        for j, cid in enumerate(top350):
            key = f"{r['corpus']}|{r['qtype']}|{r['query_id']}|{int(cid)}"
            if key in cache:
                scores[j] = cache[key]
            else:
                missing += 1
                scores[j] = -1e9
        if missing:
            cache_miss_queries.append((r["corpus"], r["qtype"], r["query_id"], missing))
            # still score with partial cache (missing at bottom); log
            log(f"WARN cache miss {missing}/350 for {r['corpus']} {r['qtype']} {r['query_id']}")

        rr_order = np.argsort(-scores)
        rel_rr = r["rel350"][rr_order]
        for method in methods_order:
            k = int(r["k_by_method"][method])
            k_score = int(max(1, min(k, CE_POOL)))
            p, rec, f1 = prf(rel_rr, k_score, r["n_rel"])
            per_query_rows.append(
                dict(
                    corpus=r["corpus"],
                    qtype=r["qtype"],
                    query_id=r["query_id"],
                    method=method,
                    ranker="bge-reranker-v2-m3",
                    k=k,
                    k_scored=k_score,
                    precision=p,
                    recall=rec,
                    f1=f1,
                    n_rel=r["n_rel"],
                    k_sup=r["k_sup"],
                )
            )

    log(f"cache_miss_queries={len(cache_miss_queries)}")

    pq = pd.DataFrame(per_query_rows)
    pq.to_csv(OUT / "ir_per_query.csv", index=False)

    summary = (
        pq.groupby(["corpus", "method", "ranker"], sort=False)
        .agg(
            n=("query_id", "size"),
            mean_k=("k", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
        )
        .reset_index()
    )
    summary["method"] = pd.Categorical(summary["method"], methods_order, ordered=True)
    summary = summary.sort_values(["corpus", "ranker", "method"]).reset_index(drop=True)
    summary.to_csv(OUT / "ir_table_summary.csv", index=False)

    # markdown: primary bge, then dense secondary
    lines = [
        "# IR baselines (AP News + Podcast) — 2026-09-25",
        "",
        "Relevance: **label >= 2** on passage-support annotations (OpenAI annotation pipeline via benchmarkqed; merged `legacy_repaired_labels.csv` + `...ab427dc25b`).",
        "Pool: dense top-350 candidates per query. Macro-average over queries with complete top-350 labels, non-zero relevants, and dense-pool alignment.",
        "K selected by each method (from archive/residual_k3/k_budgets CSVs, or fixed / recomputed K_sup).",
        "Primary ranker: **bge-reranker-v2-m3** reorder of dense top-350 (scores from `analysis/ksup_rerank_ir_20260919/bge_m3_cache.json`). Dense order reported as secondary.",
        "Recall = TP@K / (# labeled relevants in the annotated top-350 pool). Not full-corpus qrels.",
        "",
        f"Coverage: ap_news={cov.get('ap_news', 0)}/120, podcast={cov.get('podcast', 0)}/120. "
        f"Skipped pool-mismatch={len(skip_pool)}, zero-rel={len(skip_zero)}, missing-K={len(skip_k)}.",
        "",
        "## Primary: bge-reranker-v2-m3",
        "",
        "| Corpus | Method | n | mean K | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    bge = summary[summary.ranker == "bge-reranker-v2-m3"]
    for row in bge.itertuples(index=False):
        lines.append(
            f"| {row.corpus} | {row.method} | {int(row.n)} | {row.mean_k:.2f} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} |"
        )
    lines += [
        "",
        "## Secondary: dense order",
        "",
        "| Corpus | Method | n | mean K | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    dense = summary[summary.ranker == "dense"]
    for row in dense.itertuples(index=False):
        lines.append(
            f"| {row.corpus} | {row.method} | {int(row.n)} | {row.mean_k:.2f} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} |"
        )
    if skip_pool:
        lines += ["", "## Skipped queries (pool mismatch)", ""]
        for s in skip_pool:
            lines.append(f"- `{s[0]}` / `{s[1]}` / `{s[2]}` ({s[3]})")
    (OUT / "ir_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    readme = f"""# IR baselines 2026-09-25 (residual-k3 workspace)

## Goal
Recompute Precision / Recall / F1 at per-query K for current mainline K selectors on AP News + Podcast, using existing passage-support relevance annotations. **No answer generation.**

## Labels
- Merge logic matches `analysis/ksup_rerank_ir_20260919/run_ir_table.py`:
  - later batch: `benchmarkqed/relevance_annotations/run_ap_news-podcast_..._ab427dc25b/annotations.csv`
  - plus non-overlapping repaired earlier labels: `analysis/adaptive_k_v2/legacy_repaired_labels.csv`
- Keep only queries with complete dense top-350 annotation pools.
- **Relevant = label >= 2** (passage-support scale from OpenAI annotation pipeline in benchmarkqed scripts).
- These are **not** full-corpus human qrels; recall is over labeled relevants inside the annotated top-350 pool.

## Ranking
- K from method CSV (or fixed / recomputed K_sup). Documents at that K scored in:
  1. **Primary:** BAAI/bge-reranker-v2-m3 order of dense top-350 (`bge_m3_cache.json`)
  2. **Secondary:** dense similarity order
- K may exceed 350 for some methods; scoring clips to the annotated pool of 350.

## Methods
| Method | K source |
|---|---|
| residual-k3 | `k_budgets/per_query_k3.csv` column `K3` |
| Taguchi | `k_budgets/per_query_taguchi.csv` column `K` (full-corpus) |
| TAA-k-top350 | `k_budgets/per_query_taa_k_top350.csv` |
| surprise-top350 | `k_budgets/per_query_surprise_top350.csv` (not full-corpus) |
| fixed-10/50/100/300 | constants |
| K_sup | `clip(ceil(effective support), 1, 300)` recomputed from dense sims (continuity vs ir_table.md) |

AB-RAG and full-corpus surprise excluded.

## Coverage
- ap_news: {cov.get('ap_news', 0)}/120
- podcast: {cov.get('podcast', 0)}/120 (matches prior IR table; one query skipped for dense top-350 pool mismatch)
- skip_pool={len(skip_pool)}, skip_zero_rel={len(skip_zero)}, skip_missing_k={len(skip_k)}

## Outputs
- `ir_table.md` — human-readable summary
- `ir_table_summary.csv` — corpus × method × ranker aggregates
- `ir_per_query.csv` — per-query metrics
- `run_log.txt` — run log

## Caveat
Not academia-ready as standalone IR evaluation without noting label provenance: LLM (OpenAI) passage-support annotations on dense top-350 only, not adjudicated full-corpus qrels. F1/Recall are pool-restricted.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    log(f"done in {time.time()-t0:.1f}s")
    print(summary[summary.ranker == "bge-reranker-v2-m3"].to_string(index=False))
    print("---")
    print(summary[summary.ranker == "dense"].to_string(index=False))


if __name__ == "__main__":
    main()
