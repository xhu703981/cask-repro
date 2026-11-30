# IR baselines 2026-09-25 (residual-k3 workspace)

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
- ap_news: 120/120
- podcast: 119/120 (matches prior IR table; one query skipped for dense top-350 pool mismatch)
- skip_pool=1, skip_zero_rel=0, skip_missing_k=0

## Outputs
- `ir_table.md` — human-readable summary
- `ir_table_summary.csv` — corpus × method × ranker aggregates
- `ir_per_query.csv` — per-query metrics
- `run_log.txt` — run log

## Caveat
Not academia-ready as standalone IR evaluation without noting label provenance: LLM (OpenAI) passage-support annotations on dense top-350 only, not adjudicated full-corpus qrels. F1/Recall are pool-restricted.
