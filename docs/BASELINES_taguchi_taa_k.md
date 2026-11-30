# Baseline prep notes: Taguchi Adaptive-k & TAA-k

## Taguchi Adaptive-k

- Script: `residual_k3_workspace/scripts/compute_taguchi_k.py`
- Output: `residual_k3_workspace/k_budgets/per_query_taguchi.csv`
- Summary: `residual_k3_workspace/k_budgets/SUMMARY_taguchi.md`
- Gap rule: reused from `benchmarkqed/136_taguchi_adaptive_k_retrieve_answer.py`
  (`ignore_extreme=0.0`, `ignore_extreme_tail=0.1`, `retrieve_more=5`;
  `K = clip(raw_threshold_index + 1 + retrieve_more, 1, 300)`).
- **Candidate pool used: full corpus** dense cosine scores
  (`D @ q` over all docs), matching residual-k3 **K selection** in
  `compute_residual_k3_new.py` / `METHOD.md`.
  Note: residual answer generation later reranks dense top-350; that is a
  separate stage and was **not** used as the Taguchi gap-search pool.
- Embeddings: `residual_k3_workspace/benchmarkqed/embeddings/`
  (`{corpus}_doc_emb.npy`, `{corpus}_{qtype}_q_emb.npy`).
- Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for
  `ap_news`, `podcast`, `ect_qa` only (no multihop).

## TAA-k (Tail-Aware Adaptive-k)

- Cloned to: `adaptive-k/work/taa-k/` (https://github.com/37-ailab/TAA-k)
- License: MIT (Copyright 2026 37-ailab)
- Adapter: `residual_k3_workspace/scripts/taa_k_adapter.py`
  - Default: smoke-test 1 query (no full CSV).
  - `--emit`: write `k_budgets/per_query_taa_k.csv` (same keys).

### How to call cutoff from dense similarity scores

Given `score_list`: cosine similarities sorted **descending**:

1. `kneedle = _knee_detection(score_list, min_topn=0)`  (`reranker.py`)
2. `windowRadius = int(sqrt(n * log10(max(n, 2))))`
3. Search window `[kneedle - radius, kneedle + radius]` (clamped)
4. `K = evtCvmWindowTruncation(score_list, windowMin, windowMax, step=1)`
   (`TAA-k.py`): for each candidate `k`, fit GPD to exceedances
   `score[k] - score[k:]` and pick `k` with best Cramér-von Mises statistic.

Deps for cutoff-only path: `numpy`, `scipy` (no torch / no embedding API).
Upstream scripts hard-code remote embedding URLs; the adapter bypasses those
and feeds precomputed residual-k3 scores.

## Not done (by design)

- No OpenRouter AQ / judge runs
- `per_query_k3.csv` and residual answers untouched

## TAA-k emit (2026-09-25)

- Full-corpus pool: `k_budgets/per_query_taa_k.csv` + `SUMMARY_taa_k.md`
  - **360/360 clipped to K=300** (Kneedle knee deep in long tail on full pool). Mean K=300.
- Top-350 pool variant (auto-emitted due to high clip): `per_query_taa_k_top350.csv` + `SUMMARY_taa_k_top350.md`
  - Mean K ≈ 30.9; only 8/360 at 300 — preferred diagnostic when full-pool saturates.
- Adapter: `scripts/taa_k_adapter.py --emit` (BelowNormal). No AQ / no `per_query_k3.csv` edits.

## DynamicRAG prep (budget-only, no weights)

- Clone: `work/DynamicRAG/`
- Stub: `scripts/compute_dynamicrag_k.py` (`--dry-run` OK; `--smoke` refuses HF/vLLM load on RTX 5070)
- Docs: `docs/BASELINES_dynamicrag_k.md`
- **No** 7B/8B download or GPU inference on this machine.

## Locked experimental budget baselines (2026-09-25)

1. **Taguchi** — k_budgets/per_query_taguchi.csv (**full corpus** dense K selection)
2. **TAA-k** — full-corpus per_query_taa_k.csv saturated 360/360 @ K=300; usable diagnostic per_query_taa_k_top350.csv (historical exception — not the fairness template for K-pool choice)
3. **surprise** — k_budgets/per_query_surprise.csv (**full corpus** preferred mainline if non-degenerate after clip `[1,300]`); per_query_surprise_top350.csv is diagnostic only

Fairness rule: residual K selection is full-corpus dense; top-350 is answer/rerank only.
Do **not** force K-selectors onto top-350 merely to "match 350". See docs/BASELINES_surprise.md.

AB-RAG abandoned (do not restart). DynamicRAG still VRAM-blocked.

## Self-Route (added 2026-09-25)

Two-tier routing baseline (not continuous K): tiers **{10, 300}**; fair shell
dense top-350 -> bge -> top-K; K-only emission for later AQ.
See docs/BASELINES_self_route.md, k_budgets/per_query_self_route.csv,
k_budgets/SUMMARY_self_route.md. Adapter: scripts/self_route_adapter.py.
