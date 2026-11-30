# Result package for paper

This directory was `result for paper` in the working snapshot. Commands in this repo use `results/paper`.

This folder is a results-only archive. It contains the finalized numerical tables, significance tests, and per-query data for the common-component K0 study. It does not contain a manuscript or formatted paper.

## Directory map

- `00_key_tables/`: primary GTE budgets, corpus calibration, local/global separation, and query-type means.
- `01_embedding_robustness/`: GTE/BGE-M3/mGTE consistency tables plus the Qwen3 negative sensitivity result.
- `02_retrieval_metrics/`: complete top-500-pool IR evaluation, paired F1 deltas, significance, and oracle-K alignment.
- `03_answer_quality/`: pooled and stratified answer-quality comparisons against the seven retained baselines.
- `04_token_cost/`: paired token differences, bootstrap intervals, Wilcoxon tests, and Holm-adjusted p-values.
- `05_traffic_mixture/`: 20%, 50%, and 80% local-query mixture results.
- `06_top350_correction/`: the 18 queries affected by removing the artificial 300 cap, including before/after K, tokens, and judgments.
- `07_per_query/`: per-query tables supporting every aggregate result.
- `08_hybrid_no_reranker/`: fixed 0.80/0.20 GTE+BM25 RRF robustness run, including weight selection, all 360-query answer-quality comparisons, token results, and per-query outcomes.
- `KEY_RESULTS.md`: compact human-readable summary of the current numbers.
- `CLAUDE_PAPER_HANDOFF.md`: drafting instructions, source-of-truth routing, allowed claims, statistical wording, and required exclusions.

## Conventions

- The estimator produces `K_estimated = max(1, ceil(...))` without a fixed maximum.
- The reported main experiment uses `K_eval = min(K_estimated, 350)` because all methods share a reranked top-350 candidate pool.
- Answer-quality ties score 0.5.
- Multiple-comparison p-values are Holm-adjusted within the stated family.
- Positive token savings mean common-component K0 uses fewer tokens than the comparison method.
- Qwen3 is retained as a negative sensitivity result; it is not included in the primary three-model consistency claim.
- The hybrid robustness experiment changes only passage ranking. All adaptive K estimates still come from the original GTE cosine distributions.
