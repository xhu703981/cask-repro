# Hybrid-search robustness experiment

This folder contains the completed 360-query robustness experiment using one fixed hybrid retriever and no neural reranker.

## Retrieval definition

All eight K-selection methods consume the same ranking:

`score(d) = 0.80 / (60 + dense_rank(d)) + 0.20 / (60 + BM25_rank(d))`

Dense rank is full-corpus GTE-large-en-v1.5 cosine rank. BM25 uses lowercased alphanumeric tokenization. Adaptive K values are unchanged and remain estimated from the original GTE cosine distribution; hybrid search changes passage order only.

The 0.80/0.20 weight was selected on the pre-existing 60-query annotation pilot by mean lower-bound nDCG@K0, then checked on the separate 300-query annotation tranche. It remained the best sweep point overall and in each of the three corpora.

## Main outcome

Common-component K0 remains substantially better than Taguchi, TAA-k, Self-Route, and Fixed-10. It is indistinguishable from Fixed-100. Surprise has a small raw advantage (K0 win rate 0.464), but that difference is not significant after correcting across the seven comparisons (Holm p=0.078); K0 uses 29.8% fewer context tokens. Fixed-300 is significantly better in answer quality in this no-reranker setting, while using 2.55 times as many context tokens as K0.

Recorded OpenRouter cost for the full run was $73.39. This includes 2,880 answer generations, 360 Self-Route routing calls, and 5,040 directional judge calls.

## Files

- `weight_sweep_summary.csv`: aggregate development/held-out results for all 21 dense weights and three cutoffs.
- `per_query_weight_sweep.csv`: per-query weight-selection measurements.
- `selected_weight.json`: locked retrieval parameters and held-out significance result.
- `answer_quality_and_tokens.csv`: pooled, corpus, and scope results with confidence intervals and Holm corrections.
- `summary_methods.csv`: mean K, context tokens, and generation cost by method.
- `per_query_comparisons.csv`: all 2,520 paired outcomes.
- `full_run_summary.md` and `weight_selection_summary.md`: compact generated reports.

