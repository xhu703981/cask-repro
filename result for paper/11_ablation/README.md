# Step-by-step ablation of CASK

Generated on 2026-09-30 by `scripts/cask_ablation.py`. The script makes no API calls. It first reproduces `00_key_tables/gte_budgets_360.csv` exactly as a sanity check.

The variants use GTE-large-en-v1.5, with executed K = min(K, 350):

| Variant | Formula |
|---|---|
| S1 | ceil(S_1): soft support at T = 1 |
| S_T | ceil(S_T): adds the common-component temperature T = sqrt(b/(1-b)) |
| T2S1 | ceil(T^2 * S_1): the energy multiplier alone |
| CASK | ceil(T^2 * S_T): the final method |
| Nref | ceil(S_T * 3037 / N): the earlier size rescaling, kept for reference only |

Metrics:
- within-corpus AUC (global vs local);
- the median log2(K / oracle K) per corpus, where the oracle is the F1-optimal depth on the reranked list under the primary LLM labels, capped at 300;
- pooled Spearman correlation and mean absolute error against the oracle;
- retrieval F1, with a paired bootstrap of CASK minus each variant.

| Variant | Macro AUC | Median log2 bias (AP / Podcast / ECT) | Spread | Spearman vs oracle | MAE | F1 | CASK minus variant [95% CI] |
|---|---|---|---|---|---|---|---|
| S1 | 0.815 | +0.04 / -2.18 / -0.78 | 2.23 | 0.543 | 96.8 | 0.407 | +0.057 [+0.045, +0.068] |
| S_T | 0.817 | -0.09 / -1.07 / -0.71 | 0.98 | 0.662 | 83.5 | 0.443 | +0.020 [+0.015, +0.026] |
| T2S1 | 0.816 | -0.04 / -1.45 / -0.74 | 1.41 | 0.631 | 86.6 | 0.433 | +0.030 [+0.023, +0.037] |
| **CASK** | 0.817 | -0.18 / -0.37 / -0.64 | 0.46 | 0.701 | 73.4 | 0.463 | — |
| Nref | 0.817 | -0.09 / -0.34 / -0.76 | 0.67 | 0.690 | 74.6 | 0.462 | +0.001 [-0.000, +0.003] |

These values already reflect the final T^2 formula and do not depend on regenerating answers.

Files: `ablation_summary.csv`, `per_query_ablation.csv`.
