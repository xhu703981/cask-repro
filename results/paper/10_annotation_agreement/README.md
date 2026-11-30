# Relevance-annotation agreement

Generated on 2026-09-30 by `scripts/annotation_agreement_gpt.py`.

## Setup

- Primary annotator: `gemini-2.5-flash`. It produced the labels behind `02_retrieval_metrics/`: the full GTE top-500 for all 360 questions on a 4-level scale, where 3 = essential, 2 = supporting, 1 = topical but not useful, and 0 = irrelevant. Relevant means label ≥ 2.
- Second annotator: OpenAI `gpt-4.1`, temperature 0.
- Protocol: the exact primary request manifests. That means the same system prompt, the same 25-chunk batches, and the same shuffled chunk order.
- Sample: the complete 500-chunk pools of 36 questions, 3 per corpus × question type (seed 20260930), for 18,000 labels in total.
- Repairs: gpt-4.1 skipped chunks in 18 of the 720 batches. As in the primary run, only the missing chunks were re-requested. Every one of the 18,000 labels is present.
- Cost: $27.56 at list price.

## Chunk-level agreement

| Metric | Value [95% CI] |
|---|---|
| Quadratic-weighted kappa (4-level) | 0.766 [0.732, 0.793] |
| Exact 4-level agreement | 0.632 |
| Labels within one level | 0.975 |
| Binary kappa (relevant = label ≥ 2) | 0.684 [0.647, 0.719] |
| Binary agreement | 0.867 [0.854, 0.881] |
| Relevant rate, gemini / gpt-4.1 | 0.266 / 0.329 |

CIs come from a query-cluster bootstrap stratified by corpus × question type (B=10,000). Agreement is similar across corpora: binary kappa ranges from 0.656 to 0.725. gpt-4.1 is somewhat more lenient than gemini, which follows the prompt's instruction to choose the lower label when uncertain. Only 450 of 18,000 labels (2.5%) differ by two or more levels.

## Query-level and downstream agreement

- Spearman correlation of the per-question number of relevant passages under the two label sets: 0.965.
- Spearman correlation of per-question, per-method F1 under the two label sets: 0.929.

Paired F1 (CASK minus baseline, reranked order) on the same 36 questions under each label set:

| Baseline | Primary labels, delta [95% CI] | gpt-4.1 labels, delta [95% CI] |
|---|---|---|
| Taguchi | +0.279 [+0.199, +0.354] | +0.297 [+0.216, +0.370] |
| Fixed-10 | +0.255 [+0.175, +0.332] | +0.274 [+0.194, +0.350] |
| TAA-k | +0.158 [+0.089, +0.226] | +0.182 [+0.110, +0.257] |
| Fixed-100 | +0.067 [+0.034, +0.106] | +0.083 [+0.036, +0.133] |
| Self-Route | +0.067 [+0.002, +0.131] | +0.065 [-0.012, +0.144] |
| Fixed-300 | +0.048 [-0.011, +0.109] | +0.031 [-0.044, +0.111] |
| Surprise | +0.032 [-0.010, +0.079] | +0.039 [-0.018, +0.099] |

All seven deltas keep the same sign under both label sets, and their magnitudes are similar. The 36-question subset has less power than the full 360-question analysis in `02_retrieval_metrics/`, so the wider CIs for Self-Route, Fixed-300, and Surprise reflect sample size, not a change caused by the labels.

## Files

- `chunk_agreement.csv`: agreement overall and by corpus and scope.
- `label_confusion.csv`: 4x4 confusion matrix (rows: gemini, columns: gpt-4.1).
- `paired_f1_deltas_both_label_sets.csv`: the table above, with Wilcoxon p-values.
- `per_query_f1_both_label_sets.csv`: F1 and nDCG for each question, method, and label set.
- `query_level_agreement.csv`: query-level Spearman correlations.
