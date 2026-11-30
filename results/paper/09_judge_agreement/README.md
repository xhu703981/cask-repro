# Cross-judge agreement (primary reranker stack)

Generated on 2026-09-30 by `scripts/judge_agreement_cask_gpt.py --alt-model {gpt-4o,gpt-4.1}`. This replaces the older 96-pair spot-check, which compared the abandoned residual-K3 method and must not be cited.

## Setup

- Primary judge: `google/gemini-2.5-flash`. Its judgments are the ones behind `03_answer_quality/`, after the top-350 correction.
- Alternate judges: OpenAI `gpt-4o` and `gpt-4.1`, both at temperature 0.
- The prompt is the identical JUDGE_PROMPT v2 (verified string-equal to the primary). Answers are truncated at 12,000 characters. Each pair is judged in both A/B orders, and the resolution rule is the same as the primary: a criterion counts only when both orders agree, and an overall winner needs at least two criteria and a majority.
- Sample: the same 210 pairs for every judge, stratified as 3 corpora x 7 retained baselines x local/global x 5 pairs (seed 20260930).
- Cost at list price: gpt-4o $3.22, gpt-4.1 $2.72.

## Agreement with the primary judge

| Metric | gpt-4o | gpt-4.1 |
|---|---|---|
| Exact 3-way agreement | 0.629 [0.576, 0.681] | 0.729 [0.676, 0.781] |
| Cohen's kappa | 0.298 [0.220, 0.375] | 0.567 [0.485, 0.648] |
| Linear-weighted kappa | 0.330 [0.248, 0.409] | 0.628 [0.550, 0.703] |
| Pairs where both judges pick a winner | 29 | 98 |
| Same winner when both pick one | 29/29 = 1.00 [0.881, 1.00] | 96/98 = 0.980 [0.928, 0.998] |
| Pairs with opposite winners | 0 | 2 |
| Ties (alternate judge) | 180/210 | 74/210 |

Kappa CIs come from a stratified bootstrap (B=10,000). Directional CIs are Clopper-Pearson.

## Three-judge view (`three_judge_*.csv`)

| Pair | Cohen's kappa | Directional agreement | Opposite winners |
|---|---:|---:|---:|
| gemini vs gpt-4o | 0.298 | 29/29 | 0 |
| gemini vs gpt-4.1 | 0.567 | 96/98 | 2 |
| gpt-4o vs gpt-4.1 | 0.182 | 30/30 | 0 |

Fleiss' kappa across the three judges: 0.299 [0.229, 0.365]. Of 210 pairs, only 2 get opposite winners from any two judges.

CASK win rate on the sample under each judge: gemini 0.624, gpt-4o 0.543, gpt-4.1 0.683, and three-judge majority vote 0.631.

## Interpretation for the paper

The judges disagree almost entirely on whether a difference is large enough to call. They almost never disagree on which answer is better. gpt-4o is the outlier: it declares a tie on 86% of pairs, and it agrees with gpt-4.1 less than either agrees with gemini. The primary judge sits between the two GPT judges in decisiveness. Its CASK win rate (0.624) lies between gpt-4o's (0.543) and gpt-4.1's (0.683) and is close to the majority vote (0.631), so the primary judge neither inflates nor deflates CASK's advantage. Per-baseline slices contain only 30 pairs and are descriptive only.

## Files

- `gpt-4o/`, `gpt-4.1/`: `agreement_summary.csv` (overall and by corpus, scope, and baseline), `confusion_matrix.csv`, `agreement_by_criterion.csv`, `per_pair_judgments.csv`.
- `three_judge_pairwise.csv`, `three_judge_fleiss.csv`: cross-judge summary.
