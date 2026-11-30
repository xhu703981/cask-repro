# Current key results

All numbers below reflect the top-350 correction and the completed 360-query experiment.

## 1. Corpus calibration

| Corpus | Chunks | Source documents | Between-document cosine | Temperature |
|---|---:|---:|---:|---:|
| AP News | 3,037 | 1,397 | 0.4857 | 0.9719 |
| Podcast | 1,829 | 60 | 0.6211 | 1.2802 |
| Earnings calls | 3,148 | 480 | 0.5112 | 1.0227 |

## 2. Local/global K separation

| Group | Mean local K | Mean global K | Difference [95% CI] | AUC | Holm p |
|---|---:|---:|---:|---:|---:|
| Pooled macro | 76.0 | 155.9 | +79.9 [+64.8, +94.8] | 0.817 | 5.0e-5 (stratified) |
| AP News | 54.0 | 149.0 | +95.1 [+67.2, +122.7] | 0.824 | 1.9e-9 |
| Podcast | 125.7 | 182.4 | +56.7 [+26.4, +87.6] | 0.692 | 3.4e-4 |
| Earnings calls | 48.4 | 136.3 | +88.0 [+72.0, +104.3] | 0.935 | 6.6e-16 |

## 3. Embedding-model robustness

| Model | Mean K | Mean local K | Mean global K | Macro AUC | Interpretation |
|---|---:|---:|---:|---:|---|
| GTE-large-en-v1.5 | 116.0 | 76.0 | 155.9 | 0.817 | Primary model |
| BGE-M3 | 141.6 | 85.9 | 197.4 | 0.873 | Consistent positive replication |
| GTE-multilingual-base | 176.5 | 123.2 | 229.8 | 0.839 | Consistent positive replication |
| Qwen3-Embedding-0.6B | 23.5 | 14.5 | 32.5 | 0.782 | Under-scaled absolute K, ordering preserved |

GTE/BGE-M3/mGTE per-query K rank correlations are 0.716, 0.798, and 0.845. All three primary models significantly separate global from local queries in every corpus. Qwen3 also preserves separation (pooled difference +18.0, 95% CI [+14.0, +22.0], stratified p=5.0e-5), but its query-only instruction creates encoding asymmetry and much smaller absolute budgets. Its result is evidence of a calibration limitation, not a loss of query ordering.

## 4. Retrieval cutoff quality

Pooled common-component F1 is 0.462 at mean executed K=116.

| Baseline | F1 difference | 95% bootstrap CI | Holm p |
|---|---:|---:|---:|
| Surprise | +0.044 | [+0.025, +0.063] | 3.5e-4 |
| Taguchi | +0.284 | [+0.259, +0.308] | 3.5e-4 |
| TAA-k | +0.194 | [+0.171, +0.216] | 3.5e-4 |
| Self-Route | +0.064 | [+0.039, +0.089] | 3.5e-4 |
| Fixed-10 | +0.276 | [+0.252, +0.300] | 3.5e-4 |
| Fixed-100 | +0.066 | [+0.050, +0.083] | 3.5e-4 |
| Fixed-300 | +0.051 | [+0.028, +0.074] | 3.5e-4 |

## 5. Answer quality and token cost

| Baseline | AQ win rate [95% CI] | AQ Holm p | Method/base tokens | Relative token savings | Token Holm p |
|---|---:|---:|---:|---:|---:|
| Taguchi | 0.819 [0.792, 0.847] | 7.0e-4 | 68,045 / 7,472 | -810.6% | 2.1e-53 |
| TAA-k | 0.665 [0.632, 0.697] | 7.0e-4 | 68,045 / 18,368 | -270.4% | 8.9e-47 |
| Surprise | 0.485 [0.453, 0.517] | 0.348 | 68,045 / 97,513 | +30.2% | 4.7e-18 |
| Self-Route | 0.610 [0.576, 0.643] | 7.0e-4 | 68,045 / 120,269 | +43.4% | 7.5e-23 |
| Fixed-10 | 0.808 [0.778, 0.836] | 7.0e-4 | 68,045 / 5,899 | -1053.6% | 7.9e-59 |
| Fixed-100 | 0.533 [0.500, 0.565] | 0.155 | 68,045 / 58,589 | -16.1% | 0.066 |
| Fixed-300 | 0.526 [0.494, 0.560] | 0.267 | 68,045 / 171,069 | +60.2% | 1.1e-58 |

Interpretation: common-component K0 is significantly better in answer quality than Taguchi, TAA-k, Self-Route, and Fixed-10. It is statistically tied with Surprise, Fixed-100, and Fixed-300. It is simultaneously better and cheaper than Self-Route, and quality-equivalent while cheaper than Surprise and Fixed-300.

## 6. Traffic-mixture sensitivity

| Baseline | Local share | AQ win rate [95% CI] | Relative token savings [95% CI] |
|---|---:|---:|---:|
| Surprise | 20% | 0.501 [0.468, 0.533] | +16.7% [+10.9%, +22.3%] |
| Surprise | 50% | 0.485 [0.453, 0.517] | +30.2% [+24.9%, +35.3%] |
| Surprise | 80% | 0.469 [0.439, 0.500] | +43.9% [+39.2%, +48.4%] |
| Self-Route | 20% | 0.612 [0.579, 0.646] | +35.9% [+31.3%, +40.3%] |
| Self-Route | 50% | 0.610 [0.576, 0.643] | +43.4% [+38.8%, +47.8%] |
| Self-Route | 80% | 0.607 [0.574, 0.640] | +51.8% [+47.4%, +56.0%] |
| Fixed-100 | 20% | 0.540 [0.507, 0.572] | -39.2% [-47.0%, -31.5%] |
| Fixed-100 | 50% | 0.533 [0.501, 0.565] | -16.1% [-23.5%, -9.0%] |
| Fixed-100 | 80% | 0.527 [0.494, 0.558] | +7.1% [+0.3%, +13.7%] |
| Fixed-300 | 20% | 0.519 [0.486, 0.551] | +52.2% [+49.5%, +54.8%] |
| Fixed-300 | 50% | 0.526 [0.493, 0.560] | +60.2% [+57.7%, +62.7%] |
| Fixed-300 | 80% | 0.534 [0.500, 0.568] | +68.3% [+65.9%, +70.5%] |

## 7. Top-350 correction

Eighteen queries previously hit the inherited 300 limit. After separating the estimator from the evaluation constraint, their mean executed K changed from 300.0 to 338.2. Their mean context increased by 20,072 tokens. Across all 360 queries, mean executed K changed from 114.1 to 116.0. All affected answers and all seven retained paired comparisons were regenerated and rejudged.

## 8. Hybrid search without a reranker

The locked robustness retriever uses weighted reciprocal-rank fusion:

`0.80 / (60 + GTE rank) + 0.20 / (60 + BM25 rank)`.

The 0.80/0.20 weight was selected on the pre-existing 60-query pilot and independently validated on the later 300 queries. Held-out nDCG@K0 was 0.6403 versus 0.6278 for pure dense retrieval; paired difference +0.0125, 95% bootstrap CI [+0.0095, +0.0156], p<1e-4. The same weight was optimal within AP News, Podcast, and earnings calls.

| Baseline | K0 AQ win rate [95% CI] | Raw p | Holm p | W/L/T | K0/base tokens | K0 token savings |
|---|---:|---:|---:|---:|---:|---:|
| Taguchi | 0.779 [0.747, 0.811] | <1e-4 | 7.0e-4 | 226/25/109 | 65,689 / 7,236 | -807.8% |
| TAA-k | 0.668 [0.632, 0.703] | <1e-4 | 7.0e-4 | 163/42/155 | 65,689 / 17,620 | -272.8% |
| Surprise | 0.464 [0.431, 0.497] | 0.039 | 0.078 | 64/90/206 | 65,689 / 93,517 | +29.8% |
| Self-Route | 0.569 [0.533, 0.606] | 5.0e-4 | 0.002 | 118/68/174 | 65,689 / 115,226 | +43.0% |
| Fixed-10 | 0.764 [0.732, 0.796] | <1e-4 | 7.0e-4 | 215/25/120 | 65,689 / 5,634 | -1066.0% |
| Fixed-100 | 0.501 [0.469, 0.533] | 0.932 | 0.932 | 69/68/223 | 65,689 / 55,759 | -17.8% |
| Fixed-300 | 0.444 [0.411, 0.478] | 0.0015 | 0.0045 | 58/98/204 | 65,689 / 167,397 | +60.8% |

Interpretation: the primary conclusion is robust to replacing the neural reranker with one fixed hybrid ranker. K0 remains much stronger than low-budget heuristics and significantly dominates Self-Route while using fewer tokens. Against Surprise, the small raw quality disadvantage does not survive seven-way correction and comes with 29.8% token savings. Fixed-300 buys a significant quality improvement in this setting, but requires 2.55 times K0's context.

## 9. Cross-model K agreement: significance

Source: `01_embedding_robustness/spearman_k_significance.csv`. Bootstrap CIs resample queries within corpus strata.

| Pair | Pooled rho [95% CI] | AP News | Podcast | Earnings calls |
|---|---:|---:|---:|---:|
| GTE–BGE-M3 | 0.716 [0.656, 0.768] | 0.856 | 0.627 | 0.799 |
| GTE–mGTE | 0.798 [0.753, 0.835] | 0.925 | 0.750 | 0.726 |
| BGE-M3–mGTE | 0.845 [0.808, 0.875] | 0.902 | 0.675 | 0.833 |

Every pair, including every Qwen3 pair, is significant pooled and within every corpus after Holm correction (all p < 1e-15). Within-corpus correlations remain high, so the pooled agreement is not an artifact of corpus-level K offsets. Podcast is the weakest corpus (0.63–0.75).

## 10. Cross-judge agreement (answer quality)

Source: `09_judge_agreement/`. The same 210 stratified CASK-vs-baseline pairs from the primary reranker stack were re-judged with the identical prompt and bidirectional protocol.

| vs gemini-2.5-flash (primary) | gpt-4o | gpt-4.1 |
|---|---|---|
| Cohen's kappa | 0.298 [0.220, 0.375] | 0.567 [0.485, 0.648] |
| Same winner when both pick one | 29/29 | 96/98 |
| Pairs with opposite winners | 0 | 2 |
| CASK sample win rate (gemini: 0.624) | 0.543 | 0.683 |

Fleiss' kappa across the three judges is 0.299 [0.229, 0.365]. The three-judge majority-vote win rate is 0.631. gpt-4o is the outlier: it calls a tie on 86% of pairs, and its kappa with gpt-4.1 is only 0.182. Across all three judges, the disagreements concern whether a difference is large enough to call, almost never which answer is better. The primary judge's win rate lies between the two GPT judges' win rates and close to the majority vote, so it neither inflates nor deflates CASK's advantage.

## 11. Relevance-annotation agreement

Source: `10_annotation_agreement/`. gpt-4.1 re-labeled the complete top-500 pools of 36 stratified questions (18,000 labels) using the exact primary batch prompts.

Quadratic-weighted kappa is 0.766 [0.732, 0.793]. Binary kappa (label ≥ 2) is 0.684 [0.647, 0.719], and binary agreement is 0.867. 97.5% of labels fall within one level of each other. gpt-4.1 is slightly more lenient: its relevant rate is 0.329, versus 0.266 for gemini. The per-question relevant counts correlate at Spearman 0.965. All seven paired F1 deltas (CASK minus baseline) keep the same sign and similar magnitude under gpt-4.1 labels.

## 12. Robustness analyses added 2026-09-30 (final T^2 formula, no API calls unless noted)

- `11_ablation/`: step-by-step build of CASK. Macro AUC stays at about 0.817 for all variants; the full method gives the best oracle rho (0.701), MAE (73.4) and F1 (0.463).
- `12_reviewer_checks/`:
  - Within-corpus rho with oracle depth: CASK 0.68; adaptive baselines at most 0.29.
  - Every AutoQ global question contains "Across the dataset".
  - Within-scope rho with oracle: CASK 0.43, LLM-K 0.33, query length 0.00.
  - Pseudo-documents: b changes by less than 0.002.
  - Distractor merge: local K roughly stable; some global K grow up to 1.8x.
  - Stratified bootstrap CIs are essentially unchanged.
- `13_llm_k_baseline/`: gemini question-only K estimate (about $0.02). AUC 0.90, but K is about 7x too small; F1 0.271 vs 0.463.
- `14_multihop_rag/`: gold evidence; oracle median K is 4. b = 0.39 shrinks K from 57 to 19 (F1 0.105 to 0.188). CASK still over-provisions about 3.7x; Adaptive-k and Fixed-10 score higher.
- `15_graphrag_bench/`: Novel and Medical; evidence is mapped approximately; oracle median K is 3. CASK over-provisions 6 to 14x and is a local-evidence limitation.
- `16_subcorpus/`: 21 topic sub-corpora with b from 0.47 to 0.65. The S1 bias correlates with b at rho -0.61; CASK cuts the bias spread by 36% and raises F1 from 0.38 to 0.47. Random document subsampling: K tracks the remaining evidence (rho 0.55).
