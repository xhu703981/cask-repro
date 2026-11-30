# Paper-drafting handoff

Method name for the paper: **CASK** (Common-component Adjusted Support for K). Earlier names (K0, common-component K0) are internal only.

**Final formula (decided 2026-09-30):** `K = max(1, ceil(T^2 * S_T))` with `T = sqrt(b/(1-b))`. This replaces the size rescaling `S * 3037/N` (N_ref) used by every number currently in this package. The per-corpus multipliers are T^2 = 0.944 / 1.639 / 1.046 (AP / Podcast / ECT), versus the old 1.000 / 1.660 / 0.965. A free retrieval-F1 check gives nearly identical results (pooled F1 0.463 vs 0.462; AUC unchanged). The user will regenerate the numbers. The paper draft `paper_cask/main.tex` marks every affected number with `\upd{}`.

**b definition (decided 2026-09-30):** the rerun must use the mean over all passage pairs, `b = (||sum_i d_i||^2 - N) / (N (N - 1))`, with no document ids. It differs from the cross-document mean by at most 0.002 (all-pairs values: AP 0.486, Podcast 0.623, ECT 0.512; T^2 = 0.945 / 1.654 / 1.047). The paper text already states this definition.

This folder is the source-of-truth results package for drafting the paper. Do not recover numbers from older workspaces, legacy result folders, screenshots, or the previous PDF when a corresponding table is present here.

## Study identity

- Primary method: **common-component K0**.
- Research problem: estimate the retrieval/context budget K for each query. The method is independent of the downstream ranker.
- K0 estimates K from the original query–corpus dense-similarity distribution after removing the corpus-wide common component statistically; it does not use the abandoned residual top-3 operation.
- The estimator is not capped at 300. Report `K_estimated = max(1, ceil(...))`; the main evaluation executes `K_eval = min(K_estimated, 350)` because the shared candidate pool contains 350 passages.

## What belongs in the paper

### Primary experiment

Use the tables in directories `00` through `07`. This is the GTE-large-en-v1.5 dense retrieval plus BGE reranker experiment over 360 queries.

Key primary claims:

1. K0 separates local and global queries: pooled mean K 76.0 versus 155.9, AUC 0.817, stratified p=5.0e-5.
2. The result positively replicates with BGE-M3 and multilingual GTE embeddings.
3. Qwen3 is a negative calibration/sensitivity result: it preserves local/global ordering but produces severely under-scaled absolute K because of encoding/instruction asymmetry.
4. In the primary answer-quality experiment, K0 significantly outperforms Taguchi, TAA-k, Self-Route, and Fixed-10. It has no detected quality difference from Surprise, Fixed-100, or Fixed-300 after correction.
5. Against Surprise, primary K0 answer-quality win rate is 0.485 and K0 uses 30.2% fewer context tokens.
6. Against Self-Route, K0 is both significantly better and cheaper.

### Hybrid-search robustness experiment

Use `08_hybrid_no_reranker/`. This is a separate full rerun in which all eight methods share one GTE+BM25 ranking and no neural reranker. K estimation itself is unchanged.

The single locked ranker is weighted RRF:

`score(d) = 0.80 / (60 + dense_rank(d)) + 0.20 / (60 + BM25_rank(d))`.

The weight was selected on the pre-existing 60-query pilot and checked on a separate 300-query tranche. Held-out nDCG@K0 is 0.6403 versus 0.6278 for pure dense; paired difference +0.0125, 95% bootstrap CI [+0.0095, +0.0156], p<1e-4. The 0.80 dense weight is also the best point separately for AP News, Podcast, and earnings calls.

Hybrid answer-quality interpretation:

- K0 vs Surprise: 0.464 [0.431, 0.497], raw p=0.039, seven-way Holm p=0.078. Describe this as a small raw disadvantage that is not significant after family correction, not as proof of equality. K0 uses 29.8% fewer context tokens.
- K0 vs Self-Route: 0.569 [0.533, 0.606], Holm p=0.002; K0 uses 43.0% fewer tokens.
- K0 vs Fixed-100: 0.501 [0.469, 0.533], Holm p=0.932.
- K0 vs Fixed-300: 0.444 [0.411, 0.478], Holm p=0.0045. Fixed-300 is significantly better here but uses 2.55 times K0's context. Present this as the quality–cost boundary exposed by removing the reranker.

The complete hybrid run contains 2,880 generated answers, 360 Self-Route routing calls, 2,520 paired outcomes, and 5,040 directional judge calls. Recorded OpenRouter cost is $73.39.

## Required exclusions

- **Do not include matched-mean as a baseline.** It is an oracle-style budget constructed from K0 outputs and does not solve the budget-selection problem.
- **Do not include Jina.** Its embedding result was judged too weak to be informative.
- **Do not use AB-RAG or DynamicRAG.** They are legacy artifacts from an older project version.
- Do not present residual-K3 as the main method. K3 is abandoned because the top-3 choice is arbitrary and lacks K0's interpretation.
- Do not restore the obsolete `clip(..., 1, 300)` formula.

## Statistical language

- Answer-quality ties count as 0.5.
- Report 95% bootstrap confidence intervals.
- Use the Holm-adjusted p-value when making claims across the seven retained baselines.
- A nonsignificant adjusted p-value means that the experiment did not detect a difference; it is not an equivalence or non-inferiority test.
- Token results are paired by query. Positive savings mean K0 uses fewer tokens.

## File routing

- `KEY_RESULTS.md`: compact numerical overview.
- `00_key_tables/`: GTE K estimates and local/global separation.
- `01_embedding_robustness/`: positive replications and the Qwen3 limitation.
- `02_retrieval_metrics/`: annotated retrieval-cutoff analysis.
- `03_answer_quality/`: primary reranker-stack answer quality.
- `04_token_cost/`: primary paired token tests.
- `05_traffic_mixture/`: sensitivity to realistic local/global mixtures.
- `06_top350_correction/`: audit of the removed 300 cap.
- `07_per_query/`: primary per-query source tables.
- `08_hybrid_no_reranker/`: hybrid weight selection and complete robustness rerun.
- `09_judge_agreement/`: answer-judge agreement, gemini-2.5-flash vs gpt-4o vs gpt-4.1 (CASK, primary stack). The older residual-K3 spot-check in `results/SUMMARY_judge_spotcheck.md` is obsolete.
- `10_annotation_agreement/`: relevance-label agreement, gemini-2.5-flash vs gpt-4.1 on 36 full top-500 pools, plus the downstream F1 check.
- `FILE_INDEX.csv`: row counts, column counts, and schemas for tabular files.

The prior PDF may be used only for broad motivation and background structure. Its method description, pipeline, formula, and numerical results are superseded by this package.

