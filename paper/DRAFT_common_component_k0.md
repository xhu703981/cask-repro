# How Much Context Does a Query Need? Corpus-Calibrated Adaptive Retrieval from Similarity Geometry

**Results-first working draft**  
**Method:** common-component calibrated K0  
**Retrieval stack:** GTE dense retrieval -> BGE reranking -> adaptive cutoff  
**Evaluation date:** 2026-09-29

> This draft consolidates the current experiment record. It intentionally prioritizes complete methods, numbers, statistical tests, and limitations over conference formatting. It supersedes the residual-k3 method and the four-corpus/bge setup in the previous draft.

## Abstract

Retrieval-augmented generation systems typically use one retrieval depth for every query, even though narrow lookup questions and broad synthesis questions require different amounts of evidence. We study whether this budget can be estimated before generation from the geometry of dense query-corpus similarities. Our method computes a soft support count from standardized similarity gaps and calibrates its temperature using a corpus-level common-component statistic: the mean cosine similarity between chunks from different source documents. The resulting common-component K0 estimator uses no question labels, relevance judgments, or answer-quality feedback and preserves each corpus's original segmentation.

We evaluate the method on 360 questions across AP News, Podcast, and earnings-call transcripts. The estimated budget strongly separates local from global questions: global queries receive 79.9 more passages on average, with a macro AUC of 0.817 and a stratified permutation p-value below 0.0001. K-only replications with two additional strong, long-context, no-instruction encoders, BGE-M3 and GTE-multilingual-base, reproduce the separation in every corpus (macro AUCs 0.873 and 0.839; both stratified p=5e-5), with explicit tokenizer audits confirming zero truncation. Using complete LLM relevance labels for each query's current GTE top-500 pool, common-component K0 improves pooled retrieval F1 over Surprise by 0.044 (95% bootstrap CI [0.025, 0.063]), Self-Route by 0.064 [0.039, 0.089], Fixed-100 by 0.066 [0.050, 0.083], and Fixed-300 by 0.051 [0.028, 0.074]. In end-to-end generation, it significantly outperforms Taguchi, TAA-k, Self-Route, and Fixed-10. Its answer quality is statistically indistinguishable from Surprise and Fixed-300 while using 30.2% and 60.2% fewer retrieved-context tokens, respectively; both savings are significant under paired bootstrap intervals and Wilcoxon tests. Stratified resampling with local-query shares of 20%, 50%, and 80% shows that the quality-cost conclusion against Fixed-300 remains stable while token savings grow from 52.2% to 68.3%. These results support similarity geometry as a practical signal for allocating retrieval budget, while also showing that adaptive allocation is not uniformly better than a fixed budget under every traffic mix.

## 1. Introduction

A RAG system must decide not only *what* to retrieve but also *how much* to retrieve. A small fixed K is inexpensive and can be sufficient for a narrow question, but it truncates evidence for broad synthesis questions. A large fixed K protects recall but spends tokens on irrelevant or redundant context and may introduce distraction. The correct operating point therefore depends on the query.

Existing adaptive approaches commonly use a local feature of the ranked list, an LLM router, an iterative generation loop, or supervised query-complexity labels. These strategies can add inference calls, training data, or sensitivity to unstable score gaps. We instead ask whether the full query-corpus similarity distribution already contains a usable estimate of context demand.

The empirical challenge is that cosine distributions are not directly comparable across corpora. Podcast chunks, for example, share more background language and have a substantially higher mean between-document cosine than AP News. A fixed temperature therefore compresses the effective support on some corpora and expands it on others. We address this with a corpus-level common-component calibration computed once from document embeddings.

The paper makes four claims:

1. **Scope signal.** Common-component calibrated support distinguishes global from local questions without observing scope labels.
2. **Retrieval cutoff quality.** The resulting K improves the precision-recall balance of the shared ranked list relative to fixed and adaptive baselines.
3. **End-to-end utility.** The estimator is competitive with expensive baselines in answer quality while using substantially fewer retrieved-context tokens.
4. **Traffic-mix robustness.** These conclusions can be evaluated under realistic local/global mixtures rather than relying on the benchmark's balanced 1:1 design.

## 2. Method

### 2.1 Query-level soft support

Let the normalized corpus embeddings be \(D=\{d_i\}_{i=1}^N\), and let \(q\) be a normalized query embedding. The dense cosine score for chunk \(i\) is

\[
s_i = q^\top d_i.
\]

For a query, define the standardized distance from the best match as

\[
z_i = \frac{s_{\max}-s_i}{\operatorname{sd}(s)}.
\]

The temperature-adjusted effective support is

\[
S_T(q) = \sum_{i=1}^{N}\exp\left(-\frac{z_i}{T_c}\right).
\]

Each chunk contributes a soft vote in \((0,1]\). Chunks close to the best match contribute strongly, whereas chunks far below it contribute little. A sharp distribution therefore produces a small support, while a diffuse distribution produces a large support.

### 2.2 Common-component calibration

Let \(\mu_c\) be the exact mean cosine similarity over pairs of chunks belonging to *different* source documents in corpus \(c\). We use

\[
T_c = \sqrt{\frac{\mu_c}{1-\mu_c}}.
\]

This form has a simple geometric interpretation. If normalized embeddings contain a shared corpus direction with squared amplitude \(\mu_c\), then the common amplitude is approximately \(\sqrt{\mu_c}\), the document-specific amplitude is approximately \(\sqrt{1-\mu_c}\), and their ratio is \(\sqrt{\mu_c/(1-\mu_c)}\). A corpus with a stronger shared component receives a larger temperature, causing standardized gaps to decay more slowly in the exponential and thereby expanding the effective support. The statistic is computed once per corpus from document embeddings and does not use query labels, relevance labels, answer judgments, or a development set.

The measured corpus statistics are:

| Corpus | Chunks | Source documents | Mean chunks/document | Between-document cosine \(\mu_c\) | Temperature \(T_c\) |
|---|---:|---:|---:|---:|---:|
| AP News | 3,037 | 1,397 | 2.17 | 0.4857 | 0.9719 |
| Podcast | 1,829 | 60 | 30.48 | 0.6211 | 1.2802 |
| Earnings calls | 3,148 | 480 | 6.56 | 0.5112 | 1.0227 |

### 2.3 Budget construction

Because corpus sizes differ, we normalize support to the AP News reference size \(N_{\mathrm{ref}}=3037\):

\[
\widehat K(q)=\max\left(1,\left\lceil S_{T_c}(q)\frac{N_{\mathrm{ref}}}{N_c}\right\rceil\right).
\]

We refer to this estimator as **common-component K0**. The estimator itself has no fixed maximum-K parameter.

In the present evaluation, all methods share a reranked candidate pool of size 350, so the executed budget is `K_eval(q) = min(K_hat(q), 350)`. The value 350 is therefore an evaluation-pipeline constraint, not part of the estimator. The name K0 distinguishes the method from the abandoned residual-K3 variant: K0 operates directly on the original query-corpus similarities and introduces no arbitrary top-k residualization step. The corpus's original passage boundaries are always preserved. The method changes only the cutoff applied after reranking; it never re-splits or re-embeds documents at query time.

### 2.4 Retrieval and generation pipeline

For all methods, GTE-large-en-v1.5 retrieves a dense top-350 candidate set. BAAI/bge-reranker-v2-m3 reorders this shared pool, and each method selects a prefix of length K. Consequently, the primary method and baselines differ in budget selection, not in candidate retrieval or reranking.

The fixed baselines use K in {10, 100, 300}. Dynamic baselines are Taguchi Adaptive-k, TAA-k, Surprise, and Self-Route. Self-Route chooses between 10 and 300 and requires an additional routing call.

## 3. Experimental Setup

### 3.1 Corpora and questions

We use three corpora:

- **AP News**, a large collection of news passages from many source articles;
- **Podcast**, a smaller set of long podcast transcripts with substantial shared conversational language;
- **Earnings-call QA**, a collection of corporate earnings-call transcript passages.

Each corpus contains 120 AutoQ questions: 30 each for data/local, activity/local, data/global, and activity/global. The complete experiment therefore contains 360 questions, evenly divided between local and global scope. Scope labels are used only for evaluation and mixture analysis; they are not inputs to common-component K0.

### 3.2 Answer generation and judging

Answers are generated with `google/gemini-2.5-flash` through OpenRouter at temperature zero using a shared prompt. Pairwise answer quality is judged in both A/B orders with the same model family and a common rubric covering comprehensiveness, diversity, empowerment, and relevance. The two orders are reconciled into adaptive win, baseline win, or tie. We score these outcomes as 1, 0, and 0.5, respectively. A mean score above 0.5 favors common-component K0.

For answer quality, we report paired bootstrap 95% confidence intervals and a two-sided bootstrap test against 0.5. The tables also retain win/loss/tie counts because the judge produces many ties. Holm correction controls family-wise error across the seven baselines within each reported group.

### 3.3 Retrieved-context tokens

Token cost is the sum of the stored token counts for the passages placed into the answer context. Comparisons are paired by query. For Self-Route, its routing-call prompt and completion tokens are added to its answer-context tokens. We report the paired mean token difference, a 20,000-replicate bootstrap confidence interval, and a two-sided Wilcoxon signed-rank test on nonzero paired differences. Positive savings mean common-component K0 is cheaper. Wilcoxon p-values receive Holm correction across the seven baselines within each group.

### 3.4 Retrieval relevance evaluation

Every query has complete four-level LLM relevance judgments for its current GTE dense top-500 pool, producing 180,000 labels. Grades 2 and 3 are treated as relevant. The exact 350-candidate reranking pool used for answer generation is contained in the annotated top-500. We compute precision, recall relative to relevant passages in the annotated pool, F1, and nDCG at the selected cutoff. Paired F1 differences use 20,000-replicate query bootstrap intervals and two-sided sign-flip permutation tests, with Holm correction across the seven baselines within each corpus or pooled group.

These are pool-based LLM relevance judgments, not human qrels. Since all methods share a ranking and differ mainly in K, this experiment evaluates cutoff quality rather than the retriever itself.

### 3.5 Local/global mixture sensitivity

The benchmark is balanced 1:1, but deployed traffic need not be. We simulate local-query shares \(\pi_{\mathrm{local}}\in\{0.2,0.5,0.8\}\). Each bootstrap draw preserves 120 questions per corpus and equal corpus weight, while sampling local and global questions with replacement within each corpus according to the target mixture. Thus, the analysis changes scope prevalence without allowing corpus composition to confound it. We report answer-quality win rate and relative context-token savings over 20,000 draws.

## 4. Results

### 4.1 Common-component K0 separates local and global questions

The method assigns substantially larger budgets to global questions in every corpus.

| Group | Mean K local | Mean K global | Global-local difference [95% CI] | AUC | Cliff's delta | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Pooled macro | 76.0 | 155.9 | +79.9 [+64.8, +94.8] | 0.817 | 0.634 | 5.0e-5* |
| AP News | 54.0 | 149.0 | +95.1 [+67.2, +122.7] | 0.824 | 0.649 | 1.9e-9 |
| Earnings calls | 48.4 | 136.3 | +88.0 [+72.0, +104.3] | 0.935 | 0.869 | 6.6e-16 |
| Podcast | 125.7 | 182.4 | +56.7 [+26.4, +87.6] | 0.692 | 0.384 | 3.4e-4 |

*The pooled value is the stratified permutation p-value and is not part of the three-corpus Holm family. The AUC has a direct interpretation: for two randomly selected questions from the same corpus, one global and one local, common-component K0 assigns the global question a larger K with probability 0.817 on average. Podcast remains the weakest corpus, but its separation is now positive and statistically significant rather than disappearing under the uncalibrated estimator.

The finer query-type means are:

| Corpus | Data/local | Activity/local | Data/global | Activity/global |
|---|---:|---:|---:|---:|
| AP News | 50.3 | 57.6 | 163.6 | 134.4 |
| Earnings calls | 41.5 | 55.2 | 132.1 | 140.6 |
| Podcast | 82.1 | 169.4 | 163.0 | 201.8 |

Podcast activity/local questions still receive large budgets. This is consistent with their multi-source-like content despite the nominal local label and cautions against treating the taxonomy as ground-truth context demand.

#### 4.1.1 Embedding-model robustness

We repeated only the K-selection experiment with two additional strong, long-context, no-instruction encoders: BGE-M3 and GTE-multilingual-base (mGTE). Together with the primary GTE-large-en-v1.5 encoder, these form the pre-generation robustness set. The corpus chunks and 360 questions were unchanged. GTE and BGE-M3 produce 1,024-dimensional embeddings; mGTE produces 768-dimensional embeddings. BGE-M3 and mGTE both support 8,192 tokens. Before encoding, every input was tokenized without truncation and checked against the corresponding model limit; no document or query exceeded it.

| Model | Mean K | Mean K at T=1 | Mean local K | Mean global K | Macro AUC |
|---|---:|---:|---:|---:|---:|
| GTE-large-en-v1.5 | 116.0 | 93.4 | 76.0 | 155.9 | 0.817 |
| BGE-M3 | 141.6 | 113.7 | 85.9 | 197.4 | 0.873 |
| GTE-multilingual-base | 176.5 | 91.7 | 123.2 | 229.8 | 0.839 |

All three primary models assign substantially larger K to global questions. Pairwise per-query K rank correlations are 0.716 between GTE and BGE-M3, 0.798 between GTE and mGTE, and 0.845 between BGE-M3 and mGTE. Thus, the conclusion is consistent in both group separation and query ordering despite changes in model family, training, and embedding dimension.

| Model/group | Mean K local | Mean K global | Global-local difference [95% CI] | AUC | Holm p |
|---|---:|---:|---:|---:|---:|
| BGE-M3 pooled macro | 85.9 | 197.4 | +111.4 [+96.8, +126.5] | 0.873 | 5.0e-5* |
| BGE-M3 AP News | 25.8 | 120.2 | +94.4 [+76.0, +113.4] | 0.920 | 4.2e-15 |
| BGE-M3 Podcast | 147.3 | 240.3 | +93.1 [+60.5, +125.1] | 0.755 | 1.5e-6 |
| BGE-M3 Earnings calls | 84.7 | 231.6 | +146.9 [+122.8, +170.5] | 0.943 | 1.7e-16 |
| mGTE pooled macro | 123.2 | 229.8 | +106.6 [+90.7, +122.4] | 0.839 | 5.0e-5* |
| mGTE AP News | 45.2 | 164.2 | +119.0 [+92.8, +144.9] | 0.892 | 2.7e-13 |
| mGTE Podcast | 221.6 | 286.5 | +64.9 [+31.9, +98.0] | 0.677 | 7.2e-4 |
| mGTE Earnings calls | 102.7 | 238.7 | +136.0 [+114.6, +156.8] | 0.948 | 6.8e-17 |

*Pooled values are stratified permutation p-values and are not part of the three-corpus Holm family. For both replication models, all three corpus tests remain significant after Holm correction. Podcast remains the hardest corpus, but its global K is significantly larger than local K under all three primary encoders.

Qwen3 provides a negative sensitivity result rather than entering the primary three-model consistency claim:

| Supplementary model | Encoding asymmetry | Mean K | Mean local/global K | Macro AUC | Interpretation |
|---|---|---:|---:|---:|---|
| Qwen3-Embedding-0.6B | Query instruction only | 23.5 | 14.5 / 32.5 | 0.782 | Under-scaled but preserves ordering |

Qwen3 has much lower between-document cosine (0.267--0.325) and analytic temperatures of 0.604--0.693; holding temperature at one raises its mean K from 23.5 to 71.6. Its query-only retrieval instruction also makes query and document encoding asymmetric. Despite the under-scaled budgets, global K remains 18.0 larger than local K on average (95% CI [+14.0, +22.0], stratified p=5.0e-5), and all three corpus tests remain significant after Holm correction (largest adjusted p=5.6e-5 for Podcast). The negative result therefore concerns absolute calibration, not loss of ordering. The exact K scale should not be transferred to an instruction-based embedding model without recalibration.

### 4.2 Retrieval-side cutoff quality

The pooled macro-average F1 of common-component K0 is 0.462, compared with 0.418 for Surprise, 0.398 for Self-Route, 0.396 for Fixed-100, and 0.411 for Fixed-300. Its mean executed K is 116, compared with 167 for Surprise and 300 for Fixed-300.

Paired per-query F1 differences are:

| Baseline | Common-component minus baseline F1 | 95% bootstrap CI | Holm p |
|---|---:|---:|---:|
| Surprise | +0.044 | [+0.025, +0.063] | 3.5e-4 |
| Taguchi | +0.284 | [+0.259, +0.308] | 3.5e-4 |
| TAA-k | +0.194 | [+0.171, +0.216] | 3.5e-4 |
| Self-Route | +0.064 | [+0.039, +0.089] | 3.5e-4 |
| Fixed-10 | +0.276 | [+0.252, +0.300] | 3.5e-4 |
| Fixed-100 | +0.066 | [+0.050, +0.083] | 3.5e-4 |
| Fixed-300 | +0.051 | [+0.028, +0.074] | 3.5e-4 |

The pooled advantage is significant against every baseline. The corpus-level pattern is more informative:

- **AP News:** common-component K0 significantly improves F1 over every dynamic and fixed baseline. Against Surprise the gain is +0.119 [0.081, 0.158], and against Fixed-300 it is +0.174 [0.128, 0.221].
- **Podcast:** it significantly beats Surprise (+0.033 [0.010, 0.056]), Self-Route (+0.091 [0.056, 0.127]), and Fixed-100 (+0.060 [0.038, 0.083]). It is effectively tied with Fixed-300 (+0.003 [-0.024, 0.030]) while using approximately half as many passages.
- **Earnings calls:** it significantly beats the small-budget methods Taguchi, TAA-k, and Fixed-10. It is statistically tied with Surprise, Self-Route, Fixed-100, and Fixed-300; Fixed-300 is numerically higher by 0.025, but the confidence interval [-0.060, 0.009] for the method-minus-baseline difference crosses zero.

The nDCG results should not be overstated. Large-K methods can achieve higher nDCG at their own cutoff on some corpora. The central retrieval claim is instead that common-component K0 produces a better precision-recall cutoff, measured by F1, at a substantially smaller budget than the deepest baselines.

### 4.3 End-to-end answer quality and token significance

The complete pooled comparison is:

| Baseline | AQ win rate [95% CI] | AQ Holm p | W/L/T | Method/base mean K | Method/base context tokens | Relative token savings | Token Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Taguchi | 0.819 [0.792, 0.847] | 7.0e-4 | 243/13/104 | 116/13 | 68,045/7,472 | -810.6% | 2.1e-53 |
| TAA-k | 0.665 [0.632, 0.697] | 7.0e-4 | 152/33/175 | 116/31 | 68,045/18,368 | -270.4% | 8.9e-47 |
| Surprise | 0.485 [0.453, 0.517] | 0.348 | 63/74/223 | 116/167 | 68,045/97,513 | +30.2% | 4.7e-18 |
| Self-Route | 0.610 [0.576, 0.643] | 7.0e-4 | 126/47/187 | 116/199 | 68,045/120,269* | +43.4% | 7.5e-23 |
| Fixed-10 | 0.808 [0.778, 0.836] | 7.0e-4 | 238/16/106 | 116/10 | 68,045/5,899 | -1053.6% | 7.9e-59 |
| Fixed-100 | 0.533 [0.500, 0.565] | 0.155 | 85/61/214 | 116/100 | 68,045/58,589 | -16.1% | 0.066 |
| Fixed-300 | 0.526 [0.494, 0.560] | 0.267 | 86/67/207 | 116/300 | 68,045/171,069 | +60.2% | 1.1e-58 |

Note: Self-Route tokens include its routing call.

The paired bootstrap interval for the mean token saving is [+23,179, +35,737] against Surprise, [+43,748, +60,450] against Self-Route, and [+97,929, +108,045] against Fixed-300. All exclude zero.

Against Fixed-100, the mean token difference bootstrap interval indicates that common-component K0 uses 4,389 to 14,750 additional tokens, but the Wilcoxon test gives p=0.066. This difference arises because the paired distribution is highly heterogeneous: global queries use much more context while many local queries use less. We therefore report both tests and describe the Fixed-100 cost difference as distribution-sensitive rather than unambiguously significant.

The answer-quality interpretation is a Pareto result, not universal dominance:

- Common-component K0 is **better in answer quality** than Taguchi, TAA-k, and Fixed-10, but it pays for more context.
- It is **better than Self-Route while also cheaper**, even after including routing overhead.
- It is **quality-equivalent to Surprise with 30% fewer tokens**.
- It is **quality-equivalent to Fixed-300 with 60% fewer tokens**.

Per-corpus answer quality against selected baselines reveals where the pooled result comes from:

| Baseline | AP News WR | Podcast WR | Earnings-call WR |
|---|---:|---:|---:|
| Surprise | 0.475 | 0.517 | 0.463 |
| Self-Route | 0.567 | 0.700 | 0.563 |
| Fixed-100 | 0.492 | **0.596** | 0.513 |
| Fixed-300 | 0.479 | **0.592** | 0.508 |

Podcast significantly favors common-component K0 over Fixed-100 (95% CI [0.542, 0.646]) and Fixed-300 ([0.533, 0.650]). AP News and earnings calls are largely ties in end-to-end answer quality despite the stronger AP retrieval-side F1 gains. This gap suggests answer-quality saturation, judge insensitivity, or redundancy in the context: better cutoff F1 need not translate linearly into a preference between final answers.

### 4.4 Sensitivity to realistic local/global mixtures

The balanced benchmark is only one deployment scenario. The table below reports pooled, corpus-stratified resampling under three local-query proportions.

| Baseline | Local share | AQ WR [95% CI] | AQ Holm p | Relative token savings [95% CI] |
|---|---:|---:|---:|---:|
| Surprise | 20% | 0.501 [0.468, 0.533] | 1.000 | +16.7% [+10.9%, +22.3%] |
| Surprise | 50% | 0.485 [0.453, 0.517] | 0.810 | +30.2% [+24.9%, +35.3%] |
| Surprise | 80% | 0.469 [0.439, 0.500] | 0.387 | +43.9% [+39.2%, +48.4%] |
| Self-Route | 20% | 0.612 [0.579, 0.646] | 0.002 | +35.9% [+31.3%, +40.3%] |
| Self-Route | 50% | 0.610 [0.576, 0.643] | 0.002 | +43.4% [+38.8%, +47.8%] |
| Self-Route | 80% | 0.607 [0.574, 0.640] | 0.002 | +51.8% [+47.4%, +56.0%] |
| Fixed-100 | 20% | 0.540 [0.507, 0.572] | 0.158 | -39.2% [-47.0%, -31.5%] |
| Fixed-100 | 50% | 0.533 [0.501, 0.565] | 0.385 | -16.1% [-23.5%, -9.0%] |
| Fixed-100 | 80% | 0.527 [0.494, 0.558] | 0.552 | +7.1% [+0.3%, +13.7%] |
| Fixed-300 | 20% | 0.519 [0.486, 0.551] | 0.810 | +52.2% [+49.5%, +54.8%] |
| Fixed-300 | 50% | 0.526 [0.493, 0.560] | 0.552 | +60.2% [+57.7%, +62.7%] |
| Fixed-300 | 80% | 0.534 [0.500, 0.568] | 0.387 | +68.3% [+65.9%, +70.5%] |

Three conclusions follow.

First, the comparison with Fixed-300 is stable. Answer-quality intervals include parity at every mixture, while significant token savings rise from 52% when only 20% of traffic is local to 68% when 80% is local. This is the cleanest deployment claim.

Second, the method's advantage over Self-Route is also stable: its win rate remains around 0.61 and its token advantage grows as local traffic increases.

Third, Fixed-100 reveals an allocation boundary. When global questions dominate, common-component K0 spends more than Fixed-100 and has a small numerical quality advantage, but that advantage does not survive Holm correction. As local traffic increases, the adaptive method becomes cheaper while the quality difference narrows. The practical value of common-component K0 is strongest when query scope varies and a deep safety budget would otherwise be used.

## 5. Discussion

### 5.1 Why the common component matters

The original uncalibrated support estimator underestimated Podcast depth because its different documents have unusually high average cosine similarity. The similarity distribution is flat not only because a query may require many sources but also because the corpus shares a large background component. The common-component temperature uses a one-time corpus statistic to distinguish these effects. It increases Podcast's mean K and restores a significant, though weaker, local/global separation without changing document segmentation.

This is preferable to re-splitting Podcast at reranking time. Re-splitting would change the retrieval unit, require new embeddings, and make the method incomparable across corpora. Common-component calibration respects the corpus construction and modifies only how similarity geometry is converted into a budget.

### 5.2 Retrieval metrics and answer quality measure different layers

Retrieval F1 asks whether the selected prefix balances relevant and irrelevant passages within an annotated pool. Pairwise answer quality asks whether a generator can turn that context into a preferable response. The former strongly favors common-component K0 over every baseline; the latter often saturates into ties once enough evidence is available. Both results are useful. Retrieval metrics demonstrate that the cutoff is structurally better, while end-to-end results show that the method preserves final quality while reducing context cost.

### 5.3 What the current evidence supports

The strongest defensible claim is:

> Common-component calibration yields a label-free per-query retrieval budget that separates local from global context demand, improves cutoff F1, and preserves answer quality relative to deep or high-cost baselines while substantially reducing retrieved-context tokens.

The results do **not** support claiming that the method is always more accurate and always cheaper than every baseline. Very small fixed K methods are cheaper but lose quality, while a large fixed K spends unnecessary context on narrow questions. Neither supplies the unknown per-query budget that the method is designed to estimate. The contribution is an interpretable, pre-generation allocation signal and a favorable quality-cost tradeoff across heterogeneous queries.

## 6. Limitations

1. **LLM judgments.** Both passage relevance and answer preference are based on LLM judgments rather than human labels. Bidirectional judging reduces position bias but does not eliminate model-specific preferences.
2. **Pool-relative recall.** Retrieval recall is defined within the annotated GTE top-500, so relevant evidence outside this pool is unobserved.
3. **Shared ranking.** The IR study isolates K selection. It does not claim that the GTE+BGE ranking is globally optimal.
4. **Three corpora.** The current mainline excludes the older ArXiv and Stack Exchange experiments because they used a different embedding/pipeline. More corpora are needed to test transfer.
5. **Traffic assumptions.** Mixture analysis changes the local/global ratio while keeping equal corpus weight. Real applications may have different corpus prevalence and query distributions.
6. **Embedding-dependent scale.** The three primary no-instruction encoders reproduce strong local/global separation, but their executed mean K still ranges from 116 to 176 under the shared top-350 evaluation pool. Supplementary Qwen3 produces substantially smaller K under asymmetric instruction-based encoding. The current evidence supports transfer of the signal, not a claim that the same numeric budget is calibrated across all embedding models.
7. **Token definition.** The main token measure is retrieved-context tokens, not full provider billing tokens. Self-Route is the exception for which routing tokens are explicitly added. Generation-output length and system-prompt overhead should be reported separately if the paper makes a monetary-cost claim.
8. **High variance within types.** Local/global labels are coarse. Podcast activity/local questions often behave like broad synthesis questions, illustrating that the method should estimate evidence demand rather than merely reproduce taxonomy labels.

## 7. Conclusion

Common-component K0 turns the query-corpus cosine distribution into a corpus-calibrated retrieval budget. The calibration is computed once from between-document similarity, requires no QA supervision, preserves original passage boundaries, and has an interpretable geometric motivation. Across 360 questions, it strongly separates local and global demand, improves retrieval cutoff F1 over all tested baselines, and matches the answer quality of Surprise and Fixed-300 with significantly fewer context tokens. Its quality-cost behavior remains stable when the local/global traffic ratio is varied substantially. The method therefore offers a simple and empirically supported alternative to a universal fixed K or an additional LLM routing call.

## Appendix A. Statistical decision rules

- **Scope separation:** independent bootstrap confidence interval for global-minus-local mean K; Mann-Whitney U per corpus; within-corpus stratified permutation test for the pooled macro difference; AUC and Cliff's delta as effect sizes; Holm correction across the three corpus tests.
- **IR metrics:** paired query bootstrap confidence interval and two-sided sign-flip permutation test for common-component-minus-baseline F1; Holm correction across seven baselines within group.
- **Answer quality:** ties score 0.5; paired bootstrap confidence interval for mean win score; two-sided bootstrap test against 0.5; Holm correction across seven baselines within group.
- **Tokens:** paired bootstrap confidence interval for mean baseline-minus-method token count; two-sided Wilcoxon signed-rank test on nonzero paired differences; Holm correction across seven baselines within group.
- **Mixtures:** 20,000 stratified bootstrap draws, preserving equal corpus weight and changing local/global prevalence within corpus; Holm correction across all tested baseline-mixture answer-quality comparisons within group.

## Appendix B. Reproducibility map

- Method budgets: `results/gte_mainline/full_common_component_vs_surprise/budgets.csv`
- Dynamic answer-quality comparisons: `results/gte_mainline/common_component_dynamic_baselines/`
- Fixed answer-quality comparisons: `results/gte_mainline/common_component_fixed_baselines/`
- Complete top-500 IR evaluation: `results/gte_mainline/relevance_annotations/full_top500_evaluation/`
- Added significance and mixture analysis: `results/gte_mainline/paper_analysis/`
- Qwen3 K-only robustness test: `results/embedding_swap_qwen3-embedding-0.6b/common_component_k_significance/`
- BGE-M3 K-only robustness test: `results/embedding_swap_bge-m3/common_component_k_significance/`
- mGTE K-only robustness test: `results/embedding_swap_gte-multilingual-base/common_component_k_significance/`
- Cross-model K summary: `results/embedding_model_robustness/`
- Analysis script: `scripts/paper_significance_and_mixture.py`
- Embedding robustness script: `scripts/embedding_common_component_k_significance.py`

## References to retain and update

- Asai et al. (2024), Self-RAG.
- Edge et al. (2024), GraphRAG/local-to-global query-focused summarization.
- Jeong et al. (2024), Adaptive-RAG.
- Lewis et al. (2020), Retrieval-Augmented Generation.
- Li et al. (2024), Self-Route / retrieval versus long context.
- Microsoft Research (2025), BenchmarkQED.
- Taguchi et al. (2025), Adaptive-k.
- Song et al. (2026), Tail-aware adaptive-k.
- Xiao et al. (2024), BGE/C-Pack resources.
