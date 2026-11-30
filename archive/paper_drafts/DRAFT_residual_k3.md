# Residual-k3: Adaptive Retrieval Depth via Soft Support after Top-3 Residualization

**Archival draft** (results locked before next answer-generation experiments)  
**Author:** Xinrui Hu  
**Date:** 2026-09-24 (America/New_York)  
**Workspace:** `residual_k3_workspace` (ungated residual-k3 mainline)

---

## Abstract

Fixed retrieval depth \(K\) forces a bad tradeoff in RAG: shallow budgets under-serve global questions; deep budgets waste tokens on local questions. We propose **residual-k3**, a query-adaptive depth estimator that (i) measures soft support of dense cosine scores, (ii) QR-removes the span of the dense top-3 documents from the corpus embedding matrix, and (iii) re-estimates soft support on the residualized corpus, clipping \(\lceil K_3\rceil\) to \([1,300]\). Contexts are a **bge-reranker-v2-m3** reorder of the dense top-350, truncated to the chosen \(K\). On AP News, Podcast, and ECT-QA (AutoQ queries; OpenRouter `google/gemini-2.5-flash`; pairwise judge **v2**, no Prefer-TIE), the primary claim is **non-inferior answer quality with fewer tokens** versus a deep fixed budget—not beating every fixed-\(K\) winrate. Residual-k3 is superior to fixed-10 on all three corpora and superior (AP) or non-inferior (ECT) to fixed-300 with large token savings (~66% / ~53%); Podcast systematically under-budgets (mean \(K\approx69\)) and fails non-inferiority vs fixed-100/300 while still beating matched-mean fixed-\(K=69\). Matched-budget and mixture (\(\pi_{\mathrm{local}}\in\{0.2,0.5,0.8\}\)) analyses support allocation value beyond knowing the corpus mean a priori.

**中文摘要（可选）:** 固定检索深度 \(K\) 在局部与全局问题上被迫折中。本文提出 residual-k3：在稠密检索得分上计算 soft-support，QR 去除 top-3 文档张成空间后在残差语料上再估 support，并将 \(K=\mathrm{clip}(\lceil K_3\rceil,1,300)\)。上下文为 dense top-350 经 bge-reranker-v2-m3 重排后取 top-\(K\)。在 AP News / Podcast / ECT-QA 上，以非劣质量 + 显著省 token（相对 fixed-300）为主要目标。AP 与 ECT 对 fixed-300 达到优越或非劣并大幅省 token；Podcast 平均 \(K\approx69\) 系统性欠预算，对 fixed-100/300 未达非劣，但对 matched-mean 显著优越。gate30 与 MultiHop 主线已搁置。

---

## 1. Motivation

Retrieval-augmented generation (RAG) typically feeds a fixed top-\(K\) of retrieved chunks to the LLM. That single hyperparameter encodes a hard tradeoff:

- **Local** questions (narrow fact, entity, or metric) often need only a handful of highly relevant passages; large \(K\) adds noise and cost.
- **Global** / synthesis questions need broad coverage; small \(K\) truncates evidence and hurts answer quality.

A single operating point (e.g. fixed-10 vs fixed-300) therefore cannot be optimal for mixed traffic. The goal of this work is **not** to beat every fixed-\(K\) baseline on average winrate (wr). The pre-specified success criterion is:

> **Non-inferior answer quality** (bootstrap 95% CI lower bound on wr \(> 0.45\), with TIE scored as 0.5) **plus significant token savings**, especially versus a deep fixed budget (fixed-300), **stratified by local/global** where available.

Adaptive depth should also remain robust when the local/global mix is unknown (mixture evaluation).

---

## 2. Method: residual-k3

### 2.1 Soft support

Let \(D\in\mathbb{R}^{N\times d}\) be \(\ell_2\)-normalized document (chunk) embeddings and \(q\in\mathbb{R}^{d}\) a normalized query. Dense scores \(c = Dq\). Define soft support (effective support size of the softmax temperature set by score std):

\[
\mathrm{support}(c) = \sum_i \exp\bigl((c_i - \max(c)) / \mathrm{std}(c)\bigr)
\]

(with \(\mathrm{support}=1\) if \(\mathrm{std}(c)\le 10^{-10}\)). Ungated soft support on the raw corpus is \(K_0 = \mathrm{clip}(\lceil\mathrm{support}(c)\rceil, 1, 300)\).

### 2.2 Residual after QR-removing dense top-3

Let \(\mathrm{order}\) be the descending-score permutation of documents. With \(k^*=3\):

1. Form basis \(B = D[\mathrm{order}_{:k^*}]^\top\) and thin QR: \(Q_b R = B\).
2. Project out that span: \(D' = \mathrm{normalize}\bigl(D - (D Q_b) Q_b^\top\bigr)\).
3. Residual soft support: \(k_{\mathrm{sup}}^{(3)} = \mathrm{support}(D' q)\).
4. **Budget:** \(K_3 = \mathrm{clip}(\lceil k_{\mathrm{sup}}^{(3)}\rceil, 1, 300)\).

This is the **ungated residual-k3** mainline (no gate that lifts tiny \(K_0\)). Implementation: `scripts/compute_residual_k3_new.py` (`residual_ksup`, `support`, `budget`).

### 2.3 Context packing

For generation, take the dense top-350 chunks, reorder with **bge-reranker-v2-m3**, then feed the top-\(K_3\) reranked chunks to the answer model. Fixed-\(K\) baselines use the **same** reranker ordering truncated to 10 / 100 / 300 (or matched-mean \(K\)).

### 2.4 Complexity

K-selection is \(O(N d\, k^*)\) with \(k^*=3\), i.e. same order as one dense pass. End-to-end cost is dominated by the reranker and the LLM.

---

## 3. Experimental setup

| Item | Setting |
|------|---------|
| Corpora | **AP News**, **Podcast**, **ECT-QA** (MultiHop-RAG shelved; see §6) |
| Queries | AutoQ packs: `data_local`, `activity_local`, `data_global`, `activity_global` (~30 each → 120/corpus; Podcast AQ judgments \(n=119\)) |
| Stratification | **local** vs **global** from qtype |
| Answer model (AQ) | OpenRouter **`google/gemini-2.5-flash`** |
| Judge | Pairwise **v2** (no Prefer-TIE default); criteria: comprehensiveness, diversity, empowerment, relevance; overall wr with TIE=0.5 |
| Adaptive method | `residual_k3_rr` (ungated) |
| Fixed baselines | `fixed_10_rr`, `fixed_100_rr`, `fixed_300_rr` |
| Matched-mean | \(K=\mathrm{round}(\mathrm{mean}\,K_3)\) on AQ set: **AP=100**, **Podcast=69**, **ECT=141** (same rerank order) |
| Significance | Bootstrap \(B=5000\) on wr; non-inf if CI lo \(>0.45\); superiority if CI lo \(>0.5\); sign test on decisive pairs; token diffs Wilcoxon on nonzero paired savings |
| Mixture | \(\pi_{\mathrm{local}}\in\{0.2,0.5,0.8\}\), bootstrap \(B=2000\), sample with replacement within scope |

**Not in mainline:** gate30 (`K0<30` lift), Prefer-TIE judge v1 as primary, `max(K_0,K_3)`, older IR ksup batteries.

Mean residual budgets on the full K-table (`k_budgets/per_query_k3.csv` / `by_scope_k3.csv`):

| Corpus | scope | \(n\) | mean \(K_3\) | median | mean \(k_{\mathrm{sup}}^{(0)}\) |
|--------|-------|------|--------------|--------|--------------------------------|
| ap_news | local | 60 | 80.52 | 61.5 | 40.51 |
| ap_news | global | 60 | 118.92 | 115.5 | 172.97 |
| podcast | local | 60 | 69.42 | 65.0 | 67.90 |
| podcast | global | 60 | 68.78 | 67.0 | 118.97 |
| ect_qa | local | 60 | 110.45 | 94.5 | 59.72 |
| ect_qa | global | 60 | 171.12 | 161.0 | 168.71 |

AP and ECT show clear local≪global depth; Podcast has **weak / inverted** local–global gap (see §6).

---

## 4. Results

All winrates use TIE=0.5. Numbers copied from `SUMMARY_*_v2.md` and significance / matched / mixture summaries (judge v2).

### 4.1 Overall winrate vs fixed-10 / 100 / 300 + mean \(K\) / tokens

#### Tokens / mean \(K\) (AQ sets)

| Corpus | method | \(n\) | mean \(K\) | mean context tokens |
|--------|--------|------|------------|---------------------|
| ap_news | fixed_10_rr | 120 | 10.0 | 5586 |
| ap_news | fixed_100_rr | 120 | 100.0 | 55592 |
| ap_news | fixed_300_rr | 120 | 300.0 | 165059 |
| ap_news | residual_k3_rr | 120 | 99.72 | 55919 |
| podcast | fixed_10_rr | 119 | 10.0 | 6186 |
| podcast | fixed_100_rr | 119 | 100.0 | 61791 |
| podcast | fixed_300_rr | 119 | 300.0 | 185006 |
| podcast | residual_k3_rr | 119 | 68.88 | 42554 |
| ect_qa | fixed_10_rr | 120 | 10.0 | 5920 |
| ect_qa | fixed_100_rr | 120 | 100.0 | 58995 |
| ect_qa | fixed_300_rr | 120 | 300.0 | 175756 |
| ect_qa | residual_k3_rr | 120 | 140.78 | 82972 |

*(AP/Podcast fixed-300 mean tokens from significance paired table; other rows from corpus SUMMARY tables.)*

#### Overall wr (judge v2)

| Corpus | vs | \(n\) | wr [95% CI] | W/L/T | non-inf | superior | rel token saved |
|--------|----|------|-------------|-------|---------|----------|-----------------|
| ap_news | fixed_10 | 120 | 0.721 [0.654, 0.783] | 69/16/35 | yes | **yes** | −901% (uses more) |
| ap_news | fixed_100 | 120 | 0.471 [0.412, 0.533] | 23/30/67 | no | no | −0.6% |
| ap_news | fixed_300 | 120 | 0.592 [0.529, 0.654] | 42/20/58 | yes | **yes** | **+66.1%** |
| podcast | fixed_10 | 119 | 0.853 [0.803, 0.899] | 88/4/27 | yes | **yes** | −588% |
| podcast | fixed_100 | 119 | 0.437 [0.378, 0.496] | 20/35/64 | no | no | **+31.1%** |
| podcast | fixed_300 | 119 | 0.450 [0.387, 0.508] | 21/33/65 | no | no | **+77.0%** |
| ect_qa | fixed_10 | 120 | 0.783 [0.725, 0.838] | 77/9/34 | yes | **yes** | −1302% |
| ect_qa | fixed_100 | 120 | 0.525 [0.463, 0.588] | 32/26/62 | yes | no | −40.6% (uses more) |
| ect_qa | fixed_300 | 120 | 0.546 [0.483, 0.613] | 38/27/55 | yes | no | **+52.8%** |

**Readout.** Residual always dominates fixed-10 on quality. Versus fixed-300: AP is **quality-superior with ~66% token savings**; ECT is **non-inferior with ~53% savings**; Podcast **saves ~77% tokens but fails non-inferiority** (CI lo ≤ 0.45)—consistent with systematic under-budgeting (mean \(K\approx69\)).

### 4.2 Stratified local / global

Mean residual \(K\) on AQ judgments: AP local 80.5 / global 118.9; Podcast local 69.4 / global 68.3; ECT local 110.5 / global 171.1.

#### Winrates by scope (from corpus SUMMARYs + significance)

| Corpus | scope | vs fixed_10 wr | vs fixed_100 wr | vs fixed_300 wr | mean \(K_{\mathrm{res}}\) |
|--------|-------|----------------|-----------------|-----------------|---------------------------|
| ap_news | local | 0.633 | 0.475 | 0.600 | 80.5 |
| ap_news | global | 0.808 | 0.467 | 0.583 | 118.9 |
| podcast | local | 0.833 | 0.450 | 0.458 | 69.4 |
| podcast | global | 0.873 | 0.424 | 0.441 | 68.3 |
| ect_qa | local | 0.675 | 0.500 | 0.583 | 110.5 |
| ect_qa | global | 0.892 | 0.550 | 0.508 | 171.1 |

#### Significance: local/global vs fixed_10 and fixed_300

| Corpus | scope | vs | \(n\) | wr [95% CI] | non-inf | W/L/T | rel saved |
|--------|-------|----|------|-------------|---------|-------|-----------|
| ap_news | global | fixed_10 | 60 | 0.808 [0.708, 0.892] | yes | 45/8/7 | −1100% |
| ap_news | global | fixed_300 | 60 | 0.583 [0.483, 0.675] | yes | 23/13/24 | +59.6% |
| ap_news | local | fixed_10 | 60 | 0.633 [0.550, 0.717] | yes | 24/8/28 | −699% |
| ap_news | local | fixed_300 | 60 | 0.600 [0.517, 0.675] | yes | 19/7/34 | +72.8% |
| ect_qa | global | fixed_10 | 60 | 0.892 [0.833, 0.950] | yes | 49/2/9 | −1611% |
| ect_qa | global | fixed_300 | 60 | 0.508 [0.417, 0.600] | **no** | 16/15/29 | +42.8% |
| ect_qa | local | fixed_10 | 60 | 0.675 [0.592, 0.758] | yes | 28/7/25 | −993% |
| ect_qa | local | fixed_300 | 60 | 0.583 [0.483, 0.675] | yes | 22/12/26 | +62.9% |
| podcast | global | fixed_10 | 59 | 0.873 [0.797, 0.941] | yes | 47/3/9 | −583% |
| podcast | global | fixed_300 | 59 | 0.441 [0.347, 0.534] | **no** | 12/19/28 | +77.2% |
| podcast | local | fixed_10 | 60 | 0.833 [0.767, 0.892] | yes | 41/1/18 | −593% |
| podcast | local | fixed_300 | 60 | 0.458 [0.383, 0.533] | **no** | 9/14/37 | +76.8% |

ECT **global vs fixed-300** misses non-inferiority (CI lo 0.417) even though overall ECT vs fixed-300 is non-inferior—stratification matters. Podcast fails non-inf vs fixed-300 in **both** strata.

#### ECT tokens by scope

| method | scope | mean \(K\) | mean tokens |
|--------|-------|------------|-------------|
| residual_k3_rr | local | 110.45 | 64709 |
| residual_k3_rr | global | 171.12 | 101235 |
| fixed_300_rr | local | 300 | 174423 |
| fixed_300_rr | global | 300 | 177089 |

### 4.3 Significance summary (non-inf wr CI lo > 0.45; token savings)

Pre-specified non-inferiority: wr bootstrap CI lower bound \(> 0.45\). Token saved = \(\mathrm{tok}_{\mathrm{base}} - \mathrm{tok}_{\mathrm{adapt}}\) (positive ⇒ adaptive cheaper). Full main-claim table is in §4.1; Wilcoxon \(p\) on token diffs (nonzero pairs) for key wins vs fixed-300: AP \(1.97\times10^{-21}\), ECT \(1.31\times10^{-20}\), Podcast \(2.88\times10^{-21}\) (savings highly significant even when quality is not non-inferior).

### 4.4 Matched-budget comparison

Matched \(K = \mathrm{round}(\mathrm{mean}\,K_3)\): AP **100**, Podcast **69**, ECT **141**. Same bge-reranker top-350 ordering; AP matched answers ≡ `fixed_100_rr`.

| Corpus | \(K_{\mathrm{matched}}\) | \(n\) | wr (TIE=0.5) | W/L/T | mean \(K_{\mathrm{res}}\) | mean tok res / matched | rel tok |
|--------|---------------------------|------|--------------|-------|--------------------------|------------------------|---------|
| ap_news | 100 | 120 | 0.471 | 24/31/65 | 99.7 | 55919 / 55592 | 1.006 |
| — local | | 60 | 0.458 | 11/16/33 | | | |
| — global | | 60 | 0.483 | 13/15/32 | | | |
| podcast | 69 | 119 | **0.702** | 58/10/51 | 68.9 | 42554 / 42643 | 0.998 |
| — local | | 60 | 0.675 | 24/3/33 | | | |
| — global | | 59 | 0.729 | 34/7/18 | | | |
| ect_qa | 141 | 120 | 0.542 | 34/24/62 | 140.8 | 82972 / 82778 | 1.002 |
| — local | | 60 | 0.583 | 20/10/30 | | | |
| — global | | 60 | 0.500 | 14/14/32 | | | |

**Significance vs matched-mean**

| Corpus | stratum | wr [95% CI] | non-inf | superior | sign \(p\) |
|--------|---------|-------------|---------|----------|------------|
| ap_news | all | 0.471 [0.413, 0.529] | no | no | 0.419 |
| podcast | all | 0.702 [0.643, 0.756] | yes | **yes** | \(2.4\times10^{-9}\) |
| ect_qa | all | 0.542 [0.479, 0.604] | yes | no | 0.237 |
| podcast | local | 0.675 [0.608, 0.742] | yes | yes | \(4.9\times10^{-5}\) |
| podcast | global | 0.729 [0.636, 0.814] | yes | yes | \(2.5\times10^{-5}\) |
| ect_qa | local | 0.583 [0.500, 0.675] | yes | no* | 0.099 |
| ect_qa | global | 0.500 [0.417, 0.583] | no | no | 1.0 |

\*ECT local CI lo = 0.500 on the superiority boundary; counted non-inf yes, superior no.

**Interpretation.** At nearly identical mean tokens, Podcast residual **beats** the oracle corpus-mean fixed depth (allocation / variance reduction). AP ≈ chance vs its mean (mean \(K_3\approx100\)), so average depth largely explains quality—value is not knowing the mean a priori. ECT slightly favors residual overall; global matched is only at parity and misses non-inf.

### 4.5 Mixture evaluation (\(\pi_{\mathrm{local}}\in\{0.2,0.5,0.8\}\))

Simulates unknown local/global traffic. Bootstrap mixtures size \(n=n_{\mathrm{local}}+n_{\mathrm{global}}\) with \(n_{\mathrm{local}}=\mathrm{round}(\pi n)\), sampling with replacement within scope (\(B=2000\)).

#### vs fixed_10 / fixed_300

| Corpus | \(\pi_{\mathrm{local}}\) | vs | wr [95% CI] | non-inf | superior | rel token saved [95% CI] |
|--------|---------------------------|----|-------------|---------|----------|--------------------------|
| ap_news | 0.2 | fixed_10 | 0.773 [0.708, 0.833] | yes | yes | −1023% |
| ap_news | 0.5 | fixed_10 | 0.721 [0.658, 0.779] | yes | yes | −902% |
| ap_news | 0.8 | fixed_10 | 0.669 [0.608, 0.729] | yes | yes | −780% |
| ap_news | 0.2 | fixed_300 | 0.587 [0.521, 0.650] | yes | yes | +62.1% |
| ap_news | 0.5 | fixed_300 | 0.592 [0.529, 0.654] | yes | yes | +66.1% |
| ap_news | 0.8 | fixed_300 | 0.597 [0.537, 0.654] | yes | yes | +70.1% |
| ect_qa | 0.2 | fixed_10 | 0.849 [0.800, 0.896] | yes | yes | −1489% |
| ect_qa | 0.5 | fixed_10 | 0.783 [0.733, 0.833] | yes | yes | −1301% |
| ect_qa | 0.8 | fixed_10 | 0.718 [0.658, 0.775] | yes | yes | −1115% |
| ect_qa | 0.2 | fixed_300 | 0.524 [0.463, 0.592] | yes | no | +46.8% |
| ect_qa | 0.5 | fixed_300 | 0.546 [0.483, 0.608] | yes | no | +52.8% |
| ect_qa | 0.8 | fixed_300 | 0.568 [0.500, 0.633] | yes | no | +58.9% |
| podcast | 0.2 | fixed_10 | 0.865 [0.815, 0.912] | yes | yes | −584% |
| podcast | 0.5 | fixed_10 | 0.853 [0.807, 0.899] | yes | yes | −588% |
| podcast | 0.8 | fixed_10 | 0.841 [0.794, 0.887] | yes | yes | −590% |
| podcast | 0.2 | fixed_300 | 0.445 [0.382, 0.508] | no | no | +77.1% |
| podcast | 0.5 | fixed_300 | 0.448 [0.391, 0.504] | no | no | +77.0% |
| podcast | 0.8 | fixed_300 | 0.456 [0.395, 0.513] | no | no | +76.9% |

#### vs matched_mean

| Corpus | \(\pi_{\mathrm{local}}\) | wr [95% CI] | non-inf | superior | rel tok saved |
|--------|---------------------------|-------------|---------|----------|---------------|
| ap_news | 0.2 | 0.478 [0.412, 0.542] | no | no | −12.0% |
| ap_news | 0.5 | 0.471 [0.412, 0.533] | no | no | −0.4% |
| ap_news | 0.8 | 0.463 [0.404, 0.521] | no | no | +10.9% |
| ect_qa | 0.2 | 0.515 [0.454, 0.575] | yes | no | −13.1% |
| ect_qa | 0.5 | 0.541 [0.479, 0.600] | yes | no | −0.3% |
| ect_qa | 0.8 | 0.566 [0.504, 0.629] | yes | **yes** | +12.6% |
| podcast | 0.2 | 0.718 [0.660, 0.777] | yes | **yes** | +0.6% |
| podcast | 0.5 | 0.701 [0.643, 0.756] | yes | **yes** | +0.2% |
| podcast | 0.8 | 0.687 [0.634, 0.739] | yes | **yes** | −0.3% |

**Stability.** AP vs fixed-300: \(\Delta\)wr across \(\pi\) only **0.010** (consistently superior). Podcast vs matched_mean stays superior across all mixes (\(\Delta\)wr 0.030). ECT vs fixed-300 stays non-inferior across mixes with larger \(\Delta\)wr (0.044).

---

## 5. Discussion

### What works

- **AP News** is the cleanest success: residual mean \(K\approx100\) with local/global separation (≈81 / ≈119); **superior to fixed-300 at ~66% fewer tokens**, superior to fixed-10, and robust under mixture. Vs matched-mean / fixed-100, wr≈0.47 (not non-inferior)—average depth explains much of the quality; the practical win is automatic depth + savings vs a naive deep budget.
- **ECT-QA** shows the intended stratification (local ≈110, global ≈171). Overall **non-inferior to fixed-300 with ~53% token savings** and superior to fixed-10; non-inferior to fixed-100 but uses more tokens than fixed-100. Global-only vs fixed-300 misses non-inf—deep global queries still stress the budget.
- **Matched-mean on Podcast** is the strongest evidence that **per-query allocation** helps beyond knowing \(\mathbb{E}[K]\): wr=0.702, superior in both local and global, at matched tokens.

### Podcast under-budget vs fixed-300

Podcast residual mean \(K\approx69\) with **almost no local/global gap** (and activity family **inverted**: local mean 75.3 > global 70.8; data gap only +3.3). Relative to fixed-100/300 it saves tokens (31% / 77%) but **fails non-inferiority** (wr≈0.44–0.45). The geometry of residual soft-support on this corpus appears to compress depth; fixing under-budget (calibration, temperature, or a floor on global) is a natural follow-up—without reintroducing failed gate30.

### gate30 (ablation, shelved)

An earlier regularization lifted budgets when raw \(K_0<30\) (“gate30”). It is **not** part of this mainline (see workspace README). Treated as a **failed regularization**: it muddied the ungated residual signal and is frozen under older `analysis/` trees rather than extended here.

### MultiHop-RAG (shelved)

MultiHop appears in `k_budgets/` (mean \(K_3\approx100\); local/global gap weak on the **data** family: +3.8 mean). Shelved from AQ mainline for **weak local/global stratification** (and to keep the archival claim focused on corpora with clearer scope structure). Not used in judge-v2 tables above.

---

## 6. Limitations and next steps

**Limitations**

- Judge is LLM-as-judge (gemini-family pairwise v2); no human gold rankings in this archive.
- Podcast \(n=119\) (one AQ judgment missing vs 120 queries).
- Non-inferiority margin (CI lo > 0.45) is pre-specified but still somewhat lenient; superiority (CI lo > 0.5) is rarer.
- Residual-k3 can **under-budget** (Podcast) or spend more than mid fixed-\(K\) (ECT vs fixed-100) while remaining quality-competitive.
- Dense + reranker pipeline fixed; no end-to-end learned \(K\).
- MultiHop and other corpora not in the AQ claim set.

**Next steps (placeholder — upcoming answer-generation experiments)**

- *[TBD]* New answer-generation runs (models / prompts / packing) on the locked residual-k3 budgets.
- *[TBD]* Diagnose Podcast under-budget (score geometry, recalibration) without gate30.
- *[TBD]* Optional: strengthen ECT global vs deep fixed budgets; re-visit MultiHop only if local/global labels improve.
- Keep judge v2 and non-inf + token-savings protocol as the archival evaluation contract.

---

## 7. Appendix: artifact paths

All paths relative to workspace root  
`C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\`

| Artifact | Path |
|----------|------|
| Method card | `METHOD.md` |
| Workspace README | `README.md` |
| K computation | `scripts/compute_residual_k3_new.py` |
| Per-query budgets | `k_budgets/per_query_k3.csv` |
| By scope / qtype | `k_budgets/by_scope_k3.csv`, `k_budgets/by_qtype_k3.csv` |
| Stratification / flags | `k_budgets/stratification_local_vs_global.csv`, `k_budgets/failure_flags.csv` |
| AP+Podcast AQ summary | `results/SUMMARY_ap_podcast_v2.md` |
| ECT AQ summary (judge v2) | `results/SUMMARY_ect_residual_k3_v2.md` |
| Significance | `results/SUMMARY_significance_v2.md`, `results/significance_noninf_tokens.csv` |
| Matched-mean | `results/SUMMARY_matched_mean_v2.md`, `results/significance_matched_mean_v2.csv` |
| Mixture | `results/SUMMARY_mixture_v2.md`, `results/significance_mixture_v2.csv` |
| Judge prompt v2 | `results/JUDGE_PROMPT_V2.txt` |
| Answers | `results/answers/{residual_k3_rr,fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr}/` |
| Judgments | `results/judgments/*__judge_v2.jsonl` |
| Budget token CSVs | `results/budget_tokens_*.csv` |
| This draft | `paper/DRAFT_residual_k3.md` |
| Chinese pointer | `paper/README_zh.md` |

Frozen / out of mainline (do not treat as current claim): Prefer-TIE judge v1 ECT dump (`SUMMARY_ect.md`), gate30 and older IR batteries under repo `analysis/`.

---

*End of archival draft. Numbers transcribed from SUMMARY / significance files dated with the 2026-09-24 residual_k3_workspace lock; do not invent replacements without re-running the evaluation scripts.*
