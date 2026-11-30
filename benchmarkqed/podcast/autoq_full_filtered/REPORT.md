# Podcast AutoQ Full — K0 Footprint Filter Report

Generated: 2026-09-24 16:03:10 Eastern Daylight Time

## Setup

- Raw AutoQ: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_full_raw`
- Extra pools merged (dedupe by text): C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_pilot_filtered
- Filter: LLM rewrite (local=single episode/guest; global=multi-episode + Across-the-dataset)
- K0: soft-support on bge-large-en-v1.5 cosines vs `podcast_doc_emb.npy` (same as residual_k3)
- Selection: lowest-K0 locals, highest-K0 globals (keep=30 per type)
- Mainline queries NOT overwritten

## Counts kept

- `data_local`: 30
- `data_global`: 30
- `activity_local`: 30
- `activity_global`: 30
- **TOTAL**: 120

## Mean K0: OLD mainline vs NEW filtered

| Set | Local mean K0 | Global mean K0 | Gap (G−L) |
|-----|---------------|----------------|-----------|
| OLD mainline (n_loc=60, n_glo=60) | 68.4 | 119.5 | 51.1 |
| NEW filtered full (n_loc=60, n_glo=60) | 14.9 | 190.4 | 175.5 |

### Per question type

| qtype | OLD mean K0 | NEW mean K0 | n_new |
|-------|-------------|-------------|-------|
| data_local | 36.2 | 9.7 | 30 |
| data_global | 102.0 | 196.8 | 30 |
| activity_local | 100.6 | 20.2 | 30 |
| activity_global | 136.9 | 183.9 | 30 |

## Separability (new filtered)

- Cohen's d (global − local K0): **14.876**
- AUC (higher K0 = global): **1.000**

## Separability (old mainline)

- Cohen's d: **1.066**
- AUC: **0.774**

**Verdict:** CLEARER K0 separation than mainline

## Example questions (filtered)

- **LOCAL** (`data_local`, K0=4): How did the COVID-19 pandemic specifically affect the writing projects of Charlie Stross in this episode?
- **LOCAL** (`data_local`, K0=4): What specific challenges did Reid Hoffman discuss in his role as COO at PayPal related to banking regulations and business strategy during this episode?
- **LOCAL** (`activity_local`, K0=5): What specific challenges identified by Chris Urmson in this episode were influenced by the DARPA Grand Challenge?
- **LOCAL** (`activity_local`, K0=8): What specific initiatives at Stanford University support David Baker's work in protein design as discussed in this episode?
- **GLOBAL** (`data_global`, K0=234): Across the dataset, how do personal experiences and multidisciplinary approaches collectively shape the landscape of creativity and innovation in technology?
- **GLOBAL** (`data_global`, K0=225): Across the dataset, how did the interactions and collaborations with leading figures in computer science shape the development of innovative technologies as discussed across multiple episodes?
- **GLOBAL** (`activity_global`, K0=204): Across the dataset, how do interdisciplinary approaches collectively shape public discourse on the ethical implications of AI technologies?
- **GLOBAL** (`activity_global`, K0=198): Across the dataset, how do interdisciplinary approaches contribute to the overall success and effectiveness of AI implementations in software development across different contexts and episodes?

## Paths

- Filtered queries: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_full_filtered\queries`
- Report: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_full_filtered\REPORT.md`
- Raw AutoQ: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_full_raw`
