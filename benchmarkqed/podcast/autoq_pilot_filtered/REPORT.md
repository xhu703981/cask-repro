# Podcast AutoQ Pilot — K0 Footprint Filter Report

Generated: 2026-09-24 15:26:34 Eastern Daylight Time

## Setup

- Raw AutoQ: `autoq_pilot_raw/` (pilot settings, seed 20260924, n=10, oversample=3.0)
- Filter: LLM rewrite (local=single episode/guest; global=multi-episode + Across-the-dataset)
- K0: soft-support on bge-large-en-v1.5 cosines vs `podcast_doc_emb.npy` (same as residual_k3)
- Selection: lowest-K0 locals, highest-K0 globals (~8–10 each)
- Mainline queries NOT overwritten

## Counts kept

- `data_local`: 10
- `data_global`: 10
- `activity_local`: 10
- `activity_global`: 10

## Mean K0: OLD mainline vs NEW filtered pilot

| Set | Local mean K0 | Global mean K0 | Gap (G−L) |
|-----|---------------|----------------|-----------|
| OLD mainline (n_loc=60, n_glo=60) | 68.4 | 119.5 | 51.1 |
| NEW filtered pilot (n_loc=20, n_glo=20) | 18.9 | 184.0 | 165.1 |

### Per question type

| qtype | OLD mean K0 | NEW mean K0 | n_new |
|-------|-------------|-------------|-------|
| data_local | 36.2 | 9.2 | 10 |
| data_global | 102.0 | 185.4 | 10 |
| activity_local | 100.6 | 28.6 | 10 |
| activity_global | 136.9 | 182.6 | 10 |

## Separability (new filtered)

- Cohen's d (global − local K0): **10.993**
- AUC (higher K0 = global): **1.000**

## Separability (old mainline)

- Cohen's d: **1.066**
- AUC: **0.774**

**Verdict:** CLEARER K0 separation than mainline

## Example questions (filtered)

- **LOCAL** (`data_local`, K0=3): How did the COVID-19 pandemic specifically affect the writing projects of Charlie Stross as discussed in this episode?
- **LOCAL** (`data_local`, K0=5): What specific early experiences and challenges does Neil deGrasse Tyson share about learning calculus during his high school years?
- **LOCAL** (`activity_local`, K0=19): What insights does Fei-Fei Li provide in this episode regarding the development of human-centered AI applications specifically for healthcare delivery?
- **LOCAL** (`activity_local`, K0=21): What specific role does Neil deGrasse Tyson mention that role models play in enhancing mentorship effectiveness in STEM education during this episode?
- **GLOBAL** (`data_global`, K0=225): Across the dataset, how do personal experiences and perspectives collectively shape innovative practices in the technology industry?
- **GLOBAL** (`data_global`, K0=214): Across the dataset, how do key figures in technology collectively envision the future trajectory of artificial intelligence development, and what common themes or divergent perspectives emerge from their discussions?
- **GLOBAL** (`activity_global`, K0=196): Across the dataset, what recurring themes emerge regarding the ethical dilemmas associated with advancements in AI technology?
- **GLOBAL** (`activity_global`, K0=196): Across the dataset, how do various disciplines intersect to shape the ethical considerations in AI development?

## Paths

- Filtered queries: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_pilot_filtered\queries`
- Report: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_pilot_filtered\REPORT.md`
- Raw AutoQ: `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\benchmarkqed\podcast\autoq_pilot_raw`
