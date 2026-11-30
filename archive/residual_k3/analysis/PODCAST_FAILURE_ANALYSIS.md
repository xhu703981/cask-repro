# Podcast Failure Analysis: ungated residual-k3

Data-only readout from `k_budgets/*`, judge v2 jsonl, and SUMMARY_*.md.
No new AQ runs. Numbers are from existing artifacts (AQ podcast n=119; k_budgets n=120).

## Verified symptoms (SUMMARYs)

| Metric | Podcast | AP News | ECT |
|--------|---------|---------|-----|
| mean K3 (AQ) | **68.9** | 99.7 | 140.8 |
| vs fixed_10 wr | **0.853** (superior) | 0.721 | 0.783 |
| vs fixed_100 wr | **0.437** (not non-inf) | 0.471 | 0.525 |
| vs fixed_300 wr | **0.450** (not non-inf) | 0.592 | 0.546 |
| vs matched-mean wr | **0.702** (superior) | 0.471 | 0.542 |
| local / global mean K3 | **69.4 / 68.3** | 80.5 / 118.9 | 110.5 / 171.1 |

Matched-mean K: Podcast=69, AP=100, ECT=141. Tokens residual≈matched on Podcast (42.6k vs 42.6k).

---

## 1. K3 / K0 by corpus × scope

From `k_budgets/per_query_k3.csv` (n=60 per cell; Podcast AQ drops 1 global → 59).

| Corpus | Scope | K3 mean | K3 med | K3 p10 | K3 p90 | frac K3&lt;50 | frac K3&lt;100 | frac K3≥200 | K0 mean | K0 med | K0 p10 | K0 p90 |
|--------|-------|---------|--------|--------|--------|--------------|---------------|-------------|---------|--------|--------|--------|
| podcast | local | 69.4 | 65.0 | 30.7 | 110.4 | 0.317 | 0.800 | **0.000** | 68.4 | 57.5 | 10.0 | 145.9 |
| podcast | global | 68.8 | 67.0 | 36.5 | 102.0 | 0.167 | 0.883 | **0.000** | 119.5 | 127.0 | 63.4 | 169.6 |
| ap_news | local | 80.5 | 61.5 | 23.0 | 163.1 | 0.400 | 0.717 | 0.067 | 41.0 | 27.5 | 7.9 | 102.4 |
| ap_news | global | 118.9 | 115.5 | 65.8 | 171.0 | 0.033 | 0.300 | 0.000 | 172.2 | 180.0 | 75.1 | 262.4 |
| ect_qa | local | 110.5 | 94.5 | 45.7 | 189.5 | 0.133 | 0.550 | 0.083 | 60.3 | 57.0 | 29.6 | 99.3 |
| ect_qa | global | 171.1 | 161.0 | 96.1 | 281.6 | 0.000 | 0.133 | 0.300 | 166.4 | 152.5 | 88.3 | 252.6 |

**Local−global separation (mean gap global−local):**

| Corpus | ΔK3 (g−l) | ΔK0 (g−l) | corr(K0,K3) |
|--------|-----------|-----------|-------------|
| podcast | **−0.63** | **+51.07** | **0.191** |
| ap_news | +38.40 | +131.13 | 0.333 |
| ect_qa | +60.67 | +106.07 | 0.390 |

`failure_flags.csv` already tags podcast: `weak_gap` (data) and `inverted_local_ge_global;weak_gap` (activity).

**K0→K3 transform (why Podcast collapses):**

| Corpus × scope | median(K3/K0) | mean(K3−K0) |
|----------------|---------------|-------------|
| podcast local | 1.244 | **+1.0** |
| podcast global | **0.541** | **−50.7** |
| ap_news local | 2.301 | +39.5 |
| ap_news global | 0.683 | −53.2 |
| ect_qa local | 1.644 | +50.2 |
| ect_qa global | 0.976 | +4.8 |

On Podcast, residual **shrinks global hard** while **barely expanding local** → K3≈69 everywhere. On AP/ECT, local *expands* enough that a local/global gap survives even when global shrinks.

Podcast overall: mean K3=69.1, median=66.5, **max=149**, frac K3&lt;100=**0.842**, frac K3≥200=**0.000**.

---

## 2. Judge v2 losses vs fixed_100 / fixed_300

### Mean K3 by outcome

| Baseline | Loss mean K3 (n) | Tie mean K3 (n) | Win mean K3 (n) |
|----------|------------------|-----------------|-----------------|
| fixed_100 | **60.5** (35) | 72.1 (64) | 73.2 (20) |
| fixed_300 | **55.2** (33) | 73.5 (65) | 76.1 (21) |
| matched_mean (contrast) | 52.6 (10) | 61.8 (51) | 77.9 (58) |

Losses systematically sit at lower residual K than wins/ties.

### Losses by scope × K3 bin

**vs fixed_100** (35 losses: global 19 / local 16):

| Scope | &lt;40 | 40–80 | 80–120 | &gt;120 |
|-------|------|-------|--------|------|
| global | 5 | 10 | 3 | 1 |
| local | 5 | 7 | 3 | 1 |

**vs fixed_300** (33 losses: global 19 / local 14):

| Scope | &lt;40 | 40–80 | 80–120 | &gt;120 |
|-------|------|-------|--------|------|
| global | 6 | 9 | 3 | 1 |
| local | 5 | 8 | 1 | 0 |

### Winrate (TIE=0.5) by K3 bin — vs fixed_100

| Bin | n | wr | W/L/T |
|-----|---|----|-------|
| &lt;40 | 19 | **0.289** | 2/10/7 |
| 40–80 | 61 | 0.443 | 10/17/34 |
| 80–120 | 34 | 0.515 | 7/6/21 |
| &gt;120 | 5 | 0.400 | 1/2/2 |

### Winrate by K3 bin — vs fixed_300

| Bin | n | wr | W/L/T |
|-----|---|----|-------|
| &lt;40 | 19 | **0.211** | 0/11/8 |
| 40–80 | 61 | 0.459 | 12/17/32 |
| 80–120 | 34 | **0.574** | 9/4/21 |
| &gt;120 | 5 | 0.400 | 0/1/4 |

Among losses vs100: **88.6%** have K3&lt;100. Scope splits of losses are roughly balanced — failure is not “global-only” or “local-only”; it tracks **low absolute K3**.

---

## 3. Token budgets (podcast, by scope)

From `budget_tokens_ap_podcast_v2.csv` (+ SUMMARY for fixed_300 tokens):

| Method | Scope | mean K | mean context tokens |
|--------|-------|--------|---------------------|
| residual_k3_rr | local | 69.4 | 42,842 |
| residual_k3_rr | global | 68.3 | 42,262 |
| residual_k3_rr | all | 68.9 | **42,554** |
| fixed_100_rr | all | 100 | **61,791** |
| fixed_10_rr | all | 10 | 6,186 |
| fixed_300 (SUMMARY) | all | 300 | **~185,006** |
| matched_mean_rr | all | 69 | 42,643 |

Residual uses **~69% of fixed_100 tokens** and **~23% of fixed_300 tokens**, with nearly identical local/global spend.

---

## 4. Dense geometry / soft-support (columns that exist)

From `geometry_by_scope.csv` + per_query `top1` / `top1_top10_gap`:

| Corpus | Scope | score std | mass10 | mass50 | gap10 | top1 | doc_cos | N |
|--------|-------|-----------|--------|--------|-------|------|---------|---|
| podcast | local | **0.0405** | 0.138 | 0.274 | 0.048 | 0.703 | **0.780** | 1829 |
| podcast | global | **0.0408** | 0.065 | 0.193 | 0.028 | 0.667 | **0.780** | 1829 |
| ap_news | local | 0.0579 | 0.197 | 0.340 | 0.095 | 0.792 | 0.548 | 3037 |
| ap_news | global | 0.0541 | 0.049 | 0.137 | 0.041 | 0.670 | 0.548 | 3037 |
| ect_qa | local | 0.0465 | 0.121 | 0.299 | 0.044 | 0.768 | 0.668 | 3148 |
| ect_qa | global | 0.0365 | 0.044 | 0.133 | 0.027 | 0.682 | 0.668 | 3148 |

Podcast is the **most redundant** corpus (highest `doc_cos`), with the **flattest** local score std and the **weakest** local/global contrast in top1/gap10. That aligns with residual pushing global K0 down toward local levels and ending with almost no K3 scope signal. Soft-support std beyond the geometry table is not in `per_query_k3.csv` (only `top1`, `top1_top10_gap`).

---

## Ranked hypotheses that FIT the data

1. **Systematic under-budgeting (primary).** Mean K3≈68.9 and max=149 leave 84% of queries under K=100 and 0% at ≥200. vs100/vs300 lose quality (wr≈0.44–0.45, not non-inf) while residual *saves* 31%/77% tokens — classic under-spend, not wasteful over-spend. Losses concentrate in K3&lt;40 (wr 0.21–0.29) and have lower mean K3 than wins.

2. **Residual erases the only scope signal Podcast had.** K0 still separates (Δ≈+51), but K3 gap≈0 because global is shrunk (median K3/K0=0.54, ΔK≈−51) while local barely moves (+1). AP/ECT keep a K3 gap because local *expands*. `failure_flags` already marked `weak_gap` / inverted activity.

3. **Flat/redundant dense geometry makes residual “correct” toward a low common K.** Highest doc_cos (0.78), low score std, weak local−global top1/gap → residual has little sharp mass to justify deep budgets; K0–K3 correlation is weakest on Podcast (0.19).

## What is NOT the story

- **“Adaptive allocation hurts.”** vs matched-mean K=69: wr=**0.702** (W/L/T=58/10/51), superior on local and global. At the *same mean budget*, residual’s variance allocation **helps**. The failure vs fixed_100/300 is that the **mean budget itself is too low**, not that adaptivity mis-ranks queries relative to that mean.
- **“Non-informative / collapsed to nothing.”** vs10 wr=0.853 (superior); residual is informative above tiny fixed-K.
- **“Only global fails” / “only local fails.”** Losses split ~19 global / 14–16 local; both scopes show the same low-K wr gradient.

---

## What still works on Podcast

- Crushing fixed_10 (wr 0.853, superior).
- Matched-mean superiority (wr 0.702) → allocation skill is real once depth is adequate on average.
- Large token savings vs fixed_100/300 (31% / 77%) — good for cost, bad for quality at this depth.

## Recommendation (no new AQ)

Raise effective depth on Podcast without discarding allocation: e.g. a **corpus- or geometry-conditioned floor / tempered residual** (blend more K0 on high-`doc_cos` / weak-gap corpora, or floor near ~100) so mean K moves up while keeping the matched-mean win. Re-judge only after budgets change.
