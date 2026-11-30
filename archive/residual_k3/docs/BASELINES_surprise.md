# Baseline: Surprise (TrueSurpriseTruncation / Bahri) for residual-k3

## Role

Third experimental **budget-K** baseline beside Taguchi and TAA-k.
Replaces the abandoned AB-RAG budget baseline (do **not** restart;
see `docs/BASELINES_ab_rag.md`).

Peer method from the TAA-k comparison suite (`work/taa-k/surprise.py`),
implementing Bahri-style EVT surprise truncation over dense similarity scores.

## Upstream

| Item | Path / ID |
|---|---|
| Class | `TrueSurpriseTruncation` in `work/taa-k/surprise.py` |
| Suite | https://github.com/37-ailab/TAA-k (MIT, 37-ailab) |
| Adapter | `residual_k3_workspace/scripts/surprise_adapter.py` |

Citation peer: Bahri et al. surprise / GPD-tail truncation as used in the
TAA-k paper comparison table (same upstream package as TAA-k).

## Defaults (from `surprise.py`)

| Param | Value |
|---|---|
| `P_VALUE_THRESHOLD` | 0.1 |
| `LEFT_TRIM_RATIO` / `RIGHT_TRIM_RATIO` | 0.05 / 0.05 |
| `MIN_NOISE_RATIO` | 0.30 |
| `MIN_EXCESS_COUNT` | 5 |
| `MIN_TOPN` | 0 |
| Budget clip | `K ∈ [1, 300]` |

## Cutoff from sorted descending dense scores

```
truncator = TrueSurpriseTruncation(score_list, leftTrimRatio=0.05, ...)
topn, keepMask, sScores = truncator.truncate(pValueThreshold=0.1, minTopn=0)
K = clip(topn, 1, 300)   # floor to 1 if raw_topn==0
```

Fits a GPD noise model on the middle-trimmed score mass (Cramér-von Mises
selection), converts each score to surprise `-log(1 - GPD_cdf(excess))`,
and keeps the descending prefix while surprise exceeds `-log(p)`.

CPU-only (`numpy` + `scipy`). No OpenRouter AQ, no HF LLMs, no edits to
`per_query_k3.csv` or residual answers.

## Candidate-pool policy (fairness vs residual)

Residual and Taguchi **K selection** use **full-corpus dense** cosine scores.
Top-350 is only the later **answer/rerank** shell (dense top-350 → bge → top-K).
Fair budget baselines must match that K-selection shell — **do not** force a
K-selector onto top-350 merely to “match 350”.

| Pool | CSV | Role |
|---|---|---|
| **Full corpus (preferred mainline)** | `k_budgets/per_query_surprise.csv` | Same K-selection pool as Taguchi / residual-k3. Prefer when K is non-degenerate after clip `[1,300]`. |
| Top-350 (diagnostic only) | `k_budgets/per_query_surprise_top350.csv` | Optional if full saturates at K=300. **Not** a fairness substitute for full-corpus K selection. |

`--emit` writes both. Summaries: `k_budgets/SUMMARY_surprise.md`,
`k_budgets/SUMMARY_surprise_top350.md`.

AQ later (out of scope here) always uses top-350 → bge → top-K regardless of
which pool produced the budget K.

## Locked experimental budget baselines (2026-09-25)

1. **Taguchi** — `per_query_taguchi.csv` (**full corpus** K selection)
2. **TAA-k** — full-corpus `per_query_taa_k.csv` saturated 360/360 @300; usable diagnostic `per_query_taa_k_top350.csv` (historical exception — not the fairness template)
3. **surprise** — `per_query_surprise.csv` (**full corpus** preferred mainline if non-degenerate; `per_query_surprise_top350.csv` diagnostic only)

AB-RAG abandoned (do not restart). DynamicRAG still VRAM-blocked.

## Related: Self-Route

Discrete two-tier {10,300} routing (not continuous K). See docs/BASELINES_self_route.md.
