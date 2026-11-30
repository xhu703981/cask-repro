# Self-Route effective-K summary (K-only)

Adapter: `scripts/self_route_adapter.py`.
Upstream: `work/taa-k/Self-Route.py` (two-tier seed -> escalate).

**Tiers (locked):** K_seed=10, K_full=300.
**Fair shell:** dense top-350 -> bge-reranker-v2-m3 -> top-K evidence
(same as residual AQ). Seed route uses top-10 after that shell.

K-only mode: one seed-tier LLM call; NO second-tier full generation.
Model: `google/gemini-2.5-flash` via OpenRouter. Escalate if seed draft contains
`unanswerable` (paper-faithful).

Rows: 360. Generated: 2026-09-25 16:54 Eastern Daylight Time.

## Per corpus

| corpus | n | escalate_rate | mean_K | median_K | n_at_10 | n_at_300 |
|---|---:|---:|---:|---:|---:|---:|
| ap_news | 120 | 0.550 | 169.50 | 300.0 | 54 | 66 |
| ect_qa | 120 | 0.700 | 213.00 | 300.0 | 36 | 84 |
| podcast | 120 | 0.708 | 215.42 | 300.0 | 35 | 85 |

## Overall

| ALL | 360 | 0.653 | 199.31 | 300.0 | 125 | 235 |

## By corpus x scope

| corpus | scope | n | escalate_rate | mean_K | n_at_10 | n_at_300 |
|---|---|---:|---:|---:|---:|---:|
| ap_news | global | 60 | 0.617 | 188.83 | 23 | 37 |
| ap_news | local | 60 | 0.483 | 150.17 | 31 | 29 |
| ect_qa | global | 60 | 0.900 | 271.00 | 6 | 54 |
| ect_qa | local | 60 | 0.500 | 155.00 | 30 | 30 |
| podcast | global | 60 | 0.650 | 198.50 | 21 | 39 |
| podcast | local | 60 | 0.767 | 232.33 | 14 | 46 |

## Routing token usage (seed call only)

- sum_total_tokens: 2296007
- mean_total_tokens: 6377.8
- mean_prompt_tokens: 6320.3

## Rerank source counts

{'bge_m3_cache': 359, 'dense_fallback': 1}

Errored rows (non-empty error): 0
