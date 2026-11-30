# Self-Route effective-K summary (K-only)

Adapter: `scripts/self_route_adapter.py`.
Upstream: `work/taa-k/Self-Route.py` (two-tier seed → escalate).

**Tiers (locked):** K_seed=10, K_full=300.
**Fair shell:** dense top-350 → bge-reranker-v2-m3 → top-K evidence
(same as residual AQ). Seed route uses top-10 after that shell.

K-only mode: one seed-tier LLM call; NO second-tier full generation.
Model: `google/gemini-2.5-flash` via OpenRouter. Escalate if seed draft contains
`unanswerable` (paper-faithful).

Rows: 6. Generated: 2026-09-25 16:52 Eastern Daylight Time.

## Per corpus

| corpus | n | escalate_rate | mean_K | median_K | n_at_10 | n_at_300 |
|---|---:|---:|---:|---:|---:|---:|
| ap_news | 2 | 0.500 | 155.00 | 155.0 | 1 | 1 |
| ect_qa | 2 | 0.000 | 10.00 | 10.0 | 2 | 0 |
| podcast | 2 | 0.500 | 155.00 | 155.0 | 1 | 1 |

## Overall

| ALL | 6 | 0.333 | 106.67 | 10.0 | 4 | 2 |

## By corpus x scope

| corpus | scope | n | escalate_rate | mean_K | n_at_10 | n_at_300 |
|---|---|---:|---:|---:|---:|---:|
| ap_news | local | 2 | 0.500 | 155.00 | 1 | 1 |
| ect_qa | local | 2 | 0.000 | 10.00 | 2 | 0 |
| podcast | local | 2 | 0.500 | 155.00 | 1 | 1 |

## Routing token usage (seed call only)

- sum_total_tokens: 37905
- mean_total_tokens: 6317.5
- mean_prompt_tokens: 6298.7

## Rerank source counts

{'bge_m3_cache': 6}

Errored rows (non-empty error): 0
