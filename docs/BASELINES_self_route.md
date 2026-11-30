# Baseline: Self-Route (two-tier) effective-K for residual-k3

## Role

**Discrete two-tier routing** baseline (not continuous K). Seed evidence is
checked by an LLM; if seed is enough keep `K=10`, else escalate to `K=300`.
Emits effective depth for later AQ; this pass is **K-only** (no second-tier
full long-form answer generation).

## Upstream

| Item | Path / ID |
|---|---|
| Reference | `work/taa-k/Self-Route.py` (`TOPK_SEED`, unanswerable -> continue) |
| Prompt peer | `work/taguchi-adaptive-k-retrieval/.../holobench_template_self_route.txt` |
| Adapter | `residual_k3_workspace/scripts/self_route_adapter.py` |

## Locked tiers (2026-09-25)

| Tier | K |
|---|---|
| `K_seed` | **10** |
| `K_full` | **300** (corrected; was not 30) |

`effective_K ∈ {10, 300}`; CSV column `escalated` is 1 when route says NEED_MORE.

## Fair shell (same as residual AQ)

For each query:

1. Dense cosine over full corpus -> **top-350**
2. **bge-reranker-v2-m3** scores from `residual_k3_workspace/bge_m3_cache.json`
3. Reorder -> take **top-K** evidence

Seed route uses top-**10** after that shell. Do **not** feed full-corpus
unranked text to the router.

## K-only protocol

1. Build seed context = top-10 after dense->bge.
2. Call LLM with Self-Route seed prompt (answer or `"unanswerable"`).
3. If draft contains `unanswerable` -> `effective_K=300`, `escalated=1`; else `10` / `0`.
4. **Do not** run second-tier full generation in this pass.

LLM: OpenRouter `google/gemini-2.5-flash` (matches residual ect / matched-budget AQ).
Routing token usage logged on the seed call (`prompt_tokens` / `completion_tokens`).

## Outputs

| File | Role |
|---|---|
| `k_budgets/per_query_self_route.csv` | 360-row effective-K table |
| `k_budgets/SUMMARY_self_route.md` | per-corpus escalate_rate / mean_K / n_at_10 / n_at_300 |
| `docs/BASELINES_self_route.md` | this note |

## Ops

```
python scripts/self_route_adapter.py --smoke --smoke-n 2
python scripts/self_route_adapter.py --emit --workers 4
```

Resume-safe CSV append; BelowNormal process priority when possible.
Does **not** touch residual mainline answers, Taguchi/TAA/surprise AQ, or AB-RAG.

## Emit results (2026-09-25 ~16:54 ET)

- k_budgets/per_query_self_route.csv: **360/360** ok (0 errors)
- Overall escalate_rate=0.653, mean_K=199.31, median_K=300, n_at_10=125, n_at_300=235
- Rerank: 359 ge_m3_cache; 1 dense_fallback (podcast ctivity_global 984197d5-64f0-4d42-9403-990bcac0d9a9 missing from bge cache — dense top-10 seed used)
- Seed-call tokens: sum ~2.30M, mean ~6378 total tokens/query
- Model: OpenRouter google/gemini-2.5-flash; workers=4; BelowNormal priority

## Cost accounting note (docs only; 2026-09-25)

Self-Route **main AQ / significance tables use context_tokens only** (evidence depth after dense→bge→top-K). That is the fair token column aligned with residual / Taguchi / TAA / surprise.

Separately, the seed route call logs ~**6378 mean oute_total_tokens per query** (see emit results above: mean total tokens/query ≈ 6378). That routing overhead is **not** folded into the main table context_tokens / mean_tok_* columns.

If a paper-total is needed: **paper-total ≈ route_total_tokens + context_tokens** (per query), then average. Do **not** recompute significance tables to inject route tokens unless explicitly re-running AQ with a combined column.
