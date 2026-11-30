# Cost accounting notes

## Self-Route

Main Self-Route AQ / significance tables use **`context_tokens` only** (post dense→bge→top-K evidence).

Seed-route LLM usage is separate: mean **`route_total_tokens` ≈ 6378** per query (OpenRouter `google/gemini-2.5-flash`, emit 2026-09-25).

**Paper-total** (if reported) = `route_total_tokens + context_tokens` per query, then average. Do not silently mix route tokens into baseline context columns without regenerating tables.

See also: `docs/BASELINES_self_route.md`.
