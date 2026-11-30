# Baseline: AB-RAG (Adaptive Budgeted RAG) for residual-k3

## Goal

Third experimental **budget + answer** baseline beside Taguchi and TAA-k@top350.
DynamicRAG remains VRAM-blocked on this laptop; Classifier-k deferred (no released
weights). AB-RAG is training-free and API-friendly.

**Paper-faithful choice (documented):** run the adaptive deepen loop with **our**
bge-ordered contexts; when the loop stops, record `final_K` **and** keep the
loop's final generated answer (`method=ab_rag`). Do **not** discard the loop
answer and re-AQ later with a different generator path for the primary table.
(Optional later diagnostic: regenerate once at `final_K` with the same stack —
not the default.)

Do **not** touch `k_budgets/per_query_k3.csv` or mainline residual answer dirs.

## Upstream

| Item | Path / ID |
|---|---|
| Clone | `C:\Users\xhu70\Documents\adaptive-k\work\ab-rag\` |
| Repo | https://github.com/AnshKamthan/adaptive-budgeted-rag |
| Paper | https://arxiv.org/abs/2606.29090 (Kamthan, 2026) |
| License | MIT (Copyright 2026 Ansh Kamthan) |
| Config | `work/ab-rag/configs/config.py` |
| Adaptive loop | `work/ab-rag/experiments/04_adaptive_loop.py` |
| Confidence | `work/ab-rag/experiments/confidence.py` |
| Generation | `work/ab-rag/experiments/generation.py` |

## Paper defaults (from `configs/config.py`)

| Param | Value | Role |
|---|---|---|
| `rerank_topk` (K0) | **5** | initial evidence size |
| `k_step` | **5** | docs added each deepen step |
| `T_max` | **3** | max loop iterations |
| `tau` | **0.6** | stop when `conf >= tau` |
| `alpha` / `beta` / `gamma` | **0.7 / 0.05 / 0.25** | Conf = a·S1 + b·S2 + g·S3 |
| `n_consistency_samples` | **3** | S1 via self-consistency on closed APIs |
| `max_new_tokens` (paper) | 64 | short factoid answers |
| Upstream retrieval | BM25+dense RRF → MiniLM CE | **we replace** with our stack |

Implied K schedule: **K ∈ {5, 10, 15}** (K0, K0+step, K0+2·step). Clip to
`[1, 300]` for CSV hygiene (never binds under paper defaults).

Stop rule (same as `04_adaptive_loop.py`):

```
t=1; K=K0
loop:
  answer = LLM(q, top-K evidence)
  conf   = alpha*S1 + beta*S2 + gamma*S3
  if conf >= tau:  STOP confident
  elif t >= T_max: STOP budget_exhausted
  elif K already at K_MAX: STOP budget_exhausted  # no repeat API at same clipped K
  else: K += k_step; t += 1
```

Signals (paper; S3 sign corrected per their diagnostics — reward high variance):

- **S1** model certainty: token mean-prob (local HF) **or** self-consistency
  fraction (closed API / Claude / Ollama).
- **S2** evidence–answer consistency: cosine(answer emb, mean evidence emb) → [0,1].
- **S3** retrieval-score variance of the current evidence set (min-max normalized
  variance, clipped to [0,1]), used as a **reward** with `gamma=0.25`.

## Adaptation to OUR stack

| Stage | Paper | Our residual-k3 workspace |
|---|---|---|
| Candidate pool | BM25∪dense → RRF → CE rerank | **Dense top-350 → bge-reranker-v2-m3** (same as mainline AQ); order fixed once per query |
| Deepen | Prefixes of that CE order | Prefixes of **our bge order** at project-scale schedule {10…300} (paper was 5/10/15) |
| Generator | Qwen local / Ollama / Claude | **OpenRouter `google/gemini-2.5-flash`** (no local HF LLM) |
| S1 | logprobs or self-consistency | **Self-consistency** (n=3, temp=0.7) via OpenRouter — Gemini path has no reliable logprobs |
| S2 | SentenceTransformer encode | **GPU-safe BoW cosine** (answer vs evidence); `beta=0.05` so impact is tiny. Documented deviation from ST |
| S3 | MiniLM CE scores | **Our bge-m3 cache scores** on the K evidence docs |
| Prompt | Short factoid template | **Our AQ GEN_PROMPT** (comprehensive) so saved `ab_rag` answers are comparable to residual / fixed baselines |
| Process priority | n/a | **BelowNormal** on Windows when calling the API |
| Keys | Hotpot/Trivia | Same `(corpus,qtype,question_id)` as `per_query_k3.csv` for **ap_news, podcast, ect_qa** (360) |

### Why keep loop answers (paper-faithful)

AB-RAG's claim is that the **stopping decision and the answer are coupled**: the
final answer is the one that crossed `tau` (or the last try under budget).
Recording only `K` and regenerating later would turn AB-RAG into a pure budget
oracle (closer to DynamicRAG's budget-only plan) and would **not** reproduce the
paper algorithm. Therefore:

1. Emit `k_budgets/per_query_ab_rag.csv` with `K` = `final_K`.
2. When API runs, also write answers under
   `results/answers/ab_rag/{corpus}/{qtype}.json`.
3. Later judges compare `ab_rag` vs `residual_k3_rr` (and fixed baselines) like
   other AQ methods.

### Fairness notes

- Context **order** matches residual (bge top-K of dense top-350).
- Context **depth** is AB-RAG-chosen on the **project-scale** schedule up to 300
  (paper defaults capped at 15 — archived). Depth can match residual-scale budgets.
- Taguchi / TAA-k@top350 remain score-only K selectors (no deepen loop).

## Project-scale hyperparameters (NOT paper K schedule)

Paper AB-RAG uses **K0=5, k_step=5, T_max=3** → K∈{5,10,15}. That max depth
is far below our method's **K_max=300** and residual-k3 mean budgets (~69–141),
so a paper-default run is not a fair depth competitor on this project.

**What we changed vs paper:** only the deepen schedule —

| Param | Paper | Project-scale (this workspace) |
|---|---|---|
| K0 | 5 | **10** |
| k_step | 5 | **50** |
| T_max | 3 | **9** |
| K_MAX clip | n/a (never binds) | **300** |
| Schedule | {5,10,15} | **{10, 60, 110, 160, 210, 260, 300, 300, 300}** |
| K_MAX early-stop | n/a | if K already at 300 and conf<τ → `budget_exhausted` (no repeat API at same K) |

**What stays paper-faithful (no corpus re-tune):**

- **τ = 0.6** — paper AB-RAG config + their diagnostics / τ sweep
- **α/β/γ = 0.7 / 0.05 / 0.25** — Conf = α·S1 + β·S2 + γ·S3 (S3 as reward)
- **n_consistency = 3**
- Same stop rule: conf≥τ → confident; else deepen until T_max

Document for the paper: *τ and Conf weights are paper-faithful (AB-RAG config +
their diagnostics/τ sweep); only K0/k_step/T_max were scaled to our project
(K0=10, k_step=50, T_max=9, clip 300). Prior project-scale k_step=40 partial
run archived under `k_budgets/archive_project_kstep40/`.*

### Paper-default partial archive (2026-09-25)

Aborted paper-default emit (~23 rows, all `budget_exhausted` at K=15) archived at:

- `k_budgets/archive_paper_default_K15/per_query_ab_rag.csv` (+ smoke CSV, run logs)
- `results/answers/ab_rag_paper_default_K15/`
- `results/ab_rag_traces_paper_default_K15/`

Canonical live paths (`k_budgets/per_query_ab_rag.csv`, `results/answers/ab_rag/`,
`results/ab_rag_traces/`) are reserved for the **project-scale** run.

### Token + wall-time logging

Each query accumulates OpenRouter `response.usage` across all deepen steps and
all `n_consistency` samples. Recorded fields:

| Field | Where |
|---|---|
| `prompt_tokens`, `completion_tokens`, `total_tokens` | CSV, answer JSON, trace JSON (per-step + overall) |
| `context_tokens` | CSV + answer/trace (sum of chunk `n_tokens` at final K) |
| `wall_sec` | CSV + answer/trace (per-query `time.perf_counter`) |
| `K0`, `k_step`, `T_max` | CSV + answer JSON (self-documenting config; resume filters on these) |

Full `--emit` writes `k_budgets/SUMMARY_ab_rag.md` (config, K stats, stop_reason,
token sums, wall time, rough $/M flash note, schedule).

Resume only keeps rows whose `K0/k_step/T_max` match the **current** defaults
(paper-default rows are ignored / not mixed).

### Concurrency

- **Within-step:** `n_consistency=3` OpenRouter samples fired in parallel (`ThreadPoolExecutor`).
- **Across-query:** `--workers N` (default 2, cap 4) **ACTIVE** — `ThreadPoolExecutor` over pending query jobs after resume skips; CSV/answer/trace writes under `IO_LOCK`. Within-step consistency parallelism remains.

## Stub / runner

- Script: `residual_k3_workspace/scripts/compute_ab_rag_k.py`
- Docs: this file
- Emit target: `k_budgets/per_query_ab_rag.csv`

```bash
# Plan only — no API, no HF LLM
python scripts/compute_ab_rag_k.py --dry-run

# Optional cheap smoke (needs OPENROUTER_API_KEY in benchmarkqed/.env)
python scripts/compute_ab_rag_k.py --limit 1

# Full 360 with across-query workers (resume-safe; matching K0/k_step/T_max only)
# python -u scripts/compute_ab_rag_k.py --emit --workers 4
```

CSV columns (planned):

`corpus,qtype,scope,question_id,K,iterations_used,stop_reason,final_conf,c_tok,c_con,v_ret,K0,k_step,T_max,tau,candidate_pool,model,signal1_kind,prompt_tokens,completion_tokens,total_tokens,context_tokens,wall_sec`

## GPU / cost policy (heartbrokenboy, RTX 5070 ~8GB)

| Rule | Detail |
|---|---|
| No local HF LLM | Do not load Qwen/Llama for AB-RAG here |
| No DynamicRAG weights | Unrelated; still blocked |
| Generation | OpenRouter only |
| Priority | BelowNormal during API work |
| Full 360 | Deferred — estimate in stub banner / SUMMARY |

### Rough OpenRouter cost (full 360, before running)

Assumptions: `google/gemini-2.5-flash` @ **$0.30 / $2.50** per 1M in/out;
n=3 self-consistency samples per iteration; mean ~2 iterations/query
(between early stop and T_max=3); ~2–6k input tokens/call (K=5…15 chunks) and
~0.5–1.5k output (comprehensive answers; paper used 64 tokens — we allow more).

- Project-scale worst case: 360 × 9 × 3 = **≤9720** chat completions (early stop usually lower). Paper-default was ≤3240.
- Ballpark token spend ≈ 2.2k × (4k in + 1k out) ≈ **9M in + 2.2M out**.
- Ballpark $ ≈ 9×0.30 + 2.2×2.50 ≈ **$2.7 + $5.5 ≈ $8–15** (wider band
  **~$5–25** if contexts are long or thinking tokens inflate output).

`--limit 1` smoke: a few cents.

## Not done (by design)

- Full 360 `--emit` under project-scale schedule (see Project-scale section)
- No judge / significance vs residual
- No Classifier-k
- `per_query_k3.csv` and residual answers untouched

## Smoke (2026-09-25, heartbrokenboy)

- `--dry-run`: OK — planned K=[5,10,15] on ap_news/data_local; no API.
- `--limit 1`: OpenRouter self-consistency ran; stopped `budget_exhausted` at
  K=15, `final_conf≈0.30` (`c_tok=0.333` = 1/3 sample agreement).
- Implication: our comprehensive GEN_PROMPT makes exact-string self-consistency
  stricter than paper short-answer QA → deepen more often. Acceptable for v1;
  optional later: softer S1 (embedding agreement) or a short-answer loop prompt
  with a separate final AQ rewrite.
- Artifacts: `k_budgets/per_query_ab_rag_smoke.csv`,
  `results/answers/ab_rag/...`, `results/ab_rag_traces/`.
- Canonical `per_query_ab_rag.csv` not written (no full `--emit`).
