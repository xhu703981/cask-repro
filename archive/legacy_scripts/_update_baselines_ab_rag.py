from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
import re

p = _REPO / "archive" / "residual_k3" / "docs" / "BASELINES_ab_rag.md"
text = p.read_text(encoding="utf-8")

section = """
## Project-scale hyperparameters (NOT paper K schedule)

Paper AB-RAG uses **K0=5, k_step=5, T_max=3** → K∈{5,10,15}. That max depth
is far below our method's **K_max=300** and residual-k3 mean budgets (~69–141),
so a paper-default run is not a fair depth competitor on this project.

**What we changed vs paper:** only the deepen schedule —

| Param | Paper | Project-scale (this workspace) |
|---|---|---|
| K0 | 5 | **10** |
| k_step | 5 | **40** |
| T_max | 3 | **9** |
| K_MAX clip | n/a (never binds) | **300** |
| Schedule | {5,10,15} | **{10, 50, 90, 130, 170, 210, 250, 290, 300}** |

**What stays paper-faithful (no corpus re-tune):**

- **τ = 0.6** — paper AB-RAG config + their diagnostics / τ sweep
- **α/β/γ = 0.7 / 0.05 / 0.25** — Conf = α·S1 + β·S2 + γ·S3 (S3 as reward)
- **n_consistency = 3**
- Same stop rule: conf≥τ → confident; else deepen until T_max

Document for the paper: *τ and Conf weights are paper-faithful (AB-RAG config +
their diagnostics/τ sweep); only K0/k_step/T_max were scaled to our project
(K0=10, k_step=40, T_max=9, clip 300).*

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
- **Across-query:** `--workers N` (default 2, cap 4) reserved; v1 keeps queries sequential so resume/CSV flush stay simple — within-step is the main speedup.

"""

marker = "## Stub / runner"
if "## Project-scale hyperparameters" in text:
    text2 = re.sub(
        r"\n## Project-scale hyperparameters.*?(?=\n## Stub / runner|\n## GPU / cost|\Z)",
        "\n" + section.strip() + "\n\n",
        text,
        flags=re.S,
    )
    text = text if text2 == text else text2
elif marker in text:
    text = text.replace(marker, section.strip() + "\n\n" + marker)
else:
    text = text.rstrip() + "\n" + section

old_cols = "`corpus,qtype,scope,question_id,K,iterations_used,stop_reason,final_conf,c_tok,c_con,v_ret,K0,k_step,T_max,tau,candidate_pool,model,signal1_kind`"
new_cols = "`corpus,qtype,scope,question_id,K,iterations_used,stop_reason,final_conf,c_tok,c_con,v_ret,K0,k_step,T_max,tau,candidate_pool,model,signal1_kind,prompt_tokens,completion_tokens,total_tokens,context_tokens,wall_sec`"
text = text.replace(old_cols, new_cols)

text = text.replace(
    "| Deepen | Prefixes of that CE order | Prefixes of **our bge order** at K=5/10/15 |",
    "| Deepen | Prefixes of that CE order | Prefixes of **our bge order** at project-scale schedule {10…300} (paper was 5/10/15) |",
)

text = text.replace(
    "- Calls ≈ 360 × 2 × 3 ≈ **~2.2k** chat completions (worst case 360×3×3=3240).",
    "- Project-scale worst case: 360 × 9 × 3 = **≤9720** chat completions "
    "(early stop usually lower). Paper-default was ≤3240.",
)

text = text.replace(
    "- No full 360 `--emit` yet\n",
    "- Full 360 `--emit` under project-scale schedule (see Project-scale section)\n",
)

text = text.replace(
    "Context **depth** is AB-RAG-chosen (typically ≤15), so token spend will be much\n"
    "  smaller than residual-k3 means (~69–141). That is expected for this baseline.",
    "Context **depth** is AB-RAG-chosen on the **project-scale** schedule up to 300\n"
    "  (paper defaults capped at 15 — archived). Depth can match residual-scale budgets.",
)

# Also reinforce in write_summary docstring via docs note already present
p.write_text(text, encoding="utf-8")
body = p.read_text(encoding="utf-8")
assert "Project-scale hyperparameters" in body
assert "only K0/k_step/T_max were scaled" in body
print("updated", p, "bytes", p.stat().st_size)
