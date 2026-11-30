# Baseline prep: DynamicRAG (budget-only)

## Goal

Use DynamicRAG **only as a K budget selector** for residual-k3:

1. Candidates = our **dense top-N** (default N=40 like official `inference.py`;
   optional N=350 = answer-stage pool).
2. Model emits selected ids e.g. `[3], [1], [7]` (or `None`).
3. `K = clip(len(unique valid ids), 1, 300)`.
4. **Discard DynamicRAG order.** Later AQ uses our bge dense order for first K.

Do **not** use DynamicRAG generator answers for the residual-k3 AQ table.

## Upstream (cloned)

| Item | Path / ID |
|---|---|
| Clone | `C:\Users\xhu70\Documents\adaptive-k\work\DynamicRAG\` |
| Repo | https://github.com/GasolSun36/DynamicRAG |
| Paper | https://arxiv.org/abs/2505.07233 (NeurIPS 2025) |
| License | Apache-2.0 |
| HF 7B | `gasolsun/DynamicRAG-7B` |
| HF 8B | `gasolsun/DynamicRAG-8B` |
| Infer (≤40 docs) | `work/DynamicRAG/inference.py` |
| Infer (large pool) | `work/DynamicRAG/top_inference.py` (`--topn`, `--max-context-window 40`) |
| Templates | `work/DynamicRAG/template/llama3.jinja` (8B) / `mistral.jinja` / `llama2.jinja` |

## How official inference gets k

From `inference.py`:

1. `entry["ctxs"] = entry["ctxs"][:40]`
2. `get_prompt_docs(query, docs)` — system asks for comma-separated `[id]` list
3. vLLM `llm.chat(...)` → raw text
4. `map_function` = `re.findall(r'\[(\d+)\]', ...)`
5. Effective budget ≈ `len(id_list)` (after validity checks)

Official load (NOT for this laptop):

```bash
python work/DynamicRAG/inference.py \
  --template work/DynamicRAG/template/llama3.jinja \
  --llm-model gasolsun/DynamicRAG-8B \
  --input-jsonl queries_with_ctxs.jsonl \
  --output-json out.json \
  --remain-output-json remain.json
```

Hard-coded: `LLM(..., tensor_parallel_size=8)`.

Input JSONL: `question` + `ctxs: [{title, text}, ...]` (ASQA uses `docs`).

## Our stub

- Script: `residual_k3_workspace/scripts/compute_dynamicrag_k.py`
- Docs: this file
- Planned emit (later, on suitable GPU host):
  `k_budgets/per_query_dynamicrag_k.csv`
  columns: `corpus,qtype,scope,question_id,K,n_selected,topn,model,raw_response`
- Keys: same as `per_query_k3.csv` for ap_news / podcast / ect_qa (360 rows)
- Doc text: `data/{corpus}/text_units.parquet` aligned with embedding row index

```bash
# Prompt-only — safe on RTX 5070 (CPU score math + parquet)
python scripts/compute_dynamicrag_k.py --dry-run --topn 40

# Reports blockers; does NOT load weights
python scripts/compute_dynamicrag_k.py --smoke
```

## Blockers on heartbrokenboy (RTX 5070 Laptop ~8.5GB)

| Blocker | Detail |
|---|---|
| **GPU stability** | Do **not** download/load 7B/8B weights on this machine. |
| **VRAM** | fp16 7B/8B ~14–16GB; official wants 8×A100 via vLLM TP=8. |
| **Context** | Top-350 full passages blow context; prefer top-40 or batched `top_inference`. |
| **Deps for later host** | vLLM + jinja templates; optional bitsandbytes 4-bit Transformers path (still risky on 8GB). |

## Not done (by design)

- No HF weight download / no GPU model load
- No full 360 DynamicRAG inference
- No AQ / judge
- `per_query_k3.csv` and answer dirs untouched