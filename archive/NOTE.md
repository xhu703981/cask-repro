# Archive

These files are the working snapshot that was not promoted to the reproduction entry point. They were not deleted. Paper tables that report numbers are in `results/paper/`, not here.

## residual_k3

`residual_k3/k_budgets/` holds per-query K tables from the residual-k3 and baseline selectors that preceded CASK. `METHOD_residual_k3.md` is the old method card. `docs/` is the 2026-09-27 protocol for that method. `ir_baselines_20260925/` is an IR table the protocol says the paper does not use for a recall claim. `analysis/` is one podcast note.

## legacy_scripts

The original Python runners. Imports and output paths were pointed at this repo root. Windows absolute paths were removed. A script that used to require the directory name `residual_k3_workspace` no longer checks that name.

Many of these scripts still clip K at 300, cut judge inputs at 12000 characters, or pass `max_tokens=8192`. Those literals are listed in `docs/CAPS_AUDIT.md`. They were left in place so a rerun can still match the historical calls. They are not defaults of `src/cask`.

`third_party/taa-k`, `third_party/ab-rag`, and `third_party/DynamicRAG` are not in this snapshot. Surprise, TAA-k, AB-RAG, and DynamicRAG adapters import them.

## paper_drafts

Early markdown drafts. The manuscript to read is `paper_cask/main_revised.tex`.

## What still calls an API

Runners whose names start with `run_aq_`, `gte_baselines_gen.py`, `gte_fixed_baselines_gen.py`, `hybrid_no_reranker_full.py`, `judge_agreement_cask_gpt.py`, `annotation_agreement_gpt.py`, and `llm_k_baseline.py` call a model when you execute them. The verification script does not execute them. Keys are read from the environment. Some of those files also call `load_dotenv` on `benchmarkqed/.env`. That file is gitignored.
