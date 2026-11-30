# residual-k3 workspace

Clean working tree for the **ungated residual-k3** mainline only.
Created 2026-09-24. Old experiments stay under `analysis/` (untouched).

## Method (mainline)

- Soft-support after QR-removing the dense top-3 document span from the corpus embedding matrix
- Budget `K = clip(ceil(K_sup_residual), 1, 300)`
- Contexts: bge-reranker-v2-m3 reorder of dense top-350, then take top-K
- AQ: OpenRouter `google/gemini-2.5-flash`; pairwise judge **v2** (no Prefer-TIE)
- Corpora: AP News, Podcast, ECT-QA (MultiHop shelved for weak local/global stratification)

**Not in this folder:** gate30 (`K0<30` lift), Prefer-TIE judge v1 as primary, `max(K0,K3)`, old IR ksup batteries, adaptive_k_v2 / simple_adaptive.

## Layout

```
residual_k3_workspace/
  README.md                 (this file)
  METHOD.md                 short method card
  bge_m3_cache.json         rerank cache (copied; writable)
  k_budgets/                per-query K3 tables
  scripts/                  runners pointed at this workspace
  results/
    answers/{residual_k3_rr,fixed_10_rr,fixed_100_rr,fixed_300_rr}/{ap_news,podcast,ect_qa}/
    judgments/*__judge_v2.jsonl   (ungated residual vs fixed only)
    SUMMARY_*.md, JUDGE_PROMPT_V2.txt, budget/roster/flat csvs
```

Self-contained data (copied into this workspace):
- `benchmarkqed/` — `.env`, `embeddings/`, and query packs for `ap_news` / `podcast` / `ect_qa`
- `data/` — raw chunks for the same three corpora (~587 MB)

Not copied (still only under repo `benchmarkqed/` / `data/`): triviaqa, asqa, relevance_annotations, qasper, arxiv, multihop_rag, and the old numbered experiment scripts (~3+ GB of unrelated archives).

## Scripts

| Script | Role |
|--------|------|
| `compute_residual_k3_new.py` | Recompute K3 → `k_budgets/` |
| `run_aq_residual_k3.py` | AP/Podcast generate residual answers (+ legacy judge v1) |
| `run_aq_ect_residual_vs_fixed.py` | ECT generate residual + fixed answers |
| `run_aq_ect_residual_k3_judge_v2.py` | ECT judge v2 |
| `run_aq_ap_podcast_judge_v2.py` | AP/Podcast judge v2 |
| `judge_v2.py` / probes / `diag_fixed100.py` | helpers |

All runners use `OUT = residual_k3_workspace/results` and `RES_CSV = k_budgets/per_query_k3.csv`.

## Canonical summaries

- `results/SUMMARY_ect_residual_k3_v2.md`
- `results/SUMMARY_ap_podcast_v2.md`

## Where the old stuff is

Frozen (do not extend for mainline):
- `analysis/ksup_rerank_ir_20260919/` — full prior IR + AQ dump, including gate30 + Prefer-TIE
- `analysis/adaptive_k_v2/`, `analysis/simple_adaptive_20260921/`
- `scripts/` at repo root — originals; prefer copies under this workspace

## Next experiments (suggested)

Non-inferiority + token savings significance on existing judge-v2 jsonl; then matched-budget fixed-K at mean K3 per corpus.
