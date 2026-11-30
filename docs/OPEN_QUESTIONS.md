# Open questions

1. The manuscript uses `K_hat = max(1, ceil(T^2 * S_T))` and all-pairs `b`. The shipped file `results/paper/00_key_tables/gte_budgets_360.csv` matches `S_T * 3037 / N` with between-document `b`, then a cut at 350. Which command should be treated as the reproduction of Table 1?

2. No script writes `results/paper/00_key_tables/gte_budgets_360.csv`. `cask_ablation.py` only checks it. The same gap holds for `02_retrieval_metrics/summary.csv`, the files under `06_top350_correction/`, and the assembly of `07_per_query/`.

3. `paper_significance_and_mixture.py` writes `results/gte_mainline/paper_analysis/`, not `results/paper/03_answer_quality`, `04_token_cost`, or `05_traffic_mixture`. `summarize_embedding_k_robustness.py` writes `results/embedding_model_robustness/`. Was `results/paper/` copied by hand?

4. `hybrid_no_reranker_full.py` writes `results/gte_mainline/hybrid_no_reranker_full/`. The paper folder is `results/paper/08_hybrid_no_reranker/`. The copy step is not in the tree.

5. Generation requests in the archived runners set `max_tokens=8192`. The paper states temperature 0 and does not state an output cap. `configs/generation.yaml` leaves `max_tokens` null. Should a rerun send 8192?

6. Archived judges cut each answer to 12000 characters before the prompt. The paper does not mention that cut. The new stub does not cut text. Did the shipped judgments use the cut?

7. Archived estimators use `max(sigma, 1e-10)` and `max(norm, 1e-12)`. `src/cask` raises instead. Is a failure on a zero row or a zero sigma acceptable?

8. Taguchi, Surprise, and TAA-k adapters still clip K to `[1, 300]` after selecting a pool. The paper text describes the gap rule, the top-350 pool for Surprise and TAA-k, and the removal of the 300 estimator cap. Should a rerun keep the 300 clip on those baselines?

9. Surprise and TAA-k import `third_party/taa-k`, which is not in this snapshot. AB-RAG and DynamicRAG import checkouts that are also absent. Where should those trees live?

10. Hosting for the files in `_FULL_FILE_MANIFEST.tsv` is undecided. Options are in `ARTIFACTS.md`.

11. The early protocol says one Podcast query has no residual answer, so some answer-quality comparisons have 359 rows. The shipped CASK tables have 360 rows. Confirm the missing query was filled before those tables.

12. Jina embeddings are in the manifest and are excluded by `paper/EXPERIMENT_DECISIONS.md`, now at `archive/paper_drafts/EXPERIMENT_DECISIONS.md`. Confirm Jina stays out of the reproduction set.

13. `paper_cask/main_revised.tex` is the manuscript in this tree. `results/paper/CLAUDE_PAPER_HANDOFF.md` still names `paper_cask/main.tex`.
