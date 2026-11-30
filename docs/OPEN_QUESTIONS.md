# Open questions

1. The manuscript uses `K_hat = max(1, ceil(T^2 * S_T))` and all-pairs `b`. The shipped file `results/paper/00_key_tables/gte_budgets_360.csv` matches `S_T * 3037 / N` with between-document `b`, then a cut at 350. Which command should be treated as the reproduction of Table 1?

2. No script writes `results/paper/00_key_tables/gte_budgets_360.csv`. `cask_ablation.py` only checks it. The same gap holds for `02_retrieval_metrics/summary.csv`, the files under `06_top350_correction/`, and the assembly of `07_per_query/`.

3. `paper_significance_and_mixture.py` writes `results/gte_mainline/paper_analysis/`, not `results/paper/03_answer_quality`, `04_token_cost`, or `05_traffic_mixture`. `summarize_embedding_k_robustness.py` writes `results/embedding_model_robustness/`. Was `results/paper/` copied by hand?

4. `hybrid_no_reranker_full.py` writes `results/gte_mainline/hybrid_no_reranker_full/`. The paper folder is `results/paper/08_hybrid_no_reranker/`. The copy step is not in the tree.

5. Generation requests in the archived runners set `max_tokens=8192`. The paper states temperature 0 and does not state an output cap. `configs/generation.yaml` leaves `max_tokens` null. Should a rerun send 8192?

6. Archived judges cut each answer to 12000 characters before the prompt. The paper does not mention that cut. The new stub does not cut text. Did the shipped judgments use the cut?

7. Archived estimators use `max(sigma, 1e-10)` and `max(norm, 1e-12)`. `src/cask` raises instead. Is a failure on a zero row or a zero sigma acceptable?

8. Taguchi, Surprise, and TAA-k adapters still clip K to `[1, 300]` after selecting a pool. The paper text describes the gap rule, the top-350 pool for Surprise and TAA-k, and the removal of the 300 estimator cap. Should a rerun keep the 300 clip on those baselines?

9. Surprise and TAA-k are the pinned files in `third_party/taa-k`. DynamicRAG's prompt and id parser are `third_party/DynamicRAG/inference.py`. AB-RAG is fetched by `scripts/fetch_third_party.sh` into `third_party/checkouts/` and is not called until `ab_rag.schedule` is set. The snapshot did not record the checkout commit used for the paper tables. The pins are the commits named in `third_party/pins.lock`.

14. The chunk producer for AP News and Podcast is not in the tree. `configs/corpora.yaml` sets their tokenizer to `unknown`, so the corpus stage does not rebuild chunks. `sentence_doc_map.json` has no writer in the tree. ECT-QA's recipe is `cl100k_base`, window 600, overlap 0, from the 2026-09-27 protocol. `ingest_mhrag_ect.py` is absent.

15. The TAA-k pin is commit `69dff2557ca0eb4f098cc0f051401b87cfb2a807` on the default branch at the time of this checkout. It is not a commit recorded next to the paper tables.

16. `configs/baselines.yaml` leaves `dynamicrag.selected_model` null. A real run raises until it is `gasolsun/DynamicRAG-7B` or `gasolsun/DynamicRAG-8B`. The pipeline builds the vendored prompt and parses bracketed ids. It does not load the weights.

17. `ab_rag.schedule` is null. The paper config records both the upstream schedule and the archived project-scale schedule and does not choose. Even after a schedule is set, `ab_rag_k` raises until something calls the checkout's own loop. Confidence is not reimplemented. The smoke fixture sets `smoke_selected_k` so the stub chain has a number. That key is not in the paper config.

18. K is computed from full-corpus dense cosine, then the reranked list is sliced to K. `k_scores: dense_full_corpus` and `context_order: reranked_pool` record that. Confirm the paper run should not recompute K on reranker scores.

19. `configs/generation.yaml` leaves `max_tokens` null. The pipeline reads `configs/generation_script.yaml`, where `max_tokens` is 8192, the separator is the runner's join, and `context_char_limit` is 3800000. Which file should a paper rerun use?

20. The reranker `max_length` 8192 in `configs/primary_pipeline.yaml` is the library default the old script left unset. Self-route uses `route_max_context_chars` 120000 and `route_max_tokens` 512 from the adapter runner. LLM-K uses `max_tokens` 16.

21. `hybrid_no_reranker_full.py` did not pin rank-bm25. `requirements.txt` now pins `rank-bm25==0.2.2`.

22. `e5-large-v2` and `jina-v2-base-en` are in the old embedding script's model dict. They are not in `configs/embeddings.yaml`. Jina stays out per the experiment decision. Confirm e5 stays out as well.

23. The old embedding loader called `torch.cuda.set_per_process_memory_fraction(0.7)`. That machine cap is not in `src/cask`. CUDA half precision is. See item 24.

24. The GTE v1.5 loader in `src/cask/embed.py` rebuilds the RoPE buffers the way `embedding_swap_k_selection.py` does, then moves the model to CUDA and casts it to half precision when CUDA is available. The old call `torch.cuda.set_per_process_memory_fraction(0.7)` is still omitted. That was a machine cap.

25. The evaluate stage writes `retrieval_summary.csv`. The shipped directory `results/paper/02_retrieval_metrics/` contains `ir_f1_significance.csv`, `k_oracle_alignment.csv`, `paired_f1_deltas.csv`, and `summary.csv`. `overwrite_shipped` is false, so a run does not replace them. Whether the new columns match those files is open.

26. Adaptive-k in `src/cask/baselines.py` is the largest-gap rule from `archive/legacy_scripts/compute_taguchi_k.py`. The vendored `Adaptive-k.py` uses `_maxdiff_topn`, which has no tail ignore and no `retrieve_more`. The pipeline uses the local rule. Confirm that is the paper baseline.

10. Hosting for the files in `_FULL_FILE_MANIFEST.tsv` is undecided. Options are in `ARTIFACTS.md`.

11. The early protocol says one Podcast query has no residual answer, so some answer-quality comparisons have 359 rows. The shipped CASK tables have 360 rows. Confirm the missing query was filled before those tables.

12. Jina embeddings are in the manifest and are excluded by `paper/EXPERIMENT_DECISIONS.md`, now at `archive/paper_drafts/EXPERIMENT_DECISIONS.md`. Confirm Jina stays out of the reproduction set.

13. `paper_cask/main_revised.tex` is the manuscript in this tree. `results/paper/CLAUDE_PAPER_HANDOFF.md` still names `paper_cask/main.tex`.
