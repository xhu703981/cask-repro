# Open questions

## Resolved

1. `max_tokens` 8192, the judge cut of 12000 characters, and the context cut of 3800000 characters stay. Kept by author decision, matches original runs. They are explicit in `configs/generation_script.yaml` and `configs/evaluation.yaml`. `configs/generation.yaml` still leaves `max_tokens` null because the manuscript does not state an output cap. The pipeline reads the script file.

2. Large artifacts are not hosted. Datasets are third-party and come from their original sources. Embeddings are regenerable with the pipeline. `ARTIFACTS.md` says so. The download column stays empty.

3. Earnings-call chunks use tiktoken `cl100k_base`, window 600, no overlap, tails under 100 tokens merged when the merge still fits and dropped otherwise. Evidence: parent `scripts/ingest_mhrag_ect.py` lines 14-16 and 23-50, and `paper_cask/main_revised.tex` line 163 for the window rule. `src/cask/corpus.py` `chunk_text` follows that function. The script does not pin a tiktoken version.

4. TAA-k is https://github.com/37-ailab/TAA-k at `69dff2557ca0eb4f098cc0f051401b87cfb2a807` (`work_git_heads.tsv`). The parent checkout matches the vendored files. `TAA-k.py` differed only by CRLF, so there is no content patch.

5. Adaptive-k is https://github.com/megagonlabs/adaptive-k-retrieval at `fc86f12d7786cc68e7bd21885457c06e07c7a38c`. The parent zip did not include that tree, so `third_party/adaptive-k-retrieval/retriever.py` is the upstream file and there is no local patch. The paper rule is the largest gap in the top 90 percent plus a buffer of 5 (appendix `app:baselines`). That is `find_threshold_largest_gap` lines 196-226 and `adaptive_retrieve` lines 545-558. The pipeline runs the numpy form with `ignore_extreme: 0.0`, `ignore_extreme_tail: 0.1`, and `retrieve_more: 5`.

6. AB-RAG and DynamicRAG are not in the paper. They are removed from `src/cask`, the baseline config, and `third_party`. `archive/legacy_scripts/compute_dynamicrag_k.py` lines 1-28 say the DynamicRAG adapter is a budget-only stub and does not load weights. The question-only LLM numbers in the robustness section stay as experiment `13_llm_k_baseline` (lines 445-446 and appendix line 523). That call is not one of the seven baselines and is not in the pipeline.

7. NFCorpus is not in the manuscript. Its tables moved to `archive/not_in_paper/17_nfcorpus/`.

8. K is computed from full-corpus dense cosine, then the reranked list is sliced to K. The manuscript line 185 and the sentence "Every method cuts the same reranked 350-candidate list" (line 192) are that split. `k_scores: dense_full_corpus` and `context_order: reranked_pool` record it.

## Still open

1. The manuscript uses `K_hat = max(1, ceil(T^2 * S_T))` and all-pairs `b`. The shipped file `results/paper/00_key_tables/gte_budgets_360.csv` matches `S_T * 3037 / N` with between-document `b`, then a cut at 350. Which command should be treated as the reproduction of the budget table?

2. No script writes `results/paper/00_key_tables/gte_budgets_360.csv`. `cask_ablation.py` only checks it. The same gap holds for `02_retrieval_metrics/summary.csv`, the files under `06_top350_correction/`, and the assembly of `07_per_query/`.

3. `paper_significance_and_mixture.py` writes `results/gte_mainline/paper_analysis/`, not `results/paper/03_answer_quality`, `04_token_cost`, or `05_traffic_mixture`. `summarize_embedding_k_robustness.py` writes `results/embedding_model_robustness/`. Was `results/paper/` copied by hand?

4. `hybrid_no_reranker_full.py` writes `results/gte_mainline/hybrid_no_reranker_full/`. The paper folder is `results/paper/08_hybrid_no_reranker/`. The copy step is not in the tree.

5. Archived estimators use `max(sigma, 1e-10)` and `max(norm, 1e-12)`. `src/cask` raises instead. Is a failure on a zero row or a zero sigma acceptable?

6. Surprise and TAA-k adapters clip K to `[1, 300]` after the pool. The appendix describes the rules and the 350 pool, and says the estimator cap of 300 was removed from CASK. `k_clip: 300` remains explicit for those baselines. Should a rerun drop it?

7. AP News and Podcast chunk encoding is not named. Candidates:
   - Manuscript line 163: 600-token chunks with 100-token overlap, distributed with GraphRAG and BenchmarkQED. No encoding name.
   - Protocol `archive/residual_k3/docs/EXPERIMENT_PROTOCOL_mainline.md` lines 19-20: the same 600/100 recipe. AP News `n_tokens` median and max are 600. Podcast median 618 and max 623, which the protocol says differs slightly from cl100k.
   - Parent `scripts/prep_autoq_new_corpora.py` line 18 sets AutoQ `encoding.model_name` to `o200k_base` with chunk size 600 and overlap 100. Protocol line 31 says that setting is AutoQ's internal cut for question generation, not the passage table.
   - No AP News or Podcast chunker is in the parent `scripts/` directory. `configs/corpora.yaml` leaves their tokenizer as `unknown`.

8. `sentence_doc_map.json` has no writer in the tree or in the parent scripts.

9. The early protocol says one Podcast query has no residual answer, so some answer-quality comparisons have 359 rows. The shipped CASK tables have 360 rows. Confirm the missing query was filled before those tables.

10. Jina embeddings are in the manifest and are excluded by `archive/paper_drafts/EXPERIMENT_DECISIONS.md`. The paper's four encoders are GTE, BGE-M3, gte-multilingual-base, and Qwen3 (Table `tab:emb`). e5 is in the old script's model dict and is not in that table.

11. `paper_cask/main_revised.tex` is the manuscript in this tree. `results/paper/CLAUDE_PAPER_HANDOFF.md` still names `paper_cask/main.tex`.

12. `hybrid_no_reranker_full.py` did not pin rank-bm25. `requirements.txt` pins `rank-bm25==0.2.2`.

13. The old embedding loader called `torch.cuda.set_per_process_memory_fraction(0.7)`. That machine cap is not in `src/cask`. CUDA half precision and the GTE v1.5 RoPE rebuild are.

14. The evaluate stage writes `retrieval_summary.csv`. The shipped directory `results/paper/02_retrieval_metrics/` contains `ir_f1_significance.csv`, `k_oracle_alignment.csv`, `paired_f1_deltas.csv`, and `summary.csv`. `overwrite_shipped` is false, so a run does not replace them.
