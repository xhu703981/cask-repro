# Artifacts

`_FULL_FILE_MANIFEST.tsv` lists every file in the working folder that this git snapshot did not include, plus the small files that were copied. 31002 files, 3.895 GiB.

The download column is empty. Hosting is not chosen. A Zenodo deposit can hold `results/gte_mainline` and the embedding directories as one versioned archive. A Hugging Face dataset can hold the embedding matrices and the AutoQ packs. GitHub Releases can hold `bge_m3_cache.json` and `caches/bge_m3_rerank_gte_top350.json`, about 10 MB each. Pick one later and fill the download column.

## Directory totals

| Directory | Files | Size (MB) | Download |
|---|---:|---:|---|
| `results/gte_mainline` | 29247 | 2844.1 |  |
| `data/ap_news` | 10 | 333.2 |  |
| `data/podcast` | 14 | 248.1 |  |
| `benchmarkqed/podcast` | 420 | 94.3 |  |
| `results/podcast_window_pooling_pilot` | 6 | 60.3 |  |
| `benchmarkqed/embeddings` | 33 | 50.1 |  |
| `benchmarkqed/ect_qa` | 25 | 41.8 |  |
| `results/graphrag_bench` | 4 | 26.5 |  |
| `results/answers` | 148 | 24.4 |  |
| `results/multihop_rag` | 2 | 20.6 |  |
| `results/nfcorpus` | 3 | 17.5 |  |
| `benchmarkqed/ap_news` | 349 | 16.7 |  |
| `embeddings_bge-m3/ect_qa_doc_emb.npy` | 1 | 12.3 |  |
| `embeddings_gte-large-en-v1.5/ect_qa_doc_emb.npy` | 1 | 12.3 |  |
| `embeddings_qwen3-embedding-0.6b/ect_qa_doc_emb.npy` | 1 | 12.3 |  |
| `embeddings_bge-m3/ap_news_doc_emb.npy` | 1 | 11.9 |  |
| `embeddings_gte-large-en-v1.5/ap_news_doc_emb.npy` | 1 | 11.9 |  |
| `embeddings_qwen3-embedding-0.6b/ap_news_doc_emb.npy` | 1 | 11.9 |  |
| `caches/bge_m3_rerank_gte_top350.json` | 1 | 10.6 |  |
| `bge_m3_cache.json` | 1 | 10.5 |  |
| `embeddings_gte-multilingual-base/ect_qa_doc_emb.npy` | 1 | 9.2 |  |
| `embeddings_jina-v2-base-en/ect_qa_doc_emb.npy` | 1 | 9.2 |  |
| `embeddings_gte-multilingual-base/ap_news_doc_emb.npy` | 1 | 8.9 |  |
| `embeddings_jina-v2-base-en/ap_news_doc_emb.npy` | 1 | 8.9 |  |
| `tmp/pdfs` | 28 | 7.3 |  |
| `embeddings_bge-m3/podcast_doc_emb.npy` | 1 | 7.1 |  |
| `embeddings_gte-large-en-v1.5/podcast_doc_emb.npy` | 1 | 7.1 |  |
| `embeddings_qwen3-embedding-0.6b/podcast_doc_emb.npy` | 1 | 7.1 |  |
| `results/podcast_autoq_full_filtered` | 32 | 7.0 |  |
| `data/ect_qa` | 2 | 5.7 |  |
| `embeddings_gte-multilingual-base/podcast_doc_emb.npy` | 1 | 5.4 |  |
| `embeddings_jina-v2-base-en/podcast_doc_emb.npy` | 1 | 5.4 |  |
| `result for paper/08_hybrid_no_reranker` | 9 | 3.4 |  |
| `result for paper/16_subcorpus` | 9 | 3.1 |  |
| `result for paper/12_reviewer_checks` | 16 | 2.9 |  |
| `results/judgments` | 38 | 1.5 |  |
| `result for paper/07_per_query` | 12 | 1.4 |  |
| `scripts/__pycache__` | 45 | 1.4 |  |
| `results/ab_rag_traces` | 85 | 0.9 |  |
| `results/ab_rag_traces_paper_default_K15` | 23 | 0.1 |  |

## Files of at least 5 MB

| Size (MB) | Path | Produced or consumed by | Download |
|---:|---|---|---|
| 780.0 | `results/gte_mainline/relevance_annotations/full_top500_remaining/request_manifest.jsonl` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 492.8 | `results/gte_mainline/relevance_annotations/full_top500_remaining/annotations.jsonl` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 466.0 | `results/gte_mainline/relevance_annotations/full_top500_remaining/annotations.csv` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 300.4 | `data/ap_news/sentence_embeddings.npy` | Sentence embeddings for archived pilots. Not an input of `cask estimate`. |  |
| 221.2 | `data/podcast/sentence_embeddings.npy` | Sentence embeddings for archived pilots. Not an input of `cask estimate`. |  |
| 156.6 | `results/gte_mainline/relevance_annotations/pilot_top500_stratified/request_manifest.jsonl` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 99.5 | `results/gte_mainline/relevance_annotations/pilot_top500_stratified/annotations.jsonl` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 94.1 | `results/gte_mainline/relevance_annotations/pilot_top500_stratified/annotations.csv` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 60.0 | `results/podcast_window_pooling_pilot/paragraph_window_embeddings.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 17.8 | `data/ap_news/text_unit_embeddings.npy` | See `_FULL_FILE_MANIFEST.tsv`. |  |
| 14.2 | `results/nfcorpus/gte_doc_emb.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 13.2 | `benchmarkqed/ect_qa/autoq_output/text_units.parquet` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 12.3 | `benchmarkqed/podcast/autoq_full_raw/text_units.parquet` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 12.3 | `benchmarkqed/podcast/autoq_pilot_raw/text_units.parquet` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 12.3 | `embeddings_qwen3-embedding-0.6b/ect_qa_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 12.3 | `embeddings_gte-large-en-v1.5/ect_qa_doc_emb.npy` | Primary encoder matrices. Consumed by `cask estimate` and by `archive/legacy_scripts/cask_ablation.py`. Produced by an embedding run that is not in this tree. |  |
| 12.3 | `embeddings_bge-m3/ect_qa_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 12.3 | `benchmarkqed/embeddings/ect_qa_doc_emb.npy` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 11.9 | `embeddings_qwen3-embedding-0.6b/ap_news_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 11.9 | `embeddings_gte-large-en-v1.5/ap_news_doc_emb.npy` | Primary encoder matrices. Consumed by `cask estimate` and by `archive/legacy_scripts/cask_ablation.py`. Produced by an embedding run that is not in this tree. |  |
| 11.9 | `embeddings_bge-m3/ap_news_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 11.9 | `benchmarkqed/embeddings/ap_news_doc_emb.npy` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 11.8 | `results/multihop_rag/gte_doc_emb.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 11.5 | `results/gte_mainline/relevance_annotations/agreement_gpt-4.1/annotations.jsonl` | LLM relevance labels for the GTE top 500. Consumed by retrieval F1, ablation, and annotation agreement. Produced by the annotation runners. |  |
| 10.7 | `data/podcast/text_unit_embeddings.npy` | See `_FULL_FILE_MANIFEST.tsv`. |  |
| 10.6 | `caches/bge_m3_rerank_gte_top350.json` | Reranker score cache. Consumed by answer generation and by the ablation's F1. Produced by a bge-reranker pass. |  |
| 10.5 | `bge_m3_cache.json` | Reranker score cache. Consumed by answer generation and by the ablation's F1. Produced by a bge-reranker pass. |  |
| 9.7 | `benchmarkqed/embeddings/arxiv_doc_emb.npy` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 9.3 | `benchmarkqed/podcast/autoq_full_raw/context/activity_context_full.json` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 9.2 | `embeddings_jina-v2-base-en/ect_qa_doc_emb.npy` | Jina matrices. The experiment decision excludes Jina from the paper. Not an input of the new CLI. |  |
| 9.2 | `embeddings_gte-multilingual-base/ect_qa_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 9.0 | `benchmarkqed/ect_qa/input/text_units.csv` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 8.9 | `embeddings_jina-v2-base-en/ap_news_doc_emb.npy` | Jina matrices. The experiment decision excludes Jina from the paper. Not an input of the new CLI. |  |
| 8.9 | `embeddings_gte-multilingual-base/ap_news_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 8.9 | `results/graphrag_bench/novel_doc_emb.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 8.9 | `benchmarkqed/podcast/autoq_full_raw/data_global_questions/candidate_questions.json` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 8.8 | `results/multihop_rag/gte_query_emb.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 8.1 | `results/graphrag_bench/medical_query_emb.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 7.9 | `results/graphrag_bench/novel_query_emb.npy` | Other experiment output named in the manifest. See the second path component. |  |
| 7.3 | `benchmarkqed/embeddings/stackexchange_cv_doc_emb.npy` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 7.2 | `data/podcast/text_units.parquet` | Chunk text and document ids. Consumed by the shipped-budget command, which uses between-document b. The paper formula does not read it. |  |
| 7.1 | `embeddings_qwen3-embedding-0.6b/podcast_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 7.1 | `embeddings_gte-large-en-v1.5/podcast_doc_emb.npy` | Primary encoder matrices. Consumed by `cask estimate` and by `archive/legacy_scripts/cask_ablation.py`. Produced by an embedding run that is not in this tree. |  |
| 7.1 | `embeddings_bge-m3/podcast_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
| 7.1 | `benchmarkqed/embeddings/podcast_doc_emb.npy` | Question packs or older eval dumps that were large enough to list. The small JSON packs are already in git. |  |
| 6.6 | `data/ap_news/text_units.parquet` | Chunk text and document ids. Consumed by the shipped-budget command, which uses between-document b. The paper formula does not read it. |  |
| 5.4 | `embeddings_jina-v2-base-en/podcast_doc_emb.npy` | Jina matrices. The experiment decision excludes Jina from the paper. Not an input of the new CLI. |  |
| 5.4 | `embeddings_gte-multilingual-base/podcast_doc_emb.npy` | Robustness encoder matrices. Consumed by `archive/legacy_scripts/embedding_common_component_k_significance.py`. |  |
