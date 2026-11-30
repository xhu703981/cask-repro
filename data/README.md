# Data

The clone contains the small query and map files below. The parquet chunks and the embedding matrices are listed in `ARTIFACTS.md` and are not in the git tree. Download location is not chosen yet.

## Files in the clone

| Path | Bytes | Role |
|---|---:|---|
| `data/ap_news/global_subset_100.csv` | 169,246 | A 100-row AP News subset from the working folder. Not the 120-question AutoQ pack. |
| `data/ap_news/sentence_doc_map.json` | 567,507 | Sentence to document map. |
| `data/podcast/queries_100.csv` | 176,844 | A 100-row Podcast query file. Not the 120-question AutoQ pack. |
| `data/podcast/queries_natural_50.csv` | 6,656 | Fifty natural Podcast queries. |
| `data/podcast/sentence_doc_map.json` | 411,956 | Sentence to document map. |

The 120-question packs used by the paper are in the clone:

- `benchmarkqed/ap_news/queries/{data_local,activity_local,data_global,activity_global}.json`
- `benchmarkqed/podcast/queries/` with the same four names
- `benchmarkqed/ect_qa/queries/` with the same four names

`benchmarkqed/podcast/autoq_full_filtered/` and `autoq_pilot_*` are diagnostic packs. The protocol says they are not the main table. `benchmarkqed/*/eval/` and `benchmarkqed/*/answers/` are older run outputs, including `podcast/eval/_cap800_backup`, a named cap-800 dump. That cap is not a CASK default.

## Files the estimators read, absent from the clone

| Path | Manifest size | Consumed by |
|---|---:|---|
| `data/ap_news/text_units.parquet` | 6.61 MB | Between-document `b`, chunk text, token counts. |
| `data/podcast/text_units.parquet` | 7.16 MB | Same. |
| `data/ect_qa/text_units.parquet` | 4.37 MB | Same. |
| `data/ap_news/sentence_embeddings.npy` | 300.35 MB | Sentence-level pilots in the archived scripts. |
| `data/podcast/sentence_embeddings.npy` | 221.21 MB | Same. |
| `data/ect_qa/native_questions.json` | 1.36 MB | Present in the manifest. The protocol says the paper uses AutoQ questions, not this file. |
| `embeddings_gte-large-en-v1.5/` | 32.7 MB | Primary K estimates. One document matrix and four query matrices per corpus. |
| `embeddings_bge-m3/` | 32.7 MB | Embedding robustness. |
| `embeddings_gte-multilingual-base/` | 24.5 MB | Embedding robustness. |
| `embeddings_qwen3-embedding-0.6b/` | 32.7 MB | Negative sensitivity result. |
| `embeddings_jina-v2-base-en/` | 24.5 MB | Computed in the working folder. The experiment decision excludes Jina from the paper. |
| `caches/bge_m3_rerank_gte_top350.json` | 10.58 MB | Reranker scores for the GTE top 350. |
| `bge_m3_cache.json` | 10.55 MB | Earlier rerank cache keyed by `corpus|qtype|question_id|chunk_idx`. |

The paper formula does not need `text_units.parquet`. The shipped-budget command does, because its `b` drops same-document pairs. Both commands need the embedding matrices and the AutoQ JSON files.
