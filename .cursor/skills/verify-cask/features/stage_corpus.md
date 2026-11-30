# Corpus stage

## Sub-features

- Load each corpus's passage table, query packs, and sentence map.
- Record which cut produced the retrieval passages, and which cut is only AutoQ question generation.

## How to get to it (user POV)

The passage tables are the parquet files named in `configs/corpora.yaml`. The query packs are the JSON files under `benchmarkqed/`. The command is `python -m cask corpus --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask corpus --config configs/primary_pipeline.yaml --dry-run
```

The text names each corpus, each query pack, and each sentence map as present or MISSING. It ends with `files_written: none` and `network_calls: no`. A real `python -m cask pipeline` exits 2 while the parquet files are missing and writes nothing.

## Gotchas

AP News and Podcast retrieval rows are the GraphRAG / BenchmarkQED `text_units.parquet` files (600-token windows, 100-token overlap). This stage reads them and does not rechunk them. The GraphRAG package version is not in this tree. Podcast `settings_autoq_*.yaml` lines 1-4 set `o200k_base` 600/100 for a diagnostic question run. AP News has no `settings_autoq.yaml`. Earnings-call retrieval rows use tiktoken `cl100k_base`, window 600, no overlap, tails under 100 tokens merged or dropped (`chunk_text`, from `ingest_mhrag_ect.py` lines 14-16 and 23-50). `benchmarkqed/ect_qa/settings_autoq.yaml` lines 1-4 are AutoQ's internal cut for questions. `sentence_doc_map` for earnings calls is null.
