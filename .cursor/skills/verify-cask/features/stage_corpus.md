# Corpus stage

## Sub-features

- Load each corpus's passage table, query packs, and sentence map.
- Record the chunk recipe. When the tokenizer is unknown, leave the passage table unchanged.

## How to get to it (user POV)

The passage tables are the parquet files named in `configs/corpora.yaml`. The query packs are the JSON files under `benchmarkqed/`. The command is `python -m cask corpus --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask corpus --config configs/primary_pipeline.yaml --dry-run
```

The text names each corpus, each query pack, and each sentence map as present or MISSING. It ends with `files_written: none` and `network_calls: no`. A real `python -m cask pipeline` exits 2 while the parquet files are missing and writes nothing.

## Gotchas

Earnings calls use tiktoken `cl100k_base`, a 600-token window, no overlap, and a tail under 100 tokens merged or dropped (`chunk_text` in `src/cask/corpus.py`, from the parent script `ingest_mhrag_ect.py` lines 14-16 and 23-50). AP News and Podcast are 600/100 in the manuscript line 163. Their encoding is not named. See `docs/OPEN_QUESTIONS.md`. `sentence_doc_map` for earnings calls is null.
