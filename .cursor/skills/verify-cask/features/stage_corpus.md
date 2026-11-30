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

The AP News and Podcast tokenizer is `unknown`. The stage prints the recipe and does not rebuild chunks. `sentence_doc_map` for ECT-QA is null in the config. No script in this tree writes those maps. Historical loaders live in `archive/legacy_scripts/` and are not imported.
