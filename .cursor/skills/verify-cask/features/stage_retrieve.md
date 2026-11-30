# Retrieve stage

## Sub-features

- Dense retrieval of the top-350 pool, then the BGE reranker.
- Hybrid BM25 plus dense with reciprocal rank fusion.
- Baselines: Adaptive-k, TAA-k, Surprise, Self-Route, and Fixed-10/100/300.

## How to get to it (user POV)

The pool, the reranker, and the fusion weights are in `configs/primary_pipeline.yaml`. Baseline parameters are in `configs/baselines.yaml`. The command is `python -m cask retrieve --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask retrieve --config configs/primary_pipeline.yaml --dry-run
```

The text names the pool 350, `BAAI/bge-reranker-v2-m3`, the RRF constant 60, and each baseline. It ends with `files_written: none` and `network_calls: no`.

## Gotchas

Surprise and TAA-k load functions from `third_party/taa-k` by parsing the file. They do not import that package, because the package imports a client at import time. Adaptive-k follows `find_threshold_largest_gap` and the buffer of 5 in `third_party/adaptive-k-retrieval/retriever.py`. The numpy function is what the pipeline runs. The seven budgets are the ones in `paper_cask/main_revised.tex` lines 187-194 and appendix `app:baselines`.
