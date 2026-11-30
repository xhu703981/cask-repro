# Retrieve stage

## Sub-features

- Dense retrieval of the top-350 pool, then the BGE reranker.
- Hybrid BM25 plus dense with reciprocal rank fusion.
- Baselines: fixed K, self-route, Surprise, Adaptive-k, TAA-k, AB-RAG, DynamicRAG, and LLM-K.

## How to get to it (user POV)

The pool, the reranker, and the fusion weights are in `configs/primary_pipeline.yaml`. Baseline parameters are in `configs/baselines.yaml`. The command is `python -m cask retrieve --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask retrieve --config configs/primary_pipeline.yaml --dry-run
```

The text names the pool 350, `BAAI/bge-reranker-v2-m3`, the RRF constant 60, and each baseline. It ends with `files_written: none` and `network_calls: no`.

## Gotchas

Surprise and TAA-k load functions from `third_party/taa-k` by parsing the file. They do not import that package, because the package imports a client at import time. Adaptive-k is the largest-gap rule from the archived taguchi script, not `_maxdiff_topn` in the vendored Adaptive-k file. AB-RAG's `schedule` is null, so a real primary run raises before calling the checkout. DynamicRAG's `selected_model` is null for the same reason. The smoke fixture sets both so the stub chain can finish, and it records that the weights were not loaded.
