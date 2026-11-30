# Embed stage

## Sub-features

- Resolve the four embedding models used in the paper, including the Hugging Face id and the revision.
- Cache one document matrix and one query matrix per corpus and question type. The cache directory is gitignored.

## How to get to it (user POV)

Model ids are in `configs/embeddings.yaml`. The command is `python -m cask embed --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask embed --config configs/primary_pipeline.yaml --dry-run
```

The text lists `gte-large-en-v1.5`, `bge-m3`, `gte-multilingual-base`, and `qwen3-embedding-0.6b`, each revision, and each matrix path. It does not import `sentence_transformers` and it does not download weights.

## Gotchas

A real encode needs `sentence_transformers` and the model weights. Those are not in `requirements.txt`. The smoke pipeline uses `backend: stub` and a `shared_component` so the synthetic vectors have a mean cosine inside (0, 1). That stub is not a paper embedding. e5 and Jina are in the old script's model dict and are not in this config. The old loader's GPU memory fraction of 0.7 is not copied.
