# Pipeline

## Sub-features

- Chain corpus, embed, retrieve, CASK, generate, and evaluate.
- Resume a query that already has a row in `budgets.jsonl`.
- `--dry-run` resolves every path and model id and writes nothing.

## How to get to it (user POV)

The chain config is `configs/primary_pipeline.yaml`. The command is `python -m cask pipeline --config configs/primary_pipeline.yaml --dry-run`. `make pipeline` runs that dry-run.

## Driving it with the CLI

```
.venv/bin/python -m cask pipeline --config configs/primary_pipeline.yaml --dry-run
.venv/bin/python -m cask smoke --evidence "$WORK/smoke_evidence.json"
```

The dry-run prints every stage and ends with `files_written: none` and `network_calls: no`. Smoke runs the same chain on eight synthetic passages with stub embeddings and stub replies. The evidence file records `pipeline_k_hat_exceeds_pool` and `network_connect_attempts` 0.

## Gotchas

`run_dir` in the smoke config is null. The command must pass `--run-dir`. The primary config's run directory is `results/runs/primary`. A dry-run does not create it. A real primary run exits 2 while the passage tables are missing. The smoke replies and `smoke_selected_k` exist only in `configs/fixtures/smoke/`. They are not inherited by the primary config.
