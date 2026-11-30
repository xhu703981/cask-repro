# Retrieval F1

## Sub-features

- Read the shipped files under `results/paper/02_retrieval_metrics` with `python -m cask show --experiment 02_retrieval_metrics`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 02_retrieval_metrics --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/02_retrieval_metrics`. Regeneration is `python archive/legacy_scripts/cask_ablation.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 02_retrieval_metrics --dry-run
.venv/bin/python -m cask show --experiment 02_retrieval_metrics
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

No script writes results/paper/02_retrieval_metrics/summary.csv by that path. cask_ablation.py reads the top-500 annotation jsonl under results/gte_mainline and the rerank cache. Historical script: `archive/legacy_scripts/cask_ablation.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
