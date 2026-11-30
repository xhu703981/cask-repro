# Formula ablation

## Sub-features

- Read the shipped files under `results/paper/11_ablation` with `python -m cask show --experiment 11_ablation`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 11_ablation --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/11_ablation`. Regeneration is `python archive/legacy_scripts/cask_ablation.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 11_ablation --dry-run
.venv/bin/python -m cask show --experiment 11_ablation
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Offline. Needs GTE embeddings, the rerank cache, and the top-500 labels. Writes results/paper/11_ablation. The script applies min(K, 350) to every variant, including the paper formula. Historical script: `archive/legacy_scripts/cask_ablation.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
