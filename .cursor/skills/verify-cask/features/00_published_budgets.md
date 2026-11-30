# Shipped GTE budgets

## Sub-features

- Read the shipped files under `results/paper/00_key_tables` with `python -m cask show --experiment 00_published_budgets`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 00_published_budgets --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/00_key_tables`. Regeneration is `python -m cask estimate --config configs/experiments/00_published_budgets.yaml --output results/runs/00_published_budgets.csv`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 00_published_budgets --dry-run
.venv/bin/python -m cask show --experiment 00_published_budgets
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

cask_ablation.py checks gte_budgets_360.csv against min(ceil(S_T * 3037 / N), 350). No script in this tree writes that CSV. This command writes K_hat without the pool cut, and K_eval with evaluation_pool 350. Historical script: `archive/legacy_scripts/cask_ablation.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
