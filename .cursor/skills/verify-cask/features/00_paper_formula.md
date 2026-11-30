# Paper formula budgets

## Sub-features

- Read the shipped files under `results/paper/00_key_tables` with `python -m cask show --experiment 00_paper_formula`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 00_paper_formula --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/00_key_tables`. Regeneration is `python -m cask estimate --config configs/experiments/00_paper_formula.yaml --output results/runs/00_paper_formula.csv`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 00_paper_formula --dry-run
.venv/bin/python -m cask show --experiment 00_paper_formula
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Computes K_hat with the paper formula and writes K_eval only in a separate column when evaluation_pool is set. The shipped CSVs in results/paper/00_key_tables were not produced by this formula. Historical script: `archive/legacy_scripts/cask_ablation.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
