# Token cost

## Sub-features

- Read the shipped files under `results/paper/04_token_cost` with `python -m cask show --experiment 04_token_cost`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 04_token_cost --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/04_token_cost`. Regeneration is `python archive/legacy_scripts/paper_significance_and_mixture.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 04_token_cost --dry-run
.venv/bin/python -m cask show --experiment 04_token_cost
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Same offline script as answer quality. It writes token_significance.csv under results/gte_mainline/paper_analysis/, not under results/paper/04_token_cost. Historical script: `archive/legacy_scripts/paper_significance_and_mixture.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
