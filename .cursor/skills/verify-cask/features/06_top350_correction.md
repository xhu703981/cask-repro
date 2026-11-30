# Top-350 correction audit

## Sub-features

- Read the shipped files under `results/paper/06_top350_correction` with `python -m cask show --experiment 06_top350_correction`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 06_top350_correction --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/06_top350_correction`. Regeneration is `python -m cask show --experiment 06_top350_correction`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 06_top350_correction --dry-run
.venv/bin/python -m cask show --experiment 06_top350_correction
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

No script in this tree writes the before/after tables. The folder records removal of an earlier cap at 300. The new estimator does not have that cap. Historical script: none in this tree. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
