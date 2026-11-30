# Per-query tables

## Sub-features

- Read the shipped files under `results/paper/07_per_query` with `python -m cask show --experiment 07_per_query`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 07_per_query --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/07_per_query`. Regeneration is `python -m cask show --experiment 07_per_query`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 07_per_query --dry-run
.venv/bin/python -m cask show --experiment 07_per_query
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

No single script assembles results/paper/07_per_query. The CSVs are the per-query sources for the aggregate tables. Historical script: none in this tree. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
