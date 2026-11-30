# Traffic mixture

## Sub-features

- Read the shipped files under `results/paper/05_traffic_mixture` with `python -m cask show --experiment 05_traffic_mixture`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 05_traffic_mixture --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/05_traffic_mixture`. Regeneration is `python archive/legacy_scripts/paper_significance_and_mixture.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 05_traffic_mixture --dry-run
.venv/bin/python -m cask show --experiment 05_traffic_mixture
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Same offline script. Mixture weights are 0.2, 0.5, and 0.8 local share inside that script. They are analysis settings, not CASK parameters. Historical script: `archive/legacy_scripts/paper_significance_and_mixture.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
