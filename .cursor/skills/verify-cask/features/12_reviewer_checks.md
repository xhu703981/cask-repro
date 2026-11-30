# Reviewer checks

## Sub-features

- Read the shipped files under `results/paper/12_reviewer_checks` with `python -m cask show --experiment 12_reviewer_checks`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 12_reviewer_checks --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/12_reviewer_checks`. Regeneration is `python archive/legacy_scripts/cask_reviewer_checks.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 12_reviewer_checks --dry-run
.venv/bin/python -m cask show --experiment 12_reviewer_checks
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Offline once labels and embeddings exist. Also written by extra_checks.py, fixedk_sweep.py, phrase_ablation.py, intuition_check.py, mix_sweep.py, and within_scope_oracle.py. phrase_ablation.py can call the API. Historical script: `archive/legacy_scripts/cask_reviewer_checks.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
