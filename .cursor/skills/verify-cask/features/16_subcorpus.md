# Topic sub-corpora

## Sub-features

- Read the shipped files under `results/paper/16_subcorpus` with `python -m cask show --experiment 16_subcorpus`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 16_subcorpus --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/16_subcorpus`. Regeneration is `python archive/legacy_scripts/subcorpus_analysis.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 16_subcorpus --dry-run
.venv/bin/python -m cask show --experiment 16_subcorpus
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Offline. functional_form.py writes the functional-form CSVs in the same folder. Both need GTE embeddings and relevance labels. K is cut with min(K, 350) inside the archived scripts. Historical script: `archive/legacy_scripts/subcorpus_analysis.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
