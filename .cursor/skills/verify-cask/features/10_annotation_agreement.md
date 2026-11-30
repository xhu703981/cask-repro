# Annotation agreement

## Sub-features

- Read the shipped files under `results/paper/10_annotation_agreement` with `python -m cask show --experiment 10_annotation_agreement`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 10_annotation_agreement --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/10_annotation_agreement`. Regeneration is `python archive/legacy_scripts/annotation_agreement_gpt.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 10_annotation_agreement --dry-run
.venv/bin/python -m cask show --experiment 10_annotation_agreement
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Running this script calls gpt-4.1 to relabel chunks. It writes results/paper/10_annotation_agreement. Historical script: `archive/legacy_scripts/annotation_agreement_gpt.py`. API flag on the experiment file: true. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
