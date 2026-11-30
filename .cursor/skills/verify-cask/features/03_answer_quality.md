# Answer quality

## Sub-features

- Read the shipped files under `results/paper/03_answer_quality` with `python -m cask show --experiment 03_answer_quality`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 03_answer_quality --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/03_answer_quality`. Regeneration is `python archive/legacy_scripts/paper_significance_and_mixture.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 03_answer_quality --dry-run
.venv/bin/python -m cask show --experiment 03_answer_quality
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

The script reads per-query judgments under results/gte_mainline and writes results/gte_mainline/paper_analysis/. It does not write results/paper/03_answer_quality. Generation that produced those judgments is archive/legacy_scripts/gte_baselines_gen.py and gte_common_component_vs_surprise.py, which call the API. Historical script: `archive/legacy_scripts/paper_significance_and_mixture.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
