# Embedding robustness

## Sub-features

- Read the shipped files under `results/paper/01_embedding_robustness` with `python -m cask show --experiment 01_embedding_robustness`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 01_embedding_robustness --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/01_embedding_robustness`. Regeneration is `python archive/legacy_scripts/embedding_common_component_k_significance.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 01_embedding_robustness --dry-run
.venv/bin/python -m cask show --experiment 01_embedding_robustness
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

The archived script uses n_ref 3037 and then min(K, 350). summarize_embedding_k_robustness.py joins results/gte_mainline budgets that are not in this clone. The paper formula rerun is 00_paper_formula with a different embedding_dir, which this command does not switch. Historical script: `archive/legacy_scripts/embedding_common_component_k_significance.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
