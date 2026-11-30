# Hybrid ranker without a reranker

## Sub-features

- Read the shipped files under `results/paper/08_hybrid_no_reranker` with `python -m cask show --experiment 08_hybrid_no_reranker`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 08_hybrid_no_reranker --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/08_hybrid_no_reranker`. Regeneration is `python archive/legacy_scripts/hybrid_no_reranker_full.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 08_hybrid_no_reranker --dry-run
.venv/bin/python -m cask show --experiment 08_hybrid_no_reranker
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Running this script calls the generator and the judge. Weight selection is archive/legacy_scripts/select_hybrid_weight.py. Both read results/gte_mainline. The locked weights are in configs/baselines.yaml under hybrid_rrf. Historical script: `archive/legacy_scripts/hybrid_no_reranker_full.py`. API flag on the experiment file: true. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
