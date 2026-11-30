# NFCorpus external corpus

## Sub-features

- Read the shipped files under `results/paper/17_nfcorpus` with `python -m cask show --experiment 17_nfcorpus`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 17_nfcorpus --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/17_nfcorpus`. Regeneration is `python archive/legacy_scripts/nfcorpus_ir.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 17_nfcorpus --dry-run
.venv/bin/python -m cask show --experiment 17_nfcorpus
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Offline. nfcorpus_rerank.py adds a partial rerank table and can call a reranker. The manifest lists results/nfcorpus. Those files are not in this clone. Historical script: `archive/legacy_scripts/nfcorpus_ir.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
