# GraphRAG-Bench external corpora

## Sub-features

- Read the shipped files under `results/paper/15_graphrag_bench` with `python -m cask show --experiment 15_graphrag_bench`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 15_graphrag_bench --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/15_graphrag_bench`. Regeneration is `python archive/legacy_scripts/graphrag_bench_ir.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 15_graphrag_bench --dry-run
.venv/bin/python -m cask show --experiment 15_graphrag_bench
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Offline IR on Novel and Medical. The manifest lists results/graphrag_bench. Those files are not in this clone. Historical script: `archive/legacy_scripts/graphrag_bench_ir.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
