# MultiHop-RAG external corpus

## Sub-features

- Read the shipped files under `results/paper/14_multihop_rag` with `python -m cask show --experiment 14_multihop_rag`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 14_multihop_rag --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/14_multihop_rag`. Regeneration is `python archive/legacy_scripts/multihop_rag_ir.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 14_multihop_rag --dry-run
.venv/bin/python -m cask show --experiment 14_multihop_rag
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

Offline IR on MultiHop-RAG. The corpus files are not in this clone. The manifest lists results/multihop_rag. The paper treats this as an external check, not the main table. Historical script: `archive/legacy_scripts/multihop_rag_ir.py`. API flag on the experiment file: false. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
