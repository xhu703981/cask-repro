# LLM-K baseline

## Sub-features

- Read the shipped files under `results/paper/13_llm_k_baseline` with `python -m cask show --experiment 13_llm_k_baseline`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 13_llm_k_baseline --dry-run`.

## How to get to it (user POV)

The shipped tables are already in `results/paper/13_llm_k_baseline`. Regeneration is `python archive/legacy_scripts/llm_k_baseline.py`.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 13_llm_k_baseline --dry-run
.venv/bin/python -m cask show --experiment 13_llm_k_baseline
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory. For an estimate config, a real run without `--dry-run` exits 2 while the listed inputs are missing, and it does not create the output file.

## Gotchas

The question-only K call uses max_tokens 16 in the archived script. That cap is not part of CASK. The script writes results/paper/13_llm_k_baseline. Historical script: `archive/legacy_scripts/llm_k_baseline.py`. API flag on the experiment file: true. Plan does not call that script. If `api` is true, running the historical script spends API quota. Verification stops at the plan.
