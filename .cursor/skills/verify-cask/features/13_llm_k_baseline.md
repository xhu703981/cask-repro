# Query-only estimates

## Sub-features

- Read the shipped files under `results/paper/13_llm_k_baseline` with `python -m cask show --experiment 13_llm_k_baseline`.
- Resolve the inputs and the regenerate command with `python -m cask plan --experiment 13_llm_k_baseline --dry-run`.

## How to get to it (user POV)

The robustness section asks an LLM for a passage count from the question text alone (`paper_cask/main_revised.tex` lines 445-446 and appendix paragraph Query-only details, line 523). The shipped tables are `results/paper/13_llm_k_baseline`. This is not one of the seven baselines, and `python -m cask pipeline` does not run it.

## Driving it with the CLI

```
.venv/bin/python -m cask plan --experiment 13_llm_k_baseline --dry-run
.venv/bin/python -m cask show --experiment 13_llm_k_baseline
```

Plan exits 0 and prints `files_written: none`. Show prints a row count for each CSV in the shipped directory.

## Gotchas

The historical script is `archive/legacy_scripts/llm_k_baseline.py`. It calls an API and uses `max_tokens` 16. Plan does not call that script. Verification stops at the plan.
