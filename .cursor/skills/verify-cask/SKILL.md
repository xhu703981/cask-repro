---
name: verify-cask
description: Verify the CASK reproduction CLI (doctor, plan, estimate, smoke) without paid API calls or large downloads. Use after cloning, after a layout change, or before claiming a paper table can be regenerated.
---

# Verify CASK

CASK is a Python CLI. The user-facing commands are `python -m cask doctor`, `plan`, `estimate`, `show`, and `smoke`. Archived experiment scripts live in `archive/legacy_scripts/` and are not the verification path. Two checkouts can run at once. They do not bind a port. Give each smoke run its own `--evidence` path.

## Launch

From the repo root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

Or run `scripts/verify_cask.sh`, which does the install and the checks below. The shell script is executable.

Ready means `.venv/bin/python -m cask doctor` prints `doctor ok` and exits 0. Doctor imports numpy, pandas, scipy, and yaml. It does not open a socket and it does not need `OPENROUTER_API_KEY`.

There is no long-running process to stop. A failed install leaves `.venv/`. Delete that directory if you want a clean install. Do not delete `docs/verification/`.

## Doctor

```bash
.venv/bin/python -m cask doctor
```

Worth driving when the exit code is 0, `doctor ok` is present, and each import line has a version. If an import is `MISSING`, stop. The rest of the skill will fail for the same reason.

## Drive

Drive the synthetic formula check end to end. This is the feature in `features/paper_formula_smoke.md`.

```bash
WORK=$(mktemp -d /tmp/cask-verify-XXXX)
.venv/bin/python -m cask smoke --evidence "$WORK/smoke_evidence.json"
```

Then resolve every paper stage without running it:

```bash
.venv/bin/python -m cask plan --dry-run
.venv/bin/python -m cask estimate --config configs/experiments/00_paper_formula.yaml --dry-run
.venv/bin/python -m cask show --experiment 00_published_budgets
```

The strict estimate, which must fail on this clone, is:

```bash
.venv/bin/python -m cask estimate \
  --config configs/experiments/00_paper_formula.yaml \
  --output results/runs/should_not_write.csv
```

Exit code 2 is the expected result. `results/runs/should_not_write.csv` must not exist.

`scripts/verify_cask.sh` runs doctor, `python -m unittest discover -s tests -v`, smoke, the dry-run, the strict estimate, plan, and show.

## Evidence

Keep these files:

- `docs/verification/smoke_evidence.json`. Smoke writes this content. Required fields: `k_hat_exceeds_350` true, `network_connect_attempts` 0, `openai_imported` false, `stub_max_tokens` null, `evaluation_pool_applied_inside_estimator` false.
- `docs/verification/command_log.txt`. stdout of doctor, unit tests, smoke, estimate, plan, and show.

Confirm the dry-run by observation, not by the flag name:

- `results/runs/` contains only `.gitkeep` after the run.
- The plan text contains `files_written: none` and `network_calls_from_this_command: no`.
- The strict estimate text contains `MISSING` and `embeddings_gte-large-en-v1.5/`.
- `openai` is not imported during smoke. The evidence file records that.

What a green run does not prove:

- It does not prove the shipped CSVs match a fresh pass over the paper corpora.
- It does not call OpenRouter, Gemini, or a reranker.
- It does not download embeddings or `text_units.parquet`.
- `k_hat_exceeds_350` only shows that the synthetic call did not apply the 350-candidate pool.

## Cleanup

`scripts/verify_cask.sh` deletes the temp directory created for that run. It does not delete `docs/verification/`. It does not kill processes by name. If you started the commands yourself, the process is the shell command you launched. It exits on its own. Remove only the temp directory you created. Leave the evidence files.

## Helpers

`scripts/verify_cask.sh` is the full launch, doctor, drive, evidence copy, and cleanup. `scripts/run_pipeline.py` forwards arguments to `python -m cask`. With no arguments it runs `plan --dry-run`.
