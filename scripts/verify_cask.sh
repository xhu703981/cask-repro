#!/usr/bin/env bash
# Install the pinned env and run the cheap CASK checks.
# Evidence is copied to docs/verification before the temp dir is removed.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WORK="$(mktemp -d /tmp/cask-verify-XXXX)"
LOG="$WORK/commands.txt"
cleanup() {
  rm -rf "$WORK"
}
trap cleanup EXIT

python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/pip install -q -e .

{
  echo "=== doctor ==="
  .venv/bin/python -m cask doctor
  echo "=== unittest ==="
  .venv/bin/python -m unittest discover -s tests -v
  echo "=== smoke ==="
  .venv/bin/python -m cask smoke --evidence "$WORK/smoke_evidence.json"
  echo "=== pipeline dry-run ==="
  .venv/bin/python -m cask pipeline --config configs/primary_pipeline.yaml --dry-run
  echo "=== stage dry-runs ==="
  .venv/bin/python -m cask corpus --config configs/primary_pipeline.yaml --dry-run
  .venv/bin/python -m cask embed --config configs/primary_pipeline.yaml --dry-run
  .venv/bin/python -m cask retrieve --config configs/primary_pipeline.yaml --dry-run
  .venv/bin/python -m cask generate --config configs/primary_pipeline.yaml --dry-run
  .venv/bin/python -m cask evaluate --config configs/primary_pipeline.yaml --dry-run
  echo "=== estimate dry-run ==="
  .venv/bin/python -m cask estimate --config configs/experiments/00_paper_formula.yaml --dry-run
  echo "=== estimate missing inputs ==="
  set +e
  .venv/bin/python -m cask estimate \
    --config configs/experiments/00_paper_formula.yaml \
    --output results/runs/should_not_write.csv
  code=$?
  set -e
  echo "estimate_exit=$code"
  test "$code" -eq 2
  test ! -e results/runs/should_not_write.csv
  echo "=== pipeline missing inputs ==="
  set +e
  .venv/bin/python -m cask pipeline \
    --config configs/primary_pipeline.yaml \
    --run-dir results/runs/should_not_run
  code=$?
  set -e
  echo "pipeline_exit=$code"
  test "$code" -eq 2
  test ! -e results/runs/should_not_run
  echo "=== plan ==="
  .venv/bin/python -m cask plan --dry-run
  echo "=== show ==="
  .venv/bin/python -m cask show --experiment 00_published_budgets
  echo "=== results/runs ==="
  find results/runs -type f ! -name .gitkeep -print
  test -z "$(find results/runs -type f ! -name .gitkeep -print)"
} 2>&1 | tee "$LOG"

mkdir -p docs/verification
cp "$WORK/smoke_evidence.json" docs/verification/smoke_evidence.json
cp "$LOG" docs/verification/command_log.txt
test -s docs/verification/smoke_evidence.json
echo "evidence kept at docs/verification/smoke_evidence.json"
