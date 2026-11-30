PY ?= python3
ifeq ($(wildcard .venv/bin/python),)
  PY := python3
else
  PY := .venv/bin/python
endif

.PHONY: doctor plan dry-run pipeline smoke test

doctor:
	$(PY) -m cask doctor

plan:
	$(PY) -m cask plan --dry-run

dry-run: plan

pipeline:
	$(PY) -m cask pipeline --config configs/primary_pipeline.yaml --dry-run

smoke:
	$(PY) -m cask smoke --evidence docs/verification/smoke_evidence.json

test:
	$(PY) -m unittest discover -s tests -v
