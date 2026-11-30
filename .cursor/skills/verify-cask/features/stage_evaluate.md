# Evaluate stage

## Sub-features

- Retrieval precision, recall, F1, and nDCG from graded labels.
- Pairwise LLM judge with the four criteria, token cost, bootstrap tests, and the mixture sweep.
- A copy map from the run directory toward `results/paper/`.

## How to get to it (user POV)

Settings are in `configs/evaluation.yaml`. The command is `python -m cask evaluate --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask evaluate --config configs/primary_pipeline.yaml --dry-run
```

The text names the judge model, the bootstrap seed, the mixture weights, and each shipped copy destination. `overwrite_shipped` is false, so the text does not claim those files will be replaced.

## Gotchas

The copy destination `retrieval_summary.csv` is not one of the filenames already in `results/paper/02_retrieval_metrics/`. A run writes that name under the run's analysis directory. The judge character limit 12000 and `judge_max_tokens` 8192 are explicit in the evaluation config. The smoke fixture sets both to null and uses a small bootstrap. Labels for the paper run are not in this clone, so a real primary pipeline exits 2 before evaluation.
