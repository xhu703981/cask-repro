# Paper formula on synthetic rows

## Sub-features

- Compute K-hat from a 2,000-score synthetic vector with temperature 1.
- Reject a zero embedding row and a zero score standard deviation.
- Send one prompt through StubClient with max_tokens left null.
- Run the eight-passage stub pipeline and record its K-hat, its pool cut, and the network count.

## How to get to it (user POV)

From the repo root, after `scripts/verify_cask.sh` has created `.venv`, run the smoke command. There is no corpus file to open. The scores are built in the process.

## Driving it with the CLI

```
.venv/bin/python -m cask smoke --evidence "$WORK/smoke_evidence.json"
```

Exit 0. The JSON file has `k_hat_exceeds_350` true, `pipeline_queries` 2, `pipeline_k_hat_exceeds_pool` true, `network_connect_attempts` 0, `openai_imported` false, `dynamicrag_weights_loaded` false, and `stub_max_tokens` null. The pipeline files sit next to the evidence file and are removed with the temp directory. `scripts/verify_cask.sh` copies the JSON to `docs/verification/`.

## Gotchas

This does not load GTE embeddings and does not recompute `results/paper`. A K-hat above 350 only shows that the formula call did not apply the 350-candidate pool. `pipeline_k_hat_exceeds_pool` only shows that the stub chain applied its pool of 5 after `estimate_k`. The replies are fixture strings. DynamicRAG weights are not loaded. AB-RAG confidence is not computed. The full-corpus command is `python -m cask estimate --config configs/experiments/00_paper_formula.yaml --output results/runs/00_paper_formula.csv`. On this clone it exits 2 because `embeddings_gte-large-en-v1.5/` is absent. Do not point `--output` at `results/paper`.
