# CASK

CASK estimates how many passages a query should receive. The formula is in `METHOD.md`. The manuscript is `paper_cask/main_revised.tex`. The numeric tables cited by that manuscript are in `results/paper/`.

This repo was the author's `residual_k3_workspace` folder. The reproduction commands are `python -m cask`. Older runners are in `archive/legacy_scripts/`. Their Windows paths were rewritten to the repo root. What moved, and why, is in `archive/NOTE.md`.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m cask doctor
```

`requirements.txt` pins numpy, pandas, PyYAML, scipy, and rank-bm25. A real embedding or reranker run also needs `sentence_transformers`, which is not pinned here. Copy `.env.example` to the environment only when you intend to call a model. The commands below do not read the key.

## Commands

| Command | What it does |
|---|---|
| `python -m cask doctor` | Checks the four libraries and the config files. |
| `python -m cask plan --dry-run` | Lists each paper folder, the command that regenerates it, and which inputs are missing. |
| `python -m cask show --experiment 00_published_budgets` | Prints row counts for one shipped directory. |
| `python -m cask estimate --config configs/experiments/00_paper_formula.yaml --dry-run` | Resolves the paper formula and the embedding paths. Writes nothing. |
| `python -m cask estimate --config configs/experiments/00_paper_formula.yaml --output results/runs/00_paper_formula.csv` | Computes K-hat when the embedding files exist. Refuses to write into `results/paper`. |
| `python -m cask pipeline --config configs/primary_pipeline.yaml --dry-run` | Resolves every stage, path, and model id. Writes nothing. |
| `python -m cask corpus --config configs/primary_pipeline.yaml --dry-run` | Resolves passage tables, query packs, and sentence maps. |
| `python -m cask embed --config configs/primary_pipeline.yaml --dry-run` | Resolves the four embedding models and their matrix paths. |
| `python -m cask retrieve --config configs/primary_pipeline.yaml --dry-run` | Resolves the dense pool, the reranker, hybrid fusion, and the baselines. |
| `python -m cask generate --config configs/primary_pipeline.yaml --dry-run` | Resolves the generator, the prompt, and the context limit. |
| `python -m cask evaluate --config configs/primary_pipeline.yaml --dry-run` | Resolves the judge settings and the shipped-table copy map. |
| `python -m cask smoke --evidence docs/verification/smoke_evidence.json` | Runs the formula on synthetic scores and the full chain on eight stubbed passages. |
| `make pipeline` | Runs the primary pipeline dry-run. |
| `make test` | Runs the unit tests. |
| `scripts/verify_cask.sh` | Installs the env and runs the checks in `.cursor/skills/verify-cask/SKILL.md`. |

`scripts/run_pipeline.py` forwards arguments to the same CLI. With no arguments it prints the plan.

## Paper result map

`docs/PAPER_RESULTS.md` is the map. `python -m cask plan --dry-run` prints the same ids with `present` or `MISSING` on each input.

Two budget commands exist on purpose.

- `configs/experiments/00_paper_formula.yaml` is `K_hat = max(1, ceil(T^2 * S_T))` with all-pairs `b`. That is the manuscript.
- `configs/experiments/00_published_budgets.yaml` is `max(1, ceil(S_T * 3037 / N))` with between-document `b`, then `K_eval = min(K_hat, 350)`. That is the rule `cask_ablation.py` checks against `gte_budgets_360.csv`.

The 350-candidate pool is an execution limit in those experiment files. It is not a parameter of `estimate_k`.

## Layout

```
src/cask/                 corpus, embed, retrieve, baselines, estimator, generate, evaluate, pipeline
configs/                  one YAML per stage, plus primary_pipeline.yaml and the smoke fixture
configs/prompts/          generation, self-route, LLM-K, and judge prompts
third_party/              pinned TAA-k, Surprise, and DynamicRAG sources. AB-RAG is fetched, not vendored
paper_cask/               manuscript, bibliography, figures
results/paper/            shipped CSV and JSON tables
results/runs/             outputs of a fresh run. gitignored except .gitkeep
benchmarkqed/             AutoQ question packs and older eval dumps
data/                     small maps that were in the snapshot. See data/README.md
archive/legacy_scripts/   original runners, kept as history. src/cask does not import them
archive/residual_k3/      residual-k3 budgets, IR table, protocol notes
archive/paper_drafts/     early markdown drafts
docs/                     result map, cap audit, open questions, verification log
```

## Large artifacts

`_FULL_FILE_MANIFEST.tsv` lists 31,002 files from the working folder, about 3.9 GiB. They are not in git. `ARTIFACTS.md` lists each file of at least 5 MB, plus directory totals, the step that produces or consumes it, and a blank download field. Hosting is not decided. Zenodo fits a versioned dump of `results/gte_mainline` and the embedding folders. Hugging Face Datasets fits the embedding matrices and the query packs. GitHub Releases fits the two rerank caches, which are about 10 MB each. The author can pick one later. The download column in `ARTIFACTS.md` is empty until then.

## Verification

`.cursor/skills/verify-cask/SKILL.md` is the check. A passing run shows the synthetic K-hat is above 350, the stubbed eight-passage chain finishes with K-hat above its pool of 5, and no socket connect is attempted. It does not regenerate the paper tables and it does not download model weights. The log from the run that built this tree is `docs/verification/command_log.txt`.

## Caps

`docs/CAPS_AUDIT.md` lists defaults and caps found in the tree. The estimator keeps `max(1, ceil(...))` because that is the paper formula. Pool sizes, fixed-K baselines, the self-route values 10 and 300, the runner's `max_tokens` 8192, and the judge character limit are named in config. Floors inside `third_party/` belong to the pinned sources. Archived scripts still contain the same literals. Questions for the author are in `docs/OPEN_QUESTIONS.md`.
