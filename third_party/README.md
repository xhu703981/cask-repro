# Third-party baselines

CASK calls these trees for Surprise, TAA-k, AB-RAG, and DynamicRAG. The K estimator does not.

`pins.lock` records the commit. `scripts/fetch_third_party.sh` clones that commit. The TAA-k Python files and `DynamicRAG/inference.py` are already in this directory so the functions the runners imported can load without a clone. AB-RAG is not vendored. Its loop imports FAISS and sentence-transformers, and a real call needs the clone.

The snapshot did not record which commit was checked out when the paper tables were written. The lock is the default-branch tip at the time this file was added. See `docs/OPEN_QUESTIONS.md`.

DynamicRAG `inference.py` parses command-line arguments and imports vLLM at import time. This repo loads `get_prompt_docs` and `map_function` from that file by compiling those functions only. It does not import the module and it does not download `gasolsun/DynamicRAG-7B` or `gasolsun/DynamicRAG-8B`.

The GitHub license endpoint for DynamicRAG returned 404, so this directory has no LICENSE file. `pins.lock` records Apache-2.0 from the repository metadata the adapter cited. Confirm that license before redistributing the vendored `inference.py`.

AB-RAG's own config uses a 5, 10, 15 passage schedule. The archived adapter used a different schedule and stopped early. The pipeline does not pick one. `configs/baselines.yaml` leaves `ab_rag.schedule` null until you set `upstream` or `project_scale`.
