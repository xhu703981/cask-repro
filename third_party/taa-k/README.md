# Workspace Overview

This repository contains the implementation and evaluation scripts for **Tail-Aware Adaptive-k (TAA-k)**, a query-adaptive context selection method for Retrieval-Augmented Generation.

The paper is accepted at **ECML PKDD 2026** and is available on arXiv: [https://arxiv.org/abs/2606.11907](https://arxiv.org/abs/2606.11907).

Supplementary materials are available in [`Supplementary Materials/Supplementary materials.pdf`](Supplementary%20Materials/Supplementary%20materials.pdf).

This workspace contains Python scripts for evaluating retrieval/adaptive truncation strategies, running multi-dimension experiments, and summarizing JSONL results.

## Python Version

- Python 3.10

## Core Evaluation Scripts

- `Adaptive-k.py`: Adaptive truncation using MaxDiff over similarity scores; writes per-query JSONL records.
- `TAA-k.py`: EVT/CvM-based truncation around a knee-detection window; writes per-query JSONL records.
- `surprise.py`: EVT/surprise-style tail modeling for truncation; writes per-query JSONL records.
- `Self-Route.py`: LLM-assisted self-routing to decide whether more context is needed; writes per-query JSONL records.
- `Oracle.py`: Baseline/oracle evaluation logic for comparison.

## Shared Utilities

- `reranker.py`: Shared helpers (knee/MaxDiff utilities and rerank requests).
- `summarize_jsonl.py`: Aggregate or summarize per-query JSONL outputs.

## Multi-Dimension Runners

- `run_qwen3_multi_dim.py`: Runs multiple methods across multiple embedding dimensions and summarizes average F1.
- `run_bge_multi_dim.py`: Same pattern for a BGE embedding setup.
- `run_contriever.py`: Runs contriever-based evaluation.

## Data & Output Conventions

Most evaluation scripts expect:

- **Dataset JSON**: a list of items containing `question` and passages.
- **Passage embeddings**: a JSON list with `id` and `embedding` fields.
- **JSONL output**: per-query evaluation records appended line by line.

Paths and API endpoints are configured near the top of each script.

## Typical Usage

Run a single evaluation script:

```bash
python Adaptive-k.py
python TAA-k.py
python surprise.py
python Self-Route.py
python Oracle.py
```

Run multi-dimension evaluation:

```bash
python run_qwen3_multi_dim.py
python run_bge_multi_dim.py
python run_contriever.py
```

Summarize JSONL outputs:

```bash
python summarize_jsonl.py
```

## Notes

- Scripts append to JSONL so runs can be resumed.
- API keys are read from environment variables (see each script).
- Some scripts require extra dependencies (e.g., `torch`, `transformers`, `scipy`).

## Citation

If you use this code or find the paper helpful, please cite:

```bibtex
@misc{song2026tailawareadaptivekqueryadaptivecontext,
      title={Tail-Aware Adaptive-k: Query-Adaptive Context Selection for Retrieval-Augmented Generation}, 
      author={Ziyu Song and Jiaming Fang and Kuangyu Li and Tuo Xia and Chuanpeng Wang},
      year={2026},
      eprint={2606.11907},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2606.11907}, 
}
```
