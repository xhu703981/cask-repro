# Third-party code the paper runs

Surprise and TAA-k load functions from `third_party/taa-k`. That tree is https://github.com/37-ailab/TAA-k at `69dff2557ca0eb4f098cc0f051401b87cfb2a807`, the HEAD in the author's `work_git_heads.tsv`. The parent checkout matches those files. `TAA-k.py` differed only by CRLF.

Adaptive-k is https://github.com/megagonlabs/adaptive-k-retrieval at `fc86f12d7786cc68e7bd21885457c06e07c7a38c`. `retriever.py` is that commit. The pipeline does not import it. `src/cask/baselines.py` follows `find_threshold_largest_gap` and the buffer in `adaptive_retrieve`, with the paper settings in `configs/baselines.yaml`.

`scripts/fetch_third_party.sh` clones both commits under `third_party/checkouts/`. The functions are loaded by compiling the named function, because the TAA-k modules import an HTTP client at import time.
