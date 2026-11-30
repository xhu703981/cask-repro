# Adaptive-k pin

Source: https://github.com/megagonlabs/adaptive-k-retrieval commit `fc86f12d7786cc68e7bd21885457c06e07c7a38c`.

`retriever.py`, `LICENSE`, and `README.md` are that commit. The attached parent checkout did not contain this tree, so there is no local patch.

The paper rule is the largest gap inside the top 90 percent, then a buffer of 5 (`paper_cask/main_revised.tex` appendix `app:baselines`). That is `find_threshold_largest_gap` (lines 196-226) plus `retrieve_more` and the inclusive cutoff in `adaptive_retrieve` (lines 545-558). `src/cask/baselines.py` runs that rule in numpy with `ignore_extreme: 0.0`, `ignore_extreme_tail: 0.1`, and `retrieve_more: 5` from `configs/baselines.yaml`. It does not import this file, because the file imports torch.
