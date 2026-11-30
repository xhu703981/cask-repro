# Method

CASK estimates the number of passages to give a query. The manuscript states it in `paper_cask/main_revised.tex`.

Passages and the query are unit-norm embeddings. Cosine is their dot product. `l2_normalize` in `src/cask/method.py` enforces unit length and raises on a zero row.

`b` is the mean pairwise cosine,

`b = (||sum_i d_i||^2 - N) / (N * (N - 1))`.

The temperature is `T = sqrt(b / (1 - b))`. `b` must be strictly between 0 and 1. The code does not clamp it.

For scores `s_i`, `z_i = (max s - s_i) / sigma(s)`. Sigma is the population standard deviation of the N scores. A zero sigma raises. The code does not substitute `1e-10`.

Soft support is `S_T = sum_i exp(-z_i / T)`.

The estimate is `K_hat = max(1, ceil(T^2 * S_T))`. The `max(1, ...)` and the ceiling are the paper formula. The function `estimate_k` takes scores and a temperature. It has no pool size, no `n_ref`, and no maximum K.

The main experiment then sets `K_eval = min(K_hat, 350)`. Every compared method reads the same reranked list of 350 passages. That 350 is an execution limit. It is set in `configs/primary_pipeline.yaml` and in estimate configs that ask for a `K_eval` column. It is not in `configs/cask_method.yaml`.

## Earlier rule used by the shipped tables

`results/paper/00_key_tables/gte_budgets_360.csv` matches `max(1, ceil(S_T * 3037 / N))`, with `b` averaged over pairs from different documents, and then the 350 pool cut. `archive/legacy_scripts/cask_ablation.py` checks that identity. The manuscript replaced this rule with `T^2 * S_T` and the all-pairs `b`. The old rule is only `configs/experiments/00_published_budgets.yaml`, where `n_ref` is set to 3037 in the file.
