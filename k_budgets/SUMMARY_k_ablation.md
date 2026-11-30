# Residual-k* sensitivity: K budgets (k* in {1, 3, 5})

Method: ungated residual-k -- QR-remove dense top-k* directions -> soft-support -> `K=clip(ceil(K),1,300)`. K on full-corpus dense. Mainline remains **k*=3** (`per_query_k3.csv`); this ablation adds `per_query_k1.csv` / `per_query_k5.csv` without overwriting k3.

## Per-corpus K stats

| corpus | k* | n | mean_K | median_K | clip@300 rate | mean_ksup0 | mean_ksup_residual |
|--------|----|---|--------|----------|---------------|------------|--------------------|
| ap_news | 1 | 120 | 102.07 | 97.5 | 0.008 | 106.74 | 101.58 |
| podcast | 1 | 120 | 73.78 | 72.0 | 0.000 | 93.43 | 73.26 |
| ect_qa | 1 | 120 | 123.68 | 120.5 | 0.025 | 114.21 | 124.99 |
| ALL | 1 | 360 | 99.84 | 90.5 | 0.011 | 104.80 | 99.94 |
| ap_news | 3 | 120 | 99.72 | 98.5 | 0.000 | 106.74 | 99.22 |
| podcast | 3 | 120 | 69.10 | 66.5 | 0.000 | 93.43 | 68.57 |
| ect_qa | 3 | 120 | 140.78 | 131.0 | 0.042 | 114.21 | 141.49 |
| ALL | 3 | 360 | 103.20 | 92.0 | 0.014 | 104.80 | 103.09 |
| ap_news | 5 | 120 | 99.69 | 93.0 | 0.000 | 106.74 | 99.20 |
| podcast | 5 | 120 | 65.97 | 63.0 | 0.000 | 93.43 | 65.49 |
| ect_qa | 5 | 120 | 141.54 | 137.5 | 0.025 | 114.21 | 141.98 |
| ALL | 5 | 360 | 102.40 | 88.5 | 0.008 | 104.80 | 102.22 |

Wrote `SUMMARY_k_ablation.csv` alongside this file.

## k*=3 verification (no overwrite)

```
{
  "ok": true,
  "n_compared": 360,
  "n_mismatch": 0,
  "max_abs_diff": 0,
  "mean_K_old": 103.2,
  "mean_K_new": 103.2
}
```

Recomputed k*=3 matches existing CSV on 360 rows (max |dK|=0). Mainline untouched.
