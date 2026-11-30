# Hybrid weight selection

The dense weight was selected only on the pre-existing 60-query annotation pilot. The later 300-query tranche was held out. RRF k was fixed at the conventional value 60.

Primary objective: macro mean lower-bound nDCG at each query's executed common-component K0. Passages outside the dense top-500 label pool count as unjudged/nonrelevant, so the metric is conservative for BM25.

Selected weights: **dense 0.80, BM25 0.20**.

```csv
split,cutoff,alpha_dense_selected,alpha_bm25_selected,n_selected,mean_ndcg_selected,mean_recall_selected,mean_judged_fraction_selected,alpha_dense_dense,alpha_bm25_dense,n_dense,mean_ndcg_dense,mean_recall_dense,mean_judged_fraction_dense
development_60,K0,0.8,0.19999999999999996,60,0.6454269792392261,0.4922595660460589,0.9894461381978982,1.0,0.0,60,0.6293901726000112,0.47671160177561334,1.0
heldout_300,K0,0.8,0.19999999999999996,300,0.6403073657349043,0.4564473714548121,0.9924213696758332,1.0,0.0,300,0.6277815677869898,0.44494300964208083,1.0
```

Held-out paired delta versus pure dense: 0.0125 (95% bootstrap CI [0.0095, 0.0156], p=0).
