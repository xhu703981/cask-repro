# IR baselines (AP News + Podcast) — 2026-09-25

Relevance: **label >= 2** on passage-support annotations (OpenAI annotation pipeline via benchmarkqed; merged `legacy_repaired_labels.csv` + `...ab427dc25b`).
Pool: dense top-350 candidates per query. Macro-average over queries with complete top-350 labels, non-zero relevants, and dense-pool alignment.
K selected by each method (from residual_k3_workspace/k_budgets CSVs, or fixed / recomputed K_sup).
Primary ranker: **bge-reranker-v2-m3** reorder of dense top-350 (scores from `analysis/ksup_rerank_ir_20260919/bge_m3_cache.json`). Dense order reported as secondary.
Recall = TP@K / (# labeled relevants in the annotated top-350 pool). Not full-corpus qrels.

Coverage: ap_news=120/120, podcast=119/120. Skipped pool-mismatch=1, zero-rel=0, missing-K=0.

## Primary: bge-reranker-v2-m3

| Corpus | Method | n | mean K | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| ap_news | fixed-10 | 120 | 10.00 | 0.7892 | 0.2219 | 0.2856 |
| ap_news | fixed-50 | 120 | 50.00 | 0.5570 | 0.5265 | 0.4276 |
| ap_news | fixed-100 | 120 | 100.00 | 0.4334 | 0.6743 | 0.4243 |
| ap_news | fixed-300 | 120 | 300.00 | 0.2717 | 0.9496 | 0.3648 |
| ap_news | K_sup | 120 | 106.60 | 0.5764 | 0.6373 | 0.5492 |
| ap_news | residual-k3 | 120 | 99.72 | 0.4970 | 0.6388 | 0.4592 |
| ap_news | Taguchi | 120 | 10.19 | 0.8079 | 0.2208 | 0.2773 |
| ap_news | TAA-k-top350 | 120 | 29.55 | 0.6586 | 0.3756 | 0.3671 |
| ap_news | surprise-top350 | 120 | 166.88 | 0.3688 | 0.7756 | 0.4005 |
| podcast | fixed-10 | 119 | 10.00 | 0.7445 | 0.1004 | 0.1612 |
| podcast | fixed-50 | 119 | 50.00 | 0.5936 | 0.3401 | 0.3874 |
| podcast | fixed-100 | 119 | 100.00 | 0.5002 | 0.5302 | 0.4696 |
| podcast | fixed-300 | 119 | 300.00 | 0.3302 | 0.9380 | 0.4624 |
| podcast | K_sup | 119 | 93.11 | 0.5605 | 0.4616 | 0.4631 |
| podcast | residual-k3 | 119 | 68.88 | 0.5701 | 0.4024 | 0.4197 |
| podcast | Taguchi | 119 | 7.83 | 0.7579 | 0.0806 | 0.1342 |
| podcast | TAA-k-top350 | 119 | 35.06 | 0.6637 | 0.2347 | 0.2902 |
| podcast | surprise-top350 | 119 | 162.38 | 0.4440 | 0.6737 | 0.4748 |

## Secondary: dense order

| Corpus | Method | n | mean K | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| ap_news | fixed-10 | 120 | 10.00 | 0.7083 | 0.1908 | 0.2464 |
| ap_news | fixed-50 | 120 | 50.00 | 0.4733 | 0.4314 | 0.3532 |
| ap_news | fixed-100 | 120 | 100.00 | 0.3842 | 0.5822 | 0.3692 |
| ap_news | fixed-300 | 120 | 300.00 | 0.2684 | 0.9353 | 0.3603 |
| ap_news | K_sup | 120 | 106.60 | 0.5098 | 0.5582 | 0.4844 |
| ap_news | residual-k3 | 120 | 99.72 | 0.4440 | 0.5585 | 0.4041 |
| ap_news | Taguchi | 120 | 10.19 | 0.7256 | 0.1954 | 0.2441 |
| ap_news | TAA-k-top350 | 120 | 29.55 | 0.5623 | 0.3007 | 0.2984 |
| ap_news | surprise-top350 | 120 | 166.88 | 0.3431 | 0.7129 | 0.3708 |
| podcast | fixed-10 | 119 | 10.00 | 0.5824 | 0.0750 | 0.1221 |
| podcast | fixed-50 | 119 | 50.00 | 0.4413 | 0.2401 | 0.2807 |
| podcast | fixed-100 | 119 | 100.00 | 0.3969 | 0.4101 | 0.3682 |
| podcast | fixed-300 | 119 | 300.00 | 0.3163 | 0.8949 | 0.4427 |
| podcast | K_sup | 119 | 93.11 | 0.4487 | 0.3635 | 0.3675 |
| podcast | residual-k3 | 119 | 68.88 | 0.4363 | 0.2971 | 0.3160 |
| podcast | Taguchi | 119 | 7.83 | 0.6162 | 0.0622 | 0.1048 |
| podcast | TAA-k-top350 | 119 | 35.06 | 0.4763 | 0.1667 | 0.2034 |
| podcast | surprise-top350 | 119 | 162.38 | 0.3713 | 0.5725 | 0.4004 |

## Skipped queries (pool mismatch)

- `podcast` / `activity_global` / `984197d5-64f0-4d42-9403-990bcac0d9a9` (pool_mismatch)
