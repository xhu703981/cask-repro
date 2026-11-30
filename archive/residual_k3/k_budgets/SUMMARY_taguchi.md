# Taguchi Adaptive-k summary

Rule: largest adjacent gap; ignore_extreme=0.0, ignore_extreme_tail=0.1,
retrieve_more=5; K = clip(raw_threshold_index + 1 + retrieve_more, 1, 300).

**Candidate pool:** full corpus dense cosine scores (same pool residual-k3 uses
for K selection in compute_residual_k3_new.py). Not top-350 (that pool is for
reranking at answer time).

Embeddings: residual_k3_workspace/benchmarkqed/embeddings/{corpus}_doc_emb.npy
and {corpus}_{qtype}_q_emb.npy.

Query keys: (corpus, qtype, question_id) from per_query_k3.csv for
ap_news / podcast / ect_qa only.

## Mean / median K by corpus x scope

| corpus | scope | n | mean_K | median_K | min_K | max_K |
|---|---|---:|---:|---:|---:|---:|
| ap_news | global | 60 | 7.85 | 7.0 | 6 | 20 |
| ap_news | local | 60 | 12.53 | 7.0 | 6 | 58 |
| ect_qa | global | 60 | 7.52 | 7.0 | 6 | 21 |
| ect_qa | local | 60 | 8.82 | 7.0 | 6 | 38 |
| podcast | global | 60 | 8.05 | 7.0 | 6 | 16 |
| podcast | local | 60 | 7.58 | 6.0 | 6 | 20 |

## Mean K by corpus (all scopes)

| corpus | n | mean_K | median_K |
|---|---:|---:|---:|
| ap_news | 120 | 10.19 | 7.0 |
| ect_qa | 120 | 8.17 | 7.0 |
| podcast | 120 | 7.82 | 7.0 |

Overall mean K: **8.72**, median: **7.0** (n=360).
