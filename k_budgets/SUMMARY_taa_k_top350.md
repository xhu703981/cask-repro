# TAA-k (Tail-Aware Adaptive-k) summary

Upstream: `work/taa-k/` (MIT, 37-ailab). Adapter: `scripts/taa_k_adapter.py`.

Cutoff: Kneedle knee → EVT/GPD + Cramér-von Mises window search
(`evtCvmWindowTruncation`); `K = clip(raw_topn, 1, 300)`.

**Candidate pool:** dense top-350 scores only (answer-stage rerank pool; not the residual K-selection pool).

Embeddings: `residual_k3_workspace/benchmarkqed/embeddings/{corpus}_doc_emb.npy`
and `{corpus}_{qtype}_q_emb.npy`.

Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for
ap_news / podcast / ect_qa only.

**Clip risk:** 8/360 queries have K=300 after clip;
8/360 had raw_topn > 300 before clip.
Clip rate is modest.

## Mean / median K by corpus × scope

| corpus | scope | n | mean_K | median_K | min_K | max_K | n_at_300 |
|---|---|---:|---:|---:|---:|---:|---:|
| ap_news | global | 60 | 34.53 | 26.0 | 11 | 300 | 2 |
| ap_news | local | 60 | 24.57 | 27.5 | 1 | 31 | 0 |
| ect_qa | global | 60 | 34.93 | 26.5 | 10 | 300 | 2 |
| ect_qa | local | 60 | 21.52 | 22.5 | 2 | 31 | 0 |
| podcast | global | 60 | 30.05 | 26.0 | 14 | 300 | 1 |
| podcast | local | 60 | 39.95 | 27.0 | 14 | 300 | 3 |

## Mean K by corpus (all scopes)

| corpus | n | mean_K | median_K | n_at_300 |
|---|---:|---:|---:|---:|
| ap_news | 120 | 29.55 | 26.5 | 2 |
| ect_qa | 120 | 28.23 | 25.0 | 2 |
| podcast | 120 | 35.00 | 27.0 | 4 |

## Mean K by scope (all corpora)

| scope | n | mean_K | median_K | n_at_300 |
|---|---:|---:|---:|---:|
| global | 180 | 33.17 | 26.0 | 5 |
| local | 180 | 28.68 | 26.0 | 3 |

Overall mean K: **30.93**, median: **26.0** (n=360).
