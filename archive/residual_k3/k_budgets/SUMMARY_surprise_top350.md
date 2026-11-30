# Surprise (TrueSurpriseTruncation / Bahri) summary

Upstream: `work/taa-k/surprise.py` (peer baseline in TAA-k suite).
Adapter: `scripts/surprise_adapter.py`.

Cutoff: fit GPD noise on middle-trimmed score mass -> per-doc surprise
`-log(1 - GPD_cdf(excess))`; keep prefix while surprise > `-log(p)`.
`K = clip(raw_topn, 1, 300)` (floor K=1 if raw_topn=0).

Params (surprise.py defaults):
- P_VALUE_THRESHOLD=0.1
- LEFT_TRIM_RATIO=0.05, RIGHT_TRIM_RATIO=0.05
- MIN_NOISE_RATIO=0.3, MIN_EXCESS_COUNT=5
- MIN_TOPN=0

**Candidate pool:** dense top-350 scores only (answer-stage rerank pool; not the residual K-selection pool).

Embeddings: `residual_k3_workspace/benchmarkqed/embeddings/{corpus}_doc_emb.npy`
and `{corpus}_{qtype}_q_emb.npy`.

Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for
ap_news / podcast / ect_qa only.

**Clip risk:** 0/360 queries have K=300 after clip;
0/360 had raw_topn > 300 before clip.
Clip rate is modest.

## Mean / median K by corpus x scope

| corpus | scope | n | mean_K | median_K | min_K | max_K | n_at_300 |
|---|---|---:|---:|---:|---:|---:|---:|
| ap_news | global | 60 | 175.03 | 186.5 | 49 | 248 | 0 |
| ap_news | local | 60 | 158.72 | 169.5 | 47 | 244 | 0 |
| ect_qa | global | 60 | 174.68 | 196.5 | 49 | 247 | 0 |
| ect_qa | local | 60 | 180.17 | 187.0 | 44 | 252 | 0 |
| podcast | global | 60 | 166.13 | 180.5 | 47 | 247 | 0 |
| podcast | local | 60 | 159.73 | 174.0 | 46 | 248 | 0 |

## Mean K by corpus (all scopes)

| corpus | n | mean_K | median_K | n_at_300 |
|---|---:|---:|---:|---:|
| ap_news | 120 | 166.88 | 180.0 | 0 |
| ect_qa | 120 | 177.43 | 193.0 | 0 |
| podcast | 120 | 162.93 | 178.5 | 0 |

## Mean K by scope (all corpora)

| scope | n | mean_K | median_K | n_at_300 |
|---|---:|---:|---:|---:|
| global | 180 | 171.95 | 191.0 | 0 |
| local | 180 | 166.21 | 181.0 | 0 |

Overall mean K: **169.08**, median: **183.0** (n=360).
