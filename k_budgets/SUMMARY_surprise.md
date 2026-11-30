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

**Candidate pool:** full corpus dense cosine scores (same pool residual-k3 / Taguchi use for K selection).

Embeddings: `residual_k3_workspace/benchmarkqed/embeddings/{corpus}_doc_emb.npy`
and `{corpus}_{qtype}_q_emb.npy`.

Query keys: `(corpus, qtype, question_id)` from `per_query_k3.csv` for
ap_news / podcast / ect_qa only.

**Clip risk:** 360/360 queries have K=300 after clip;
360/360 had raw_topn > 300 before clip.
High clip rate on the full-corpus pool is expected when many docs exceed the surprise p-threshold deep into the long tail; see optional top-350 variant CSV if emitted.

## Mean / median K by corpus x scope

| corpus | scope | n | mean_K | median_K | min_K | max_K | n_at_300 |
|---|---|---:|---:|---:|---:|---:|---:|
| ap_news | global | 60 | 300.00 | 300.0 | 300 | 300 | 60 |
| ap_news | local | 60 | 300.00 | 300.0 | 300 | 300 | 60 |
| ect_qa | global | 60 | 300.00 | 300.0 | 300 | 300 | 60 |
| ect_qa | local | 60 | 300.00 | 300.0 | 300 | 300 | 60 |
| podcast | global | 60 | 300.00 | 300.0 | 300 | 300 | 60 |
| podcast | local | 60 | 300.00 | 300.0 | 300 | 300 | 60 |

## Mean K by corpus (all scopes)

| corpus | n | mean_K | median_K | n_at_300 |
|---|---:|---:|---:|---:|
| ap_news | 120 | 300.00 | 300.0 | 120 |
| ect_qa | 120 | 300.00 | 300.0 | 120 |
| podcast | 120 | 300.00 | 300.0 | 120 |

## Mean K by scope (all corpora)

| scope | n | mean_K | median_K | n_at_300 |
|---|---:|---:|---:|---:|
| global | 180 | 300.00 | 300.0 | 180 |
| local | 180 | 300.00 | 300.0 | 180 |

Overall mean K: **300.00**, median: **300.0** (n=360).
