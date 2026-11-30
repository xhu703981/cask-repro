# Hybrid retrieval without reranker — full 360-query results

All methods use the same weighted RRF order over full-corpus GTE cosine (0.80) and BM25 (0.20) ranks (RRF k=60). Adaptive K estimation is unchanged and remains based on GTE cosine. No matched-mean baseline is included.

| comparison | n | K0 win rate [95% CI] | p | Holm p | W/L/T | tokens K0/base | token p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K0 vs Taguchi | 360 | 0.779 [0.747, 0.811] | 0.0001 | 0.0007 | 226/25/109 | 65,689/7,236 | 0.0001 (0.0007) |
| K0 vs TAA-k | 360 | 0.668 [0.632, 0.703] | 0.0001 | 0.0007 | 163/42/155 | 65,689/17,620 | 0.0001 (0.0007) |
| K0 vs Surprise | 360 | 0.464 [0.431, 0.497] | 0.0392 | 0.0784 | 64/90/206 | 65,689/93,517 | 0.0001 (0.0007) |
| K0 vs Self-Route | 360 | 0.569 [0.533, 0.606] | 0.0005 | 0.002 | 118/68/174 | 65,689/115,226 | 0.0001 (0.0007) |
| K0 vs Fixed-10 | 360 | 0.764 [0.732, 0.796] | 0.0001 | 0.0007 | 215/25/120 | 65,689/5,634 | 0.0001 (0.0007) |
| K0 vs Fixed-100 | 360 | 0.501 [0.469, 0.533] | 0.932 | 0.932 | 69/68/223 | 65,689/55,759 | 0.0002 (0.0007) |
| K0 vs Fixed-300 | 360 | 0.444 [0.411, 0.478] | 0.0015 | 0.0045 | 58/98/204 | 65,689/167,397 | 0.0001 (0.0007) |

Recorded OpenRouter cost (including Self-Route routing): $73.39.
Self-Route routing cost: $0.72.
