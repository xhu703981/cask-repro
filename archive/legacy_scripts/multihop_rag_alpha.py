#!/usr/bin/env python3
"""Functional-form check on the held-out MultiHop-RAG corpus (cached GTE embeddings, gold labels).
Same grid as cask_reviewer_checks.check_alpha_grid: T = g^a_T, multiplier g^a_M, g = b/(1-b)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
import multihop_rag_ir as mh  # noqa: E402

chunks = mh.build_chunks()
q, _ = mh.gold(chunks)
D = cc.norm(np.load(mh.WORK / "gte_doc_emb.npy"))
Q = cc.norm(np.load(mh.WORK / "gte_query_emb.npy"))
b = cc.exact_between_mean(D, chunks.url.to_numpy())
g = b / (1 - b)
S = D @ Q.T
z = (S.max(0) - S) / S.std(0)
order = np.argsort(-S, axis=0).T
rel = [set(r) for r in q.relevant]
orc = pd.read_csv(mh.OUT / "per_query.csv").K_oracle.to_numpy()
rows = []
for aT in (0.0, 0.25, 0.5, 0.75, 1.0):
    sup = np.exp(-z / g ** aT).sum(0)
    for aM in (0.0, 0.5, 1.0, 1.5, 2.0):
        K = np.minimum(np.maximum(np.ceil(g ** aM * sup), 1), 350).astype(int)
        f1 = np.mean([mh.f1_at(order[j], rel[j], K[j]) for j in range(len(K))])
        rows.append(dict(alpha_T=aT, alpha_M=aM, is_cask=int(aT == 0.5 and aM == 1.0), median_K=float(np.median(K)),
                         F1=f1, mae=float(np.mean(np.abs(K - orc))), median_log2_bias=float(np.median(np.log2(K / orc)))))
out = pd.DataFrame(rows)
out.to_csv(mh.OUT / "alpha_grid.csv", index=False)
print(f"b={b:.3f} g={g:.3f}")
print(out.round(3).to_string(index=False))
