#!/usr/bin/env python3
"""External corpus: MultiHop-RAG (Tang & Yang, COLM 2024; ODC-BY), retrieval metrics only.

Gold relevance comes from the dataset's evidence lists (no LLM labels): a chunk is relevant to a
query if it contains one of the query's evidence facts from the same article. Null queries (no
evidence) are excluded. Ranking is full-corpus GTE dense order (no reranker), so every method is
scored on the same list. No API calls. Writes result for paper/14_multihop_rag/.
"""
from __future__ import annotations

import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
import tiktoken
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402

WS = _REPO
RAW = WS.parent / "data" / "_raw" / "multihop_rag" / "hf"
WORK = WS / "results" / "multihop_rag"
OUT = WS / "results" / "paper" / "14_multihop_rag"
MODEL, REV = "Alibaba-NLP/gte-large-en-v1.5", "104333d6af6f97649377c2afbde10a7704870c7b"
CHUNK, STRIDE, POOL, CAP = 600, 500, 350, 350
SEED = 20260930


def norm_ws(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def build_chunks():
    enc = tiktoken.get_encoding("cl100k_base")
    arts = json.loads((RAW / "corpus.json").read_text(encoding="utf-8"))
    rows = []
    for a in arts:
        ids = enc.encode(a["title"] + "\n\n" + a["body"])
        starts = list(range(0, max(len(ids) - CHUNK, 0) + 1, STRIDE))
        if starts[-1] + CHUNK < len(ids):
            starts.append(len(ids) - CHUNK)
        for s in starts:
            rows.append(dict(url=a["url"], text=enc.decode(ids[s:s + CHUNK]), n_tokens=len(ids[s:s + CHUNK])))
    return pd.DataFrame(rows)


def gold(chunks: pd.DataFrame):
    qs = [q for q in json.loads((RAW / "MultiHopRAG.json").read_text(encoding="utf-8")) if q["evidence_list"]]
    by_url = {u: g.index.to_numpy() for u, g in chunks.groupby("url")}
    normed = chunks.text.map(norm_ws).to_numpy()
    out, missing = [], 0
    for q in qs:
        rel = set()
        for ev in q["evidence_list"]:
            fact = norm_ws(ev["fact"])
            cand = by_url.get(ev["url"], [])
            hit = [i for i in cand if fact in normed[i]] or [i for i in cand if fact[:80] in normed[i]]
            missing += not hit
            rel.update(hit)
        out.append(dict(query=q["query"], question_type=q["question_type"], n_evidence=len(q["evidence_list"]),
                        relevant=sorted(int(i) for i in rel)))
    return pd.DataFrame(out), missing


def embed(texts, cache: Path):
    if cache.exists():
        return np.load(cache)
    # Same loader (buffer fix, fp16 on GPU) as the main-experiment GTE embeddings.
    from embedding_swap_k_selection import check_model, load_model
    m, _ = load_model("gte-large-en-v1.5")
    ref = json.loads((WS / "embeddings_gte-large-en-v1.5" / "embed_meta.json").read_text())["model_card_check"]
    got = check_model(m)
    if not np.allclose(got, ref, atol=0.2):
        raise RuntimeError(f"GTE sanity check mismatch: {got} vs {ref}")
    e = m.encode(list(texts), batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    np.save(cache, e.astype(np.float32))
    return e


def taguchi(scores):  # same rule as compute_taguchi_k.py (full corpus)
    s = np.sort(scores)[::-1]
    n = len(s)
    tail = int((n - 1) * 0.1)
    gaps = s[:n - 1 - tail] - s[1:n - tail]
    return int(min(max(int(np.argmax(gaps)) + 1 + 5, 1), 300))


def evt_cutoffs(top_scores):
    import surprise_adapter as sa
    import taa_k_adapter as ta
    lst = [float(x) for x in top_scores]
    return ta.taa_k_from_sorted_scores(lst)["K"], sa.surprise_k_from_sorted_scores(lst)["K"]


def f1_at(order, rel, k):
    hit = sum(1 for i in order[:k] if i in rel)
    p, r = hit / k, hit / len(rel)
    return 2 * p * r / (p + r) if hit else 0.0


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = build_chunks()
    q, missing = gold(chunks)
    q = q[q.relevant.map(len) > 0].reset_index(drop=True)
    print(f"chunks={len(chunks)} articles={chunks.url.nunique()} queries={len(q)} unmatched_evidence={missing}")
    D = cc.norm(embed(chunks.text, WORK / "gte_doc_emb.npy"))
    Q = cc.norm(embed(q["query"], WORK / "gte_query_emb.npy"))

    b = cc.exact_between_mean(D, chunks.url.to_numpy())
    g = b / (1 - b)
    S = D @ Q.T
    z = (S.max(0) - S) / S.std(0)
    sup = {"CASK": g * np.exp(-z / math.sqrt(g)).sum(0), "S1": np.exp(-z).sum(0)}
    order = np.argsort(-S, axis=0).T                        # per query, dense order
    top = -np.sort(-S, axis=0)[:POOL].T
    with ProcessPoolExecutor(8) as ex:
        evt = list(ex.map(evt_cutoffs, top, chunksize=16))
    K = pd.DataFrame({
        "CASK": np.minimum(np.maximum(np.ceil(sup["CASK"]), 1), CAP).astype(int),
        "S1 (uncalibrated)": np.minimum(np.maximum(np.ceil(sup["S1"]), 1), CAP).astype(int),
        "Adaptive-k": [taguchi(S[:, j]) for j in range(S.shape[1])],
        "TAA-k": [a for a, _ in evt], "Surprise": [s for _, s in evt],
        "Fixed-10": 10, "Fixed-100": 100, "Fixed-300": 300,
    })
    rel = [set(r) for r in q.relevant]
    oracle = []
    for j in range(len(q)):
        f = [f1_at(order[j], rel[j], k) for k in range(1, 301)]
        oracle.append(int(np.argmax(f)) + 1)
    q["K_oracle"], q["n_relevant_chunks"] = oracle, [len(r) for r in rel]

    rows, rng = [], np.random.default_rng(SEED)
    f1 = {m: np.array([f1_at(order[j], rel[j], int(K[m][j])) for j in range(len(q))]) for m in K}
    for m in K:
        k = K[m].to_numpy()
        rec = dict(method=m, mean_K=k.mean(), median_K=float(np.median(k)), F1=f1[m].mean(),
                   mae_oracle=float(np.mean(np.abs(k - q.K_oracle))),
                   median_log2_K_over_oracle=float(np.median(np.log2(k / q.K_oracle))),
                   rho_oracle=spearmanr(k, q.K_oracle).statistic if np.ptp(k) else np.nan,
                   rho_n_evidence=spearmanr(k, q.n_evidence).statistic if np.ptp(k) else np.nan)
        if m != "CASK":
            d = f1["CASK"] - f1[m]
            bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            rec.update(F1_CASK_minus=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5))
        for t, idx in q.groupby("question_type").groups.items():
            rec[f"F1_{t}"] = f1[m][idx].mean()
            rec[f"meanK_{t}"] = k[idx].mean()
        rows.append(rec)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    per = q.drop(columns=["relevant"]).join(K.add_prefix("K_"))
    per.to_csv(OUT / "per_query.csv", index=False)
    info = dict(n_chunks=len(chunks), n_articles=int(chunks.url.nunique()), n_queries=len(q),
                unmatched_evidence=missing, b=b, T=math.sqrt(g), T2=g,
                mean_relevant_chunks=float(q.n_relevant_chunks.mean()), mean_oracle_K=float(q.K_oracle.mean()),
                median_oracle_K=float(q.K_oracle.median()))
    (OUT / "corpus_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(json.dumps(info, indent=2))
    print(summ.round(3).T.to_string())


if __name__ == "__main__":
    main()
