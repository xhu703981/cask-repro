#!/usr/bin/env python3
"""External corpora: GraphRAG-Bench (Medical, Novel; "When to use Graphs in RAG", ICLR 2026; MIT).

Questions range from Fact Retrieval to Contextual Summarize / Creative Generation and carry a list of
paraphrased evidence statements. Two evaluations, no LLM calls:
  (1) label-free need proxy: correlation of K with the number of evidence statements, and separation of
      Fact Retrieval vs Contextual Summarize;
  (2) approximate IR: each statement is mapped to the chunk with the highest content-word coverage, kept
      only if coverage >= 0.8 ("silver" gold); F1 on the full-corpus GTE dense order, oracle depth on it.
b is the mean cosine over all chunk pairs (Medical is a single document; the pseudo-document check
shows b changes by < 0.002 with document granularity). Writes result for paper/15_graphrag_bench/.
"""
from __future__ import annotations

import collections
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
from multihop_rag_ir import embed, evt_cutoffs, f1_at, taguchi  # noqa: E402

WS = _REPO
RAW = WS.parent / "data" / "_raw" / "graphrag_bench" / "Datasets"
WORK = WS / "results" / "graphrag_bench"
OUT = WS / "results" / "paper" / "15_graphrag_bench"
CHUNK, STRIDE, CAP, POOL, COVER = 600, 500, 350, 350, 0.8
SEED = 20260930
STOP = set("the a an of and or to in on at by for with is was were are be been as that this it its from which "
           "who whom his her their he she they them has have had not but into also".split())
TYPES = ["Fact Retrieval", "Complex Reasoning", "Contextual Summarize", "Creative Generation"]


def words(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 2}


def load(name):
    enc = tiktoken.get_encoding("cl100k_base")
    c = json.loads((RAW / "Corpus" / f"{name}.json").read_text(encoding="utf-8"))
    rows = []
    for d in (c if isinstance(c, list) else [c]):
        ids = enc.encode(d["context"])
        starts = list(range(0, max(len(ids) - CHUNK, 0) + 1, STRIDE))
        if starts[-1] + CHUNK < len(ids):
            starts.append(len(ids) - CHUNK)
        rows += [dict(doc=d["corpus_name"], text=enc.decode(ids[s:s + CHUNK])) for s in starts]
    chunks = pd.DataFrame(rows)
    cw = [words(t) for t in chunks.text]
    inv = collections.defaultdict(set)
    for i, ws in enumerate(cw):
        for w in ws:
            inv[w].add(i)
    qs = json.loads((RAW / "Questions" / f"{name}_questions.json").read_text(encoding="utf-8"))
    out = []
    for x in qs:
        stats = [s for s in x["evidence"].split("; ") if s.strip()]
        rel, mapped = set(), 0
        for s in stats:
            ws = words(s)
            cand = collections.Counter(i for w in ws for i in inv.get(w, ()))
            if ws and cand:
                i, n = cand.most_common(1)[0]
                if n / len(ws) >= COVER:
                    rel.add(i)
                    mapped += 1
        out.append(dict(id=x["id"], question=x["question"], qtype=x["question_type"], n_statements=len(stats),
                        n_mapped=mapped, relevant=sorted(rel)))
    return chunks, pd.DataFrame(out)


def run(name):
    WORK.mkdir(parents=True, exist_ok=True)
    chunks, q = load(name)
    D = cc.norm(embed(chunks.text, WORK / f"{name}_doc_emb.npy"))
    Q = cc.norm(embed(q.question, WORK / f"{name}_query_emb.npy"))
    b_all = cc.exact_between_mean(D, np.arange(len(D)).astype(str))
    b_doc = cc.exact_between_mean(D, chunks.doc.to_numpy()) if chunks.doc.nunique() > 1 else np.nan
    g = b_all / (1 - b_all)
    S = D @ Q.T
    z = (S.max(0) - S) / S.std(0)
    top = -np.sort(-S, axis=0)[:POOL].T
    with ProcessPoolExecutor(8) as ex:
        evt = list(ex.map(evt_cutoffs, top, chunksize=16))
    K = pd.DataFrame({
        "CASK": np.minimum(np.maximum(np.ceil(g * np.exp(-z / math.sqrt(g)).sum(0)), 1), CAP).astype(int),
        "S1 (uncalibrated)": np.minimum(np.maximum(np.ceil(np.exp(-z).sum(0)), 1), CAP).astype(int),
        "Adaptive-k": [taguchi(S[:, j]) for j in range(S.shape[1])],
        "TAA-k": [a for a, _ in evt], "Surprise": [s for _, s in evt],
        "Fixed-10": 10, "Fixed-100": 100, "Fixed-300": 300,
    })
    srt = -np.sort(-S, axis=0)
    signals = dict(top1_similarity=srt[0], query_words=q.question.str.split().str.len().to_numpy(float))

    order = np.argsort(-S, axis=0).T
    has = q.relevant.map(len).to_numpy() > 0
    rel = [set(r) for r in q.relevant]
    oracle = np.array([int(np.argmax([f1_at(order[j], rel[j], k) for k in range(1, 301)])) + 1 if has[j] else -1
                       for j in range(len(q))])
    fs = q.qtype.isin(["Fact Retrieval", "Contextual Summarize"]).to_numpy()
    y = (q.qtype[fs] == "Contextual Summarize").astype(int)
    rng = np.random.default_rng(SEED)
    rows = []
    for m in list(K) + list(signals):
        k = K[m].to_numpy() if m in K else signals[m]
        const = np.ptp(k) == 0
        rec = dict(corpus=name, method=m, mean_K=float(np.mean(k)) if m in K else np.nan,
                   rho_n_statements=np.nan if const else spearmanr(k, q.n_statements).statistic,
                   auc_summarize_vs_fact=np.nan if const else roc_auc_score(y, k[fs]),
                   **{f"meanK_{t}": float(np.mean(k[q.qtype.to_numpy() == t])) if m in K else np.nan for t in TYPES})
        if m in K:
            f1 = np.array([f1_at(order[j], rel[j], int(k[j])) for j in np.flatnonzero(has)])
            rec.update(silver_F1=f1.mean(), silver_mae_oracle=float(np.mean(np.abs(k[has] - oracle[has]))),
                       silver_median_log2_bias=float(np.median(np.log2(k[has] / oracle[has]))),
                       silver_rho_oracle=np.nan if const else spearmanr(k[has], oracle[has]).statistic)
            rec["_f1"] = f1
        rows.append(rec)
    base = next(r["_f1"] for r in rows if r["method"] == "CASK")
    for r in rows:
        if "_f1" in r:
            if r["method"] != "CASK":
                d = base - r["_f1"]
                bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
                r.update(silver_F1_CASK_minus=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5))
            del r["_f1"]
    info = dict(corpus=name, n_chunks=len(chunks), n_docs=int(chunks.doc.nunique()), n_questions=len(q),
                b_all_pairs=b_all, b_cross_document=b_doc, T2=g,
                share_statements_mapped=float(q.n_mapped.sum() / q.n_statements.sum()),
                n_questions_with_silver_gold=int(has.sum()),
                mean_statements_by_type={t: float(q[q.qtype == t].n_statements.mean()) for t in TYPES},
                mean_silver_oracle_K=float(oracle[has].mean()), median_silver_oracle_K=float(np.median(oracle[has])))
    q.drop(columns=["relevant"]).assign(K_oracle_silver=oracle).join(K.add_prefix("K_")).to_csv(
        OUT / f"{name}_per_query.csv", index=False)
    return pd.DataFrame(rows), info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, infos = [], []
    for name in ("novel", "medical"):
        r, i = run(name)
        res.append(r)
        infos.append(i)
    summ = pd.concat(res, ignore_index=True)
    summ.to_csv(OUT / "summary.csv", index=False)
    (OUT / "corpus_info.json").write_text(json.dumps(infos, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(json.dumps(infos, indent=2))
    for name, g in summ.groupby("corpus", sort=False):
        print(f"\n== {name}")
        print(g.drop(columns="corpus").set_index("method").round(3).T.to_string())


if __name__ == "__main__":
    main()
