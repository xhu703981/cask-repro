#!/usr/bin/env python3
"""Reviewer-driven checks for CASK (no API calls). Writes result for paper/12_reviewer_checks/.

1. within_corpus_oracle.csv   Spearman(K, oracle K) within each corpus, for CASK variants and baselines.
2. simple_signals.csv         Local/global AUC and oracle correlation of cheap query-level signals
                              (query length, top-1 similarity, NQC, WIG) next to CASK.
3. alpha_grid.csv             Functional-form sensitivity: T = g^a_T inside the exponent, multiplier g^a_M,
                              g = b/(1-b); CASK is (a_T, a_M) = (0.5, 1).
4. pseudo_doc_b.csv           Sensitivity of b and K to what counts as a document (consecutive-chunk blocks).
5. distractor.csv             K when a query's corpus is merged with an unrelated corpus.
6. stratified_bootstrap_aq.csv Answer-quality win-rate CIs, plain vs corpus x qtype stratified bootstrap.
All K use the final formula K = ceil(g^a_M * S_{g^a_T}), executed min(K, 350).
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
import evaluate_gte_top500_annotation_pilot as ev  # noqa: E402

WS = _REPO
PKG = WS / "results" / "paper"
OUT = PKG / "12_reviewer_checks"
EMB = WS / "embeddings_gte-large-en-v1.5"
POOL = 350
SEED = 20260930
B = 10_000


# ---------------------------------------------------------------- data
def load_corpora():
    C = {}
    for c in cc.CORPORA:
        D = cc.norm(np.load(EMB / f"{c}_doc_emb.npy"))
        docs = pd.read_parquet(cc.DATA / c / "text_units.parquet", columns=["document_id"])["document_id"].astype(str).to_numpy()
        Q, keys, texts = [], [], []
        for t in cc.QTYPES:
            q = cc.norm(np.load(EMB / f"{c}_{t}_q_emb.npy"))
            qs = json.loads((cc.QUERIES / c / "queries" / f"{t}.json").read_text(encoding="utf-8"))
            Q.append(q)
            keys += [(c, t, str(x["id"])) for x in qs]
            texts += [x["text"] for x in qs]
        C[c] = dict(D=D, docs=docs, Q=np.vstack(Q), keys=keys, texts=texts)
    return C


def support(D, Q, T):
    S = D @ Q.T                                   # N x q
    z = (S.max(0) - S) / np.maximum(S.std(0), 1e-10)
    return np.exp(-z / T).sum(0)


def ceil_k(x):
    return np.minimum(np.maximum(np.ceil(x), 1), POOL).astype(int)


class Evaluator:
    def __init__(self):
        self.lab = defaultdict(dict)
        for p in (ev.PILOT_DIR / "annotations.jsonl", ev.REMAINING_DIR / "annotations.jsonl"):
            for r in ev.iter_jsonl(p):
                self.lab[(r["corpus"], r["qtype"], str(r["query_id"]))][int(r["chunk_id"])] = int(r["label"])
        pools = defaultdict(list)
        for raw, v in json.loads(ev.CACHE.read_text(encoding="utf-8")).items():
            c, t, q, cid = raw.split("|")
            pools[(c, t, q)].append((int(cid), float(v)))
        self.order = {k: [cid for cid, _ in sorted(v, key=lambda x: x[1], reverse=True)] for k, v in pools.items()}
        o = pd.read_csv(PKG / "07_per_query" / "retrieval_oracle_per_query.csv", dtype={"question_id": str})
        o = o[o.ranker == "gte_to_bge_rerank"]
        self.oracle = {(r.corpus, r.qtype, r.question_id): r.oracle_k_f1_1to300 for r in o.itertuples()}

    def f1(self, key, k):
        return ev.score(self.order[key], self.lab[key], int(k))["f1_at_top500"]


def scope(key):
    return "global" if "global" in key[1] else "local"


def calib_metrics(keys, K, E):
    """Scale/ordering metrics of a K assignment against the oracle depth."""
    d = pd.DataFrame(dict(corpus=[k[0] for k in keys], K=K, orc=[E.oracle[k] for k in keys],
                          f1=[E.f1(k, x) for k, x in zip(keys, K)]))
    bias = d.groupby("corpus").apply(lambda g: float(np.median(np.log2(g.K / g.orc))), include_groups=False)
    within = d.groupby("corpus").apply(lambda g: spearmanr(g.K, g.orc).statistic, include_groups=False)
    return dict(mean_K=d.K.mean(), F1=d.f1.mean(), mae=float(np.mean(np.abs(d.K - d.orc))),
                spread_log2=float(bias.max() - bias.min()), rho_within_mean=float(within.mean()),
                rho_pooled=spearmanr(d.K, d.orc).statistic,
                **{f"bias_{c}": bias[c] for c in bias.index}, **{f"rho_{c}": within[c] for c in within.index})


# ---------------------------------------------------------------- checks
def check_within_oracle(C, E, g):
    rows = []
    kmaps = {}
    for c, x in C.items():
        S = support(x["D"], x["Q"], math.sqrt(g[c]))
        for k, v in zip(x["keys"], ceil_k(g[c] * S)):
            kmaps.setdefault("CASK", {})[k] = v
    m = pd.read_csv(PKG / "07_per_query" / "retrieval_metrics_per_query.csv", dtype={"question_id": str})
    m = m[(m.ranker == "gte_to_bge_rerank") & (m.method != "common-component")]
    for r in m.itertuples():
        kmaps.setdefault(r.method, {})[(r.corpus, r.qtype, r.question_id)] = r.k_scored
    for meth, km in kmaps.items():
        keys = list(km)
        d = pd.DataFrame(dict(corpus=[k[0] for k in keys], K=[km[k] for k in keys], orc=[E.oracle[k] for k in keys]))
        rec = dict(method=meth, rho_pooled=spearmanr(d.K, d.orc).statistic)
        for c, gg in d.groupby("corpus"):
            rec[f"rho_{c}"] = spearmanr(gg.K, gg.orc).statistic if gg.K.nunique() > 1 else np.nan
        rec["rho_within_mean"] = np.nanmean([rec[f"rho_{c}"] for c in cc.CORPORA])
        rows.append(rec)
    return pd.DataFrame(rows), kmaps["CASK"]


def check_simple_signals(C, E, cask):
    rows = []
    for c, x in C.items():
        S = x["D"] @ x["Q"].T
        srt = -np.sort(-S, axis=0)
        mu = S.mean(0)
        sig = dict(
            query_words=np.array([len(t.split()) for t in x["texts"]], float),
            top1_similarity=srt[0],
            NQC_100=srt[:100].std(0) / np.abs(mu),
            WIG_10=srt[:10].mean(0) - mu,
            CASK=np.array([cask[k] for k in x["keys"]], float),
        )
        y = np.array([scope(k) == "global" for k in x["keys"]], int)
        orc = np.array([E.oracle[k] for k in x["keys"]])
        for name, v in sig.items():
            auc = roc_auc_score(y, v)
            rows.append(dict(signal=name, corpus=c, auc_global_vs_local=auc,
                             auc_either_direction=max(auc, 1 - auc),
                             rho_oracle=spearmanr(v, orc).statistic))
    d = pd.DataFrame(rows)
    macro = d.groupby("signal")[["auc_global_vs_local", "auc_either_direction", "rho_oracle"]].mean().reset_index()
    macro["corpus"] = "macro"
    return pd.concat([d, macro], ignore_index=True)


def check_alpha_grid(C, E, g):
    rows = []
    for aT in (0.0, 0.25, 0.5, 0.75, 1.0):
        sup = {c: support(x["D"], x["Q"], g[c] ** aT) for c, x in C.items()}
        for aM in (0.0, 0.5, 1.0, 1.5, 2.0):
            keys, K = [], []
            for c, x in C.items():
                keys += x["keys"]
                K += list(ceil_k(g[c] ** aM * sup[c]))
            rows.append(dict(alpha_T=aT, alpha_M=aM, is_cask=int(aT == 0.5 and aM == 1.0),
                             **calib_metrics(keys, K, E)))
    return pd.DataFrame(rows)


def check_pseudo_docs(C, E):
    rows = []
    for c, x in C.items():
        docs = x["docs"]
        pos = pd.Series(range(len(docs))).groupby(docs).cumcount().to_numpy()  # chunk index within its document
        for m in (1, 2, 5, 10, 20, 0):  # 0 = original documents
            lab = docs if m == 0 else np.char.add(docs.astype(str), (pos // m).astype(str))
            if m == 1:
                lab = np.arange(len(docs)).astype(str)
            b = cc.exact_between_mean(x["D"], lab)
            gm = b / (1 - b)
            K = ceil_k(gm * support(x["D"], x["Q"], math.sqrt(gm)))
            met = calib_metrics(x["keys"], list(K), E)
            rows.append(dict(corpus=c, block_chunks="document" if m == 0 else m, n_pseudo_docs=len(set(lab)),
                             b=b, T2=gm, mean_K=met["mean_K"], bias_log2=met[f"bias_{c}"], F1=met["F1"],
                             rho_oracle=met[f"rho_{c}"]))
    return pd.DataFrame(rows)


def check_distractor(C, g):
    rows = []
    for a in cc.CORPORA:
        for bb in cc.CORPORA:
            if a == bb:
                continue
            D = np.vstack([C[a]["D"], C[bb]["D"]])
            docs = np.concatenate([np.char.add("A", C[a]["docs"].astype(str)), np.char.add("B", C[bb]["docs"].astype(str))])
            bm = cc.exact_between_mean(D, docs)
            gm = bm / (1 - bm)
            K_alone = ceil_k(g[a] * support(C[a]["D"], C[a]["Q"], math.sqrt(g[a])))
            K_merged = ceil_k(gm * support(D, C[a]["Q"], math.sqrt(gm)))
            K_merged_ownT = ceil_k(g[a] * support(D, C[a]["Q"], math.sqrt(g[a])))
            sc = np.array([scope(k) for k in C[a]["keys"]])
            for s in ("local", "global"):
                msk = sc == s
                rows.append(dict(query_corpus=a, distractor=bb, scope=s, N_alone=len(C[a]["D"]), N_merged=len(D),
                                 b_alone=g[a] / (1 + g[a]), b_merged=bm,
                                 mean_K_alone=K_alone[msk].mean(), mean_K_merged=K_merged[msk].mean(),
                                 mean_K_merged_own_b=K_merged_ownT[msk].mean(),
                                 median_ratio_merged_own_b=float(np.median(K_merged_ownT[msk] / K_alone[msk]))))
    return pd.DataFrame(rows)


def check_stratified_bootstrap():
    rng = np.random.default_rng(SEED)
    rows = []
    for f in sorted((PKG / "07_per_query").glob("aq_*_per_query.csv")):
        d = pd.read_csv(f)
        x = d.score.to_numpy(float)
        strata = (d.corpus + "|" + d.qtype).to_numpy()
        idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        plain = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
        strat = [np.concatenate([x[rng.choice(i, len(i))] for i in idx]).mean() for _ in range(B)]
        rows.append(dict(baseline=f.stem.replace("aq_", "").replace("_per_query", ""), n=len(x), win_rate=x.mean(),
                         plain_ci_lo=np.percentile(plain, 2.5), plain_ci_hi=np.percentile(plain, 97.5),
                         strat_ci_lo=np.percentile(strat, 2.5), strat_ci_hi=np.percentile(strat, 97.5)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = load_corpora()
    E = Evaluator()
    g = {c: (lambda b: b / (1 - b))(cc.exact_between_mean(x["D"], x["docs"])) for c, x in C.items()}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    w, cask = check_within_oracle(C, E, g)
    w.to_csv(OUT / "within_corpus_oracle.csv", index=False)
    print("\n# 1 within-corpus oracle rho\n", w.round(3).to_string(index=False))
    s = check_simple_signals(C, E, cask)
    s.to_csv(OUT / "simple_signals.csv", index=False)
    print("\n# 2 simple signals (macro)\n", s[s.corpus == "macro"].round(3).to_string(index=False))
    a = check_alpha_grid(C, E, g)
    a.to_csv(OUT / "alpha_grid.csv", index=False)
    print("\n# 3 alpha grid\n", a[["alpha_T", "alpha_M", "mean_K", "F1", "mae", "spread_log2", "rho_within_mean", "rho_pooled"]].round(3).to_string(index=False))
    p = check_pseudo_docs(C, E)
    p.to_csv(OUT / "pseudo_doc_b.csv", index=False)
    print("\n# 4 pseudo documents\n", p.round(3).to_string(index=False))
    dd = check_distractor(C, g)
    dd.to_csv(OUT / "distractor.csv", index=False)
    print("\n# 5 distractor corpora\n", dd.round(3).to_string(index=False))
    sb = check_stratified_bootstrap()
    sb.to_csv(OUT / "stratified_bootstrap_aq.csv", index=False)
    print("\n# 6 stratified bootstrap\n", sb.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
