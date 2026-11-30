#!/usr/bin/env python3
"""Compute residual-k3 budgets for multihop_rag + ect_qa; summarize by local/global."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k")
WS = ROOT / "residual_k3_workspace"
B = WS / "benchmarkqed"
EMB = B / "embeddings"
OUT = WS / "k_budgets"
OUT.mkdir(parents=True, exist_ok=True)

CORPORA = ["ap_news", "podcast", "ect_qa"]  # mainline corpora in this workspace
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
KSTAR = 3  # residual-k3


def support(c: np.ndarray) -> float:
    s = float(np.std(c))
    return float(np.exp((c - c.max()) / s).sum()) if s > 1e-10 else 1.0


def budget(k: float) -> int:
    return int(min(300, max(1, math.ceil(k)))) if np.isfinite(k) else 1


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def residual_ksup(D: np.ndarray, q: np.ndarray, order: np.ndarray, k: int) -> tuple[float, float]:
    """Return (ksup0, ksup_after_topk)."""
    c0 = D @ q
    k0 = support(c0)
    kk = min(k, len(order), D.shape[0])
    if kk <= 0:
        return k0, k0
    basis = D[order[:kk]].T
    Qb, _ = np.linalg.qr(basis, mode="reduced")
    coef = D @ Qb
    Dp = norm(D - coef @ Qb.T)
    return k0, support(Dp @ q)


def main():
    t0 = time.time()
    rows = []
    for corpus in CORPORA:
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        print(f"{corpus} D={D.shape}", flush=True)
        for qtype in QTYPES:
            qpath = B / corpus / "queries" / f"{qtype}.json"
            epath = EMB / f"{corpus}_{qtype}_q_emb.npy"
            if not qpath.exists() or not epath.exists():
                print(f"  skip {corpus}/{qtype}: missing", flush=True)
                continue
            qs = json.loads(qpath.read_text(encoding="utf-8"))
            Q = norm(np.load(epath))
            assert len(qs) == len(Q), (corpus, qtype, len(qs), len(Q))
            for qobj, qe in zip(qs, Q):
                c = D @ qe
                order = np.argsort(-c)
                ksup0, ksup3 = residual_ksup(D, qe, order, KSTAR)
                scope = "local" if "local" in qtype else "global"
                rows.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        scope=scope,
                        question_id=str(qobj["id"]),
                        ksup0=ksup0,
                        K0=budget(ksup0),
                        ksup3=ksup3,
                        K3=budget(ksup3),
                        top1=float(c[order[0]]),
                        top1_top10_gap=float(c[order[0]] - c[order[9]]),
                    )
                )
            print(f"  {qtype}: {len(qs)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_query_k3.csv", index=False)

    def summarize(g):
        k = g["K3"]
        return pd.Series(
            dict(
                n=len(k),
                mean=k.mean(),
                median=k.median(),
                p10=k.quantile(0.10),
                p90=k.quantile(0.90),
                min=k.min(),
                max=k.max(),
                frac_le10=(k <= 10).mean(),
                frac_le30=(k <= 30).mean(),
                frac_ge100=(k >= 100).mean(),
                frac_ge250=(k >= 250).mean(),
                frac_cap300=(k >= 300).mean(),
                mean_ksup0=g["ksup0"].mean(),
                mean_ksup3=g["ksup3"].mean(),
            )
        )

    by_qtype = df.groupby(["corpus", "qtype"], sort=True).apply(summarize).reset_index()
    by_scope = df.groupby(["corpus", "scope"], sort=True).apply(summarize).reset_index()
    by_qtype.to_csv(OUT / "by_qtype_k3.csv", index=False)
    by_scope.to_csv(OUT / "by_scope_k3.csv", index=False)

    # stratification: local mean vs global mean within corpus+data/activity family
    strat_rows = []
    for corpus in df.corpus.unique():
        for family in ["data", "activity"]:
            loc = df[(df.corpus == corpus) & (df.qtype == f"{family}_local")]["K3"]
            glo = df[(df.corpus == corpus) & (df.qtype == f"{family}_global")]["K3"]
            if len(loc) == 0 or len(glo) == 0:
                continue
            strat_rows.append(
                dict(
                    corpus=corpus,
                    family=family,
                    local_mean=loc.mean(),
                    global_mean=glo.mean(),
                    local_median=loc.median(),
                    global_median=glo.median(),
                    gap_mean=glo.mean() - loc.mean(),
                    local_smaller=glo.mean() > loc.mean(),
                    local_frac_le10=(loc <= 10).mean(),
                    global_frac_le10=(glo <= 10).mean(),
                    local_frac_ge100=(loc >= 100).mean(),
                    global_frac_ge100=(glo >= 100).mean(),
                )
            )
    strat = pd.DataFrame(strat_rows)
    strat.to_csv(OUT / "stratification_local_vs_global.csv", index=False)

    # potential failure flags: very small K on global, or inverted local>global
    fails = []
    for r in strat.itertuples():
        notes = []
        if not r.local_smaller:
            notes.append("inverted_local_ge_global")
        if r.global_frac_le10 >= 0.1:
            notes.append("global_many_tiny_K")
        if r.local_frac_le10 >= 0.2:
            notes.append("local_many_tiny_K")
        if r.gap_mean < 5:
            notes.append("weak_gap")
        fails.append(dict(corpus=r.corpus, family=r.family, notes=";".join(notes) or "ok", **{c: getattr(r, c) for c in strat.columns if c not in ("corpus", "family")}))
    pd.DataFrame(fails).to_csv(OUT / "failure_flags.csv", index=False)

    print("\n=== by_scope K3 ===", flush=True)
    print(by_scope.to_string(index=False), flush=True)
    print("\n=== stratification ===", flush=True)
    print(strat.to_string(index=False), flush=True)
    print("\n=== by_qtype ===", flush=True)
    print(by_qtype.to_string(index=False), flush=True)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
