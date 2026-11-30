#!/usr/bin/env python3
"""Functional-form test on topic sub-corpora (no API calls).

The two exponents mainly trade off along one direction (overall correction strength), so we test
one-parameter families on the 21 distinct topic sub-corpora:
  theory split      K = g^lam * S_{g^(lam/2)}   (CASK is lam = 1)
  temperature only  K = S_{g^lam}
  multiplier only   K = g^lam * S_1
For each family: lam* minimising the spread (SD) of per-sub-corpus median log2(K/K_oracle), a
bootstrap CI for lam* (sub-corpora resampled within parent corpus), and leave-one-parent-out
validation (fit lam on two parents, evaluate spread and F1 on the held-out parent).
Writes result for paper/16_subcorpus/functional_form*.csv.
"""
import sys
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
import subcorpus_analysis as sa  # noqa: E402
from cask_reviewer_checks import Evaluator, load_corpora  # noqa: E402

PKG = _REPO / "results" / "paper"
OUT = PKG / "16_subcorpus"
LAMS = np.round(np.arange(0, 2.01, 0.1), 2)
FAMILIES = {"theory_split": lambda l: (l / 2, l), "temperature_only": lambda l: (l, 0.0),
            "multiplier_only": lambda l: (0.0, l)}
sa.ALPHAS = sorted({tuple(np.round(f(l), 3)) for f in FAMILIES.values() for l in LAMS})


def build():
    C, E = load_corpora(), Evaluator()
    keep = set(pd.read_csv(OUT / "topic_subcorpora_summary.csv").drop_duplicates(
        ["corpus", "n_chunks", "n_queries", "b"]).subcorpus)
    rows = []
    for c, x in C.items():  # same construction as subcorpus_analysis.py (part B)
        D, docs = x["D"], x["docs"]
        udocs, inv = np.unique(docs, return_inverse=True)
        cent = np.zeros((len(udocs), D.shape[1]))
        np.add.at(cent, inv, D)
        cent = cc.norm(cent)
        rel = {k: {cid for cid, l in E.lab[k].items() if l >= 2} for k in x["keys"]}
        top1 = (D @ x["Q"].T).argmax(0)
        for k in (2, 3, 4):
            lab_chunk = KMeans(k, n_init=10, random_state=sa.SEED).fit_predict(cent)[inv]
            for cl in range(k):
                name = f"{c}/k{k}/c{cl}"
                if name not in keep:
                    continue
                idx = np.flatnonzero(lab_chunk == cl)
                qs = [(key, x["Q"][i], rel[key]) for i, key in enumerate(x["keys"]) if lab_chunk[top1[i]] == cl]
                r = sa.evaluate_sub(D, docs, idx, qs)
                r["subcorpus"], r["parent"] = name, c
                rows.append(r)
    return pd.concat(rows, ignore_index=True)


def col(aT, aM, what="K"):
    return f"{what}_{round(aT, 3)}_{round(aM, 3)}"


def spread_f1(q, aT, aM):
    bias = q.groupby("subcorpus").apply(lambda h: np.median(np.log2(h[col(aT, aM)] / h.K_oracle)), include_groups=False)
    return float(bias.std()), float(q[col(aT, aM, "F1")].mean())


def main():
    q = build()
    assert q.subcorpus.nunique() == 21, q.subcorpus.nunique()
    rng = np.random.default_rng(sa.SEED)
    curves, summ, loo = [], [], []
    subs = q.drop_duplicates("subcorpus")[["subcorpus", "parent"]]
    groups = [g.subcorpus.to_numpy() for _, g in subs.groupby("parent")]
    for fam, f in FAMILIES.items():
        sd = {l: spread_f1(q, *f(l)) for l in LAMS}
        for l, (s, f1) in sd.items():
            curves.append(dict(family=fam, lam=l, spread=s, F1=f1))
        lam_star = min(LAMS, key=lambda l: sd[l][0])
        # bootstrap: resample sub-corpora within parent, recompute lam*
        per = {l: q.groupby("subcorpus").apply(lambda h, l=l: np.median(np.log2(h[col(*f(l))] / h.K_oracle)),
                                               include_groups=False) for l in LAMS}
        boots = []
        for _ in range(2000):
            pick = np.concatenate([rng.choice(g, len(g)) for g in groups])
            boots.append(min(LAMS, key=lambda l: per[l].loc[pick].std()))
        summ.append(dict(family=fam, lam_star=lam_star, spread_at_star=sd[lam_star][0], F1_at_star=sd[lam_star][1],
                         lam_star_ci_lo=np.percentile(boots, 2.5), lam_star_ci_hi=np.percentile(boots, 97.5),
                         spread_uncalibrated=sd[0.0][0],
                         spread_at_1=sd[1.0][0], F1_at_1=sd[1.0][1]))
        for held in subs.parent.unique():
            tr, te = q[q.parent != held], q[q.parent == held]
            l_fit = min(LAMS, key=lambda l: spread_f1(tr, *f(l))[0])
            # held-out: absolute calibration = median |bias| on held-out sub-corpora (spread within one parent
            # is small by construction), and F1
            hb = te.groupby("subcorpus").apply(lambda h: np.median(np.log2(h[col(*f(l_fit))] / h.K_oracle)), include_groups=False)
            h0 = te.groupby("subcorpus").apply(lambda h: np.median(np.log2(h[col(0.0, 0.0)] / h.K_oracle)), include_groups=False)
            loo.append(dict(family=fam, held_out=held, lam_fit=l_fit, heldout_mean_abs_bias=float(hb.abs().mean()),
                            heldout_mean_abs_bias_uncal=float(h0.abs().mean()),
                            heldout_F1=float(te[col(*f(l_fit), "F1")].mean()),
                            heldout_F1_uncal=float(te[col(0.0, 0.0, "F1")].mean())))
    pd.DataFrame(curves).to_csv(OUT / "functional_form_curves.csv", index=False)
    S, L = pd.DataFrame(summ), pd.DataFrame(loo)
    S.to_csv(OUT / "functional_form_summary.csv", index=False)
    L.to_csv(OUT / "functional_form_loo.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(3).to_string(index=False))
    print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
