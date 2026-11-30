#!/usr/bin/env python3
"""Step-by-step ablation of CASK (no API calls).

Variants (GTE-large-en-v1.5, executed K = min(K, 350)):
  S1        K = ceil(S_1)               soft support, T = 1
  S_T       K = ceil(S_T)               + common-component temperature
  T2S1      K = ceil(T^2 * S_1)         + energy multiplier only
  CASK      K = ceil(T^2 * S_T)         both
  Nref      K = ceil(S_T * 3037 / N)    earlier size rescaling, for reference only

Metrics: within-corpus AUC (global vs local), agreement with the oracle depth (F1-optimal cutoff
on the reranked list under the primary LLM labels), and retrieval F1 at the executed cutoff.
Writes result for paper/11_ablation/.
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
import embedding_common_component_k_significance as cc  # noqa: E402  (norm, exact_between_mean, query_support)
import evaluate_gte_top500_annotation_pilot as ev  # noqa: E402  (score, CACHE, annotation dirs)

WS = _REPO
PKG = WS / "results" / "paper"
OUT = PKG / "11_ablation"
EMB = WS / "embeddings_gte-large-en-v1.5"
POOL = 350
SEED = 20260930
B = 5_000
VARIANTS = ["S1", "S_T", "T2S1", "CASK", "Nref"]


def budgets() -> pd.DataFrame:
    rows = []
    for corpus in cc.CORPORA:
        D = cc.norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        labels = pd.read_parquet(cc.DATA / corpus / "text_units.parquet",
                                 columns=["document_id"])["document_id"].astype(str).to_numpy()
        b = cc.exact_between_mean(D, labels)
        T = math.sqrt(b / (1 - b))
        for qtype in cc.QTYPES:
            Q = cc.norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            qs = json.loads((cc.QUERIES / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            s1, st = cc.query_support(D, Q, 1.0), cc.query_support(D, Q, T)
            for q, a, c in zip(qs, s1, st):
                raw = {"S1": a, "S_T": c, "T2S1": T * T * a, "CASK": T * T * c, "Nref": c * 3037 / len(D)}
                rows.append(dict(corpus=corpus, qtype=qtype, question_id=str(q["id"]), b=b, T=T, S_T=c,
                                 scope="global" if "global" in qtype else "local",
                                 **{f"K_{v}": min(max(math.ceil(x), 1), POOL) for v, x in raw.items()}))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = budgets()
    ref = pd.read_csv(PKG / "00_key_tables" / "gte_budgets_360.csv", dtype={"question_id": str})
    chk = d.merge(ref[["corpus", "qtype", "question_id", "raw_support", "K_common_component"]],
                  on=["corpus", "qtype", "question_id"], validate="one_to_one")
    if len(chk) != 360 or not np.allclose(chk.S_T, chk.raw_support) or (chk.K_Nref != chk.K_common_component).any():
        raise RuntimeError("reproduction check failed against gte_budgets_360.csv")

    lab = defaultdict(dict)
    for p in (ev.PILOT_DIR / "annotations.jsonl", ev.REMAINING_DIR / "annotations.jsonl"):
        for r in ev.iter_jsonl(p):
            lab[(r["corpus"], r["qtype"], str(r["query_id"]))][int(r["chunk_id"])] = int(r["label"])
    cache = json.loads(ev.CACHE.read_text(encoding="utf-8"))
    pools = defaultdict(list)
    for raw, v in cache.items():
        c, t, q, cid = raw.split("|")
        pools[(c, t, q)].append((int(cid), float(v)))
    orc = pd.read_csv(PKG / "07_per_query" / "retrieval_oracle_per_query.csv", dtype={"question_id": str})
    orc = orc[orc.ranker == "gte_to_bge_rerank"].set_index(["corpus", "qtype", "question_id"]).oracle_k_f1_1to300

    for r in d.itertuples():
        key = (r.corpus, r.qtype, r.question_id)
        order = [cid for cid, _ in sorted(pools[key], key=lambda x: x[1], reverse=True)]
        for v in VARIANTS:
            d.loc[r.Index, f"F1_{v}"] = ev.score(order, lab[key], getattr(r, f"K_{v}"))["f1_at_top500"]
        d.loc[r.Index, "K_oracle"] = orc[key]
    d.to_csv(OUT / "per_query_ablation.csv", index=False)

    rng = np.random.default_rng(SEED)
    rows = []
    for v in VARIANTS:
        rec = dict(variant=v, mean_K=d[f"K_{v}"].mean())
        for c, g in d.groupby("corpus"):
            y = (g.scope == "global").astype(int)
            rec[f"auc_{c}"] = roc_auc_score(y, g[f"K_{v}"])
            rec[f"meanK_{c}"] = g[f"K_{v}"].mean()
            rec[f"median_log2_K_over_oracle_{c}"] = float(np.median(np.log2(g[f"K_{v}"] / g.K_oracle)))
            rec[f"F1_{c}"] = g[f"F1_{v}"].mean()
        rec["auc_macro"] = np.mean([rec[f"auc_{c}"] for c in cc.CORPORA])
        rec["spearman_oracle_pooled"] = spearmanr(d[f"K_{v}"], d.K_oracle).statistic
        rec["mae_oracle"] = float(np.mean(np.abs(d[f"K_{v}"] - d.K_oracle)))
        rec["F1_pooled"] = d[f"F1_{v}"].mean()
        if v != "CASK":  # paired F1 difference CASK minus this variant
            delta = (d["F1_CASK"] - d[f"F1_{v}"]).to_numpy()
            bs = [rng.choice(delta, len(delta)).mean() for _ in range(B)]
            rec["F1_CASK_minus_variant"] = delta.mean()
            rec["ci_lo"], rec["ci_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "ablation_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.round(3).T.to_string())


if __name__ == "__main__":
    main()
