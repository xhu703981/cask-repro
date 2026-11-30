#!/usr/bin/env python3
"""Does the AutoQ wording "Across the dataset, " drive the local/global signal?

Every global question starts with that prefix. We strip it (capitalising the next word), re-embed
the global questions with GTE (same loader as the main experiment), recompute CASK budgets, and
also re-query the LLM-K baseline on the stripped questions (~$0.02). The oracle depth is unchanged
(it depends on relevance labels, not on the wording). Writes result for paper/12_reviewer_checks/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_common_component_k_significance as cc  # noqa: E402
from cask_reviewer_checks import load_corpora  # noqa: E402
from embedding_swap_k_selection import check_model, load_model  # noqa: E402
import llm_k_baseline as lk  # noqa: E402

WS = _REPO
PKG = WS / "results" / "paper"
OUT = PKG / "12_reviewer_checks"
PREFIX = "Across the dataset, "


def strip(q: str) -> str:
    if not q.startswith(PREFIX):
        return q
    rest = q[len(PREFIX):]
    return rest[:1].upper() + rest[1:]


def main():
    C = load_corpora()
    m, _ = load_model("gte-large-en-v1.5")
    ref = json.loads((WS / "embeddings_gte-large-en-v1.5" / "embed_meta.json").read_text())["model_card_check"]
    assert np.allclose(check_model(m), ref, atol=0.2)
    abl = pd.read_csv(PKG / "11_ablation" / "per_query_ablation.csv", dtype={"question_id": str}).set_index("question_id")

    rows = []
    for c, x in C.items():
        texts = [strip(t) for t in x["texts"]]
        changed = np.array([a != b for a, b in zip(texts, x["texts"])])
        Qs = x["Q"].copy()
        Qs[changed] = cc.norm(m.encode([t for t, ch in zip(texts, changed) if ch], batch_size=16,
                                       normalize_embeddings=True))
        b = cc.exact_between_mean(x["D"], x["docs"])
        g = b / (1 - b)
        for label, Q in (("original", x["Q"]), ("stripped", Qs)):
            S = x["D"] @ Q.T
            z = (S.max(0) - S) / S.std(0)
            K = np.minimum(np.maximum(np.ceil(g * np.exp(-z / math.sqrt(g)).sum(0)), 1), 350)
            top1 = np.sort(S, axis=0)[-1]
            for key, k, t1, txt in zip(x["keys"], K, top1, texts if label == "stripped" else x["texts"]):
                rows.append(dict(version=label, corpus=c, qtype=key[1], question_id=key[2],
                                 scope="global" if "global" in key[1] else "local", K_CASK=int(k), top1=float(t1),
                                 question=txt, K_oracle=abl.loc[key[2], "K_oracle"]))
    d = pd.DataFrame(rows)

    # LLM-K on stripped questions (original answers already in llm_k_baseline)
    load_dotenv(WS / "benchmarkqed" / ".env")
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1", timeout=120)
    st = d[d.version == "stripped"].reset_index(drop=True)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: lk.ask(client, r), st.itertuples()))
    llm_new = {r["question_id"]: r["K_llm"] for r in res}
    llm_old = pd.read_csv(PKG / "13_llm_k_baseline" / "per_query_llm_k.csv", dtype={"question_id": str}).set_index("question_id").K_llm
    d["K_llm"] = [llm_new[q] if v == "stripped" else llm_old[q] for v, q in zip(d.version, d.question_id)]
    d.to_csv(OUT / "phrase_ablation_per_query.csv", index=False)

    summ = []
    for (v, sig), _ in pd.DataFrame([(v, s) for v in ("original", "stripped") for s in ("K_CASK", "K_llm", "top1")],
                                    columns=["v", "s"]).groupby(["v", "s"]):
        h = d[d.version == v]
        aucs = [roc_auc_score((g.scope == "global").astype(int), g[sig]) for _, g in h.groupby("corpus")]
        cell = [spearmanr(g[sig], g.K_oracle).statistic for _, g in h.groupby(["corpus", "scope"])]
        summ.append(dict(version=v, signal=sig, auc_macro=np.mean(aucs), within_cell_rho=np.mean(cell),
                         mean_local=h[h.scope == "local"][sig].mean(), mean_global=h[h.scope == "global"][sig].mean()))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "phrase_ablation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))
    print(st.question.head(3).tolist())


if __name__ == "__main__":
    main()
