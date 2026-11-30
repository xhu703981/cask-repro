#!/usr/bin/env python3
"""Select one GTE/BM25 RRF weight on the pre-existing 60-query annotation pilot.

The later 300-query annotation tranche is held out for validation.  Labels cover
the GTE top-500, so metrics are reported as conservative lower bounds whenever a
hybrid ranking introduces documents outside that judged pool.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")
sys.path.insert(0, str(WS / "scripts"))
import gte_k0_vs_k3_aq as g  # noqa: E402

R = WS / "results" / "gte_mainline"
OUT = R / "hybrid_no_reranker_full" / "weight_selection"
DATA = WS / "data"
EMB = WS / "embeddings_gte-large-en-v1.5"
BUDGETS = R / "full_common_component_vs_surprise" / "budgets.csv"
PILOT = R / "relevance_annotations" / "pilot_top500_stratified" / "annotations.jsonl"
HOLDOUT = R / "relevance_annotations" / "full_top500_remaining" / "annotations.jsonl"
RRF_K = 60
ALPHAS = np.round(np.linspace(0, 1, 21), 2)
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tok(s: str) -> list[str]:
    return TOKEN_RE.findall(str(s).lower())


def load_labels(path: Path) -> dict[tuple[str, str, str], dict[int, int]]:
    out: dict[tuple[str, str, str], dict[int, int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r["corpus"]), str(r["qtype"]), str(r["query_id"]))
            out.setdefault(key, {})[int(r["chunk_id"])] = int(r["label"])
    return out


def dcg(labels: list[int]) -> float:
    if not labels:
        return 0.0
    gains = np.power(2.0, np.asarray(labels, float)) - 1.0
    return float(np.sum(gains / np.log2(np.arange(2, len(labels) + 2))))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading qrels...", flush=True)
    pilot = load_labels(PILOT)
    holdout = load_labels(HOLDOUT)
    if len(pilot) != 60 or len(holdout) != 300 or set(pilot) & set(holdout):
        raise RuntimeError(f"unexpected dev/holdout split: {len(pilot)}/{len(holdout)}")
    all_labels = {**pilot, **holdout}
    budgets = pd.read_csv(BUDGETS, dtype={"question_id": str})
    k0 = {(r.corpus, r.qtype, r.question_id): min(350, max(1, int(r.K_common_component)))
          for r in budgets.itertuples()}
    qtext = {(c, t, str(q["id"])): q["text"]
             for c in g.CORPORA for t in g.QTYPES for q in g.queries(c, t)}
    rows = []
    for corpus in g.CORPORA:
        texts = pd.read_parquet(DATA / corpus / "text_units.parquet")["text"].astype(str).tolist()
        bm25 = BM25Okapi([tok(x) for x in texts])
        D = g.norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        for qtype in g.QTYPES:
            qs = g.queries(corpus, qtype)
            Q = g.norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            for q, qe in zip(qs, Q):
                key = (corpus, qtype, str(q["id"]))
                if key not in all_labels:
                    continue
                dense = np.asarray(D @ qe, float)
                lex = np.asarray(bm25.get_scores(tok(qtext[key])), float)
                do = np.argsort(-dense, kind="stable")
                bo = np.argsort(-lex, kind="stable")
                dr = np.empty(len(texts), np.int32); dr[do] = np.arange(1, len(texts) + 1)
                br = np.empty(len(texts), np.int32); br[bo] = np.arange(1, len(texts) + 1)
                labels = all_labels[key]
                ideal = sorted(labels.values(), reverse=True)
                nrel = max(1, sum(v >= 2 for v in labels.values()))
                split = "development_60" if key in pilot else "heldout_300"
                cutoffs = (10, 100, k0[key])
                for alpha in ALPHAS:
                    score = alpha / (RRF_K + dr) + (1.0 - alpha) / (RRF_K + br)
                    order = np.lexsort((dr, -score))[:max(cutoffs)]
                    for cutoff_name, cutoff in (("10", 10), ("100", 100), ("K0", k0[key])):
                        sel = order[:cutoff]
                        vals = [labels.get(int(i), 0) for i in sel]
                        judged = sum(int(i) in labels for i in sel)
                        rows.append(dict(split=split, corpus=corpus, qtype=qtype,
                                         scope="global" if "global" in qtype else "local",
                                         question_id=key[2], alpha_dense=float(alpha),
                                         alpha_bm25=float(1-alpha), cutoff=cutoff_name, K=cutoff,
                                         ndcg_lower_bound=dcg(vals) / dcg(ideal[:cutoff]) if dcg(ideal[:cutoff]) else np.nan,
                                         recall_known=sum(v >= 2 for v in vals) / nrel,
                                         judged_fraction=judged / cutoff))
        print(f"ranked {corpus}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_query_weight_sweep.csv", index=False)
    summary = d.groupby(["split", "cutoff", "alpha_dense", "alpha_bm25"], as_index=False).agg(
        n=("question_id", "size"), mean_ndcg=("ndcg_lower_bound", "mean"),
        mean_recall=("recall_known", "mean"), mean_judged_fraction=("judged_fraction", "mean"))
    summary.to_csv(OUT / "weight_sweep_summary.csv", index=False)
    dev = summary[(summary.split == "development_60") & (summary.cutoff == "K0")].copy()
    # Primary rule fixed in advance: best macro mean lower-bound nDCG at the actual K0.
    # Exact ties prefer more dense weight because qrels are dense-pooled and outsiders are unjudged.
    best = dev.sort_values(["mean_ndcg", "alpha_dense"], ascending=[False, False]).iloc[0]
    alpha = float(best.alpha_dense)
    selected = summary[(summary.alpha_dense == alpha) & (summary.cutoff == "K0")]
    dense = summary[(summary.alpha_dense == 1.0) & (summary.cutoff == "K0")]
    report = selected.merge(dense, on=["split", "cutoff"], suffixes=("_selected", "_dense"))
    # Paired bootstrap on the held-out per-query nDCG difference versus pure dense.
    h = d[(d.split == "heldout_300") & (d.cutoff == "K0") & d.alpha_dense.isin([alpha, 1.0])]
    w = h.pivot(index=["corpus", "qtype", "question_id"], columns="alpha_dense", values="ndcg_lower_bound")
    diff = (w[alpha] - w[1.0]).to_numpy(float)
    rng = np.random.default_rng(20260929)
    boot = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975])
    p = min(1.0, 2 * min(float((boot <= 0).mean()), float((boot >= 0).mean())))
    result = dict(alpha_dense=alpha, alpha_bm25=1-alpha, rrf_k=RRF_K,
                  selection_split="pre-existing pilot 60", selection_metric="mean lower-bound nDCG@K0",
                  holdout_n=300, holdout_delta_ndcg_vs_dense=float(diff.mean()),
                  holdout_delta_ci_lo=float(ci[0]), holdout_delta_ci_hi=float(ci[1]),
                  holdout_p_vs_dense=p)
    (OUT / "selected_weight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    table = report.to_csv(index=False).strip()
    lines = ["# Hybrid weight selection", "",
             "The dense weight was selected only on the pre-existing 60-query annotation pilot. "
             "The later 300-query tranche was held out. RRF k was fixed at the conventional value 60.", "",
             "Primary objective: macro mean lower-bound nDCG at each query's executed common-component K0. "
             "Passages outside the dense top-500 label pool count as unjudged/nonrelevant, so the metric is conservative for BM25.", "",
             f"Selected weights: **dense {alpha:.2f}, BM25 {1-alpha:.2f}**.", "",
             "```csv", table, "```", "",
             f"Held-out paired delta versus pure dense: {diff.mean():.4f} "
             f"(95% bootstrap CI [{ci[0]:.4f}, {ci[1]:.4f}], p={p:.4g}).", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
