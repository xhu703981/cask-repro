#!/usr/bin/env python3
"""Combine the three K-only embedding experiments; no model/API calls."""
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import pandas as pd


WS = _REPO
OUT = WS / "results" / "embedding_model_robustness"
KEYS = ["corpus", "qtype", "question_id"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gte = pd.read_csv(WS / "results/gte_mainline/full_common_component_vs_surprise/budgets.csv",
                      dtype={"question_id": str})
    gte["scope"] = gte.qtype.str.contains("global").map({True: "global", False: "local"})
    gte = gte.rename(columns={"K_common_component": "GTE"})
    qwen = pd.read_csv(WS / "results/embedding_swap_qwen3-embedding-0.6b/common_component_k_significance/per_query.csv",
                       dtype={"question_id": str}).rename(columns={"K_common_component": "Qwen3"})
    bge = pd.read_csv(WS / "results/embedding_swap_bge-m3/common_component_k_significance/per_query.csv",
                      dtype={"question_id": str}).rename(columns={"K_common_component": "BGE-M3"})
    mgte = pd.read_csv(WS / "results/embedding_swap_gte-multilingual-base/common_component_k_significance/per_query.csv",
                       dtype={"question_id": str}).rename(columns={"K_common_component": "mGTE"})
    joined = gte[KEYS + ["scope", "GTE"]].merge(qwen[KEYS + ["Qwen3"]], on=KEYS, validate="one_to_one")
    joined = joined.merge(bge[KEYS + ["BGE-M3"]], on=KEYS, validate="one_to_one")
    joined = joined.merge(mgte[KEYS + ["mGTE"]], on=KEYS, validate="one_to_one")
    if len(joined) != 360:
        raise RuntimeError(f"expected 360 matched queries, got {len(joined)}")
    joined.to_csv(OUT / "per_query_cross_model.csv", index=False)
    model_cols = ["GTE", "BGE-M3", "mGTE", "Qwen3"]
    joined[model_cols].corr(method="spearman").to_csv(OUT / "spearman_k.csv")

    gte_t1 = pd.read_csv(WS / "results/corpus_geometry_temperature_pilot/per_query_budgets.csv")
    gte_t1 = gte_t1[(gte_t1.corpus.isin(["ap_news", "podcast", "ect_qa"])) & (gte_t1.method == "K0_T1")]
    rows = []
    for label, d, t1 in [
        ("GTE-large-en-v1.5", gte.rename(columns={"GTE": "K"}), float(gte_t1.K.mean())),
        ("BGE-M3", bge.rename(columns={"BGE-M3": "K"}), float(bge.K_T1.mean())),
        ("GTE-multilingual-base", mgte.rename(columns={"mGTE": "K"}), float(mgte.K_T1.mean())),
        ("Qwen3-Embedding-0.6B", qwen.rename(columns={"Qwen3": "K"}), float(qwen.K_T1.mean())),
    ]:
        rows.append(dict(model=label, mean_K=float(d.K.mean()), mean_K_T1=t1,
                         mean_K_local=float(d.loc[d.scope == "local", "K"].mean()),
                         mean_K_global=float(d.loc[d.scope == "global", "K"].mean())))
    model_summary = pd.DataFrame(rows)
    model_summary.to_csv(OUT / "model_summary.csv", index=False)

    corr = joined[model_cols].corr(method="spearman")
    lines = ["# Cross-embedding K robustness", "",
             "GTE and BGE-M3 use 1024-dimensional normalized embeddings; mGTE and Qwen3 use 768 and 1024 dimensions respectively. The experiment is offline and K-only.", "",
             "| model | mean K | mean K at T=1 | local K | global K |",
             "|---|---:|---:|---:|---:|"]
    for r in model_summary.itertuples():
        lines.append(f"| {r.model} | {r.mean_K:.1f} | {r.mean_K_T1:.1f} | {r.mean_K_local:.1f} | {r.mean_K_global:.1f} |")
    lines += ["", "| K rank correlation | GTE | BGE-M3 | mGTE | Qwen3 |", "|---|---:|---:|---:|---:|"]
    for name in corr.index:
        lines.append(f"| {name} | {corr.loc[name, 'GTE']:.3f} | {corr.loc[name, 'BGE-M3']:.3f} | {corr.loc[name, 'mGTE']:.3f} | {corr.loc[name, 'Qwen3']:.3f} |")
    lines += ["", "The primary no-instruction robustness set is GTE, BGE-M3, and mGTE: all three show strong, significant local/global separation. Qwen3 is retained as a negative asymmetric-instruction sensitivity result rather than counted in the primary three-model replication.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(model_summary.round(3).to_string(index=False))
    print("\nSpearman K\n", corr.round(3).to_string())


if __name__ == "__main__":
    main()
