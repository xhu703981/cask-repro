#!/usr/bin/env python3
"""Aggregate the four full GTE fixed-budget comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

R = WS / "results" / "gte_mainline"
OUT = R / "common_component_fixed_baselines"
SOURCES = {
    "Fixed-10": R / "common_component_vs_fixed_10",
    "Fixed-100": R / "common_component_vs_fixed_100",
    "Fixed-300": R / "common_component_vs_fixed_300",
    "Fixed matched-mean": R / "common_component_vs_fixed_matched_mean",
}


def jread(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for baseline, src in SOURCES.items():
        st = pd.read_csv(src / "summary_stats.csv")
        for r in st.itertuples():
            rows.append(dict(
                baseline=baseline, group=r.group, n=int(r.n), wins=int(r.wins), losses=int(r.losses), ties=int(r.ties),
                win_rate=r.win_rate, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_vs_half=r.p_vs_half,
                mean_K_method=r.mean_K_method, mean_K_baseline=r.mean_K_baseline,
                mean_tok_method=r.mean_tok_method, mean_tok_baseline=r.mean_tok_baseline,
                method_token_change=r.mean_tok_method / r.mean_tok_baseline - 1))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "all_groups.csv", index=False)
    pooled = d[d.group == "pooled"].copy()
    pooled.to_csv(OUT / "pooled.csv", index=False)

    lines = ["# Common-component K0 vs fixed baselines (GTE, 360 queries)", "",
             "All comparisons use the same GTE top-350, BGE reranker, generator, and bidirectional judge; only K allocation differs.", "",
             "| baseline | WR [95% CI] | p vs .5 | W/L/T | K (method/base) | tokens (method/base) | method token change |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in pooled.itertuples():
        p = f"{r.p_vs_half:.2e}" if r.p_vs_half < .001 else f"{r.p_vs_half:.3f}"
        lines.append(f"| {r.baseline} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {p} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.mean_K_method:.1f}/{r.mean_K_baseline:.1f} | "
                     f"{r.mean_tok_method:,.0f}/{r.mean_tok_baseline:,.0f} | {r.method_token_change:+.1%} |")
    lines += ["", "Interpretation:", "",
              "- Common-component K0 strongly outperforms Fixed-10, at substantially higher cost.",
              "- Against Fixed-100, the method has a small, borderline quality advantage while using modestly more tokens.",
              "- Against Fixed-300, no significant quality difference is detected while the method uses about 61% fewer tokens.",
              "- Against the per-corpus matched-mean fixed budget (AP=100, Podcast=150, ECT=92), quality and average cost are statistically indistinguishable overall.",
              "- The matched-mean local slice trends toward fixed K; ECT-local significantly favors Fixed-92, which should be reported as a limitation/error-analysis target.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    # Completeness and canonical API cost audit.
    audits = []
    for label, src in SOURCES.items():
        baseline_id = src.name.removeprefix("common_component_vs_")
        answers = jread(R / "fixed_baselines_gen" / f"answers_{baseline_id}.jsonl")
        judgments = list(src.glob("judgments_*.jsonl"))
        jr = jread(judgments[0]) if judgments else []
        audits.append(dict(baseline=label, answer_rows=len(answers), answer_unique=len({(x["corpus"], x["qtype"], str(x["question_id"])) for x in answers}),
                           judgment_rows=len(jr), judgment_unique=len({(x["corpus"], x["qtype"], str(x["question_id"])) for x in jr}),
                           canonical_generation_cost=sum(float(x.get("usage_cost") or 0) for x in answers),
                           judge_cost=sum(float(x.get("usage_cost") or 0) for x in jr)))
    pd.DataFrame(audits).to_csv(OUT / "audit_costs.csv", index=False)
    print(pooled.round(4).to_string(index=False))
    print(pd.DataFrame(audits).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
