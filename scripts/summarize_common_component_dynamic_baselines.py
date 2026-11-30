#!/usr/bin/env python3
"""Aggregate the four full GTE dynamic-baseline comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

R = WS / "results" / "gte_mainline"
OUT = R / "common_component_dynamic_baselines"
SOURCES = {
    "Taguchi": R / "common_component_vs_taguchi",
    "TAA-k@top350": R / "common_component_vs_taa_k_top350",
    "Surprise@top350": R / "full_common_component_vs_surprise",
    "Self-Route": R / "common_component_vs_self_route",
}


def jread(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for baseline, src in SOURCES.items():
        st = pd.read_csv(src / "summary_stats.csv")
        for r in st.itertuples():
            mean_k_base = getattr(r, "mean_K_baseline", getattr(r, "mean_K_surprise", None))
            mean_tok_base = getattr(r, "mean_tok_baseline", getattr(r, "mean_tok_surprise", None))
            route_tok = 0.0
            if baseline == "Self-Route":
                routes = jread(R / "baselines_gen" / "routing_self_route.jsonl")
                wanted = None
                if r.group in ("ap_news", "podcast", "ect_qa"):
                    wanted = lambda x, c=r.group: x["corpus"] == c
                elif r.group in ("local", "global"):
                    wanted = lambda x, s=r.group: ("global" if "global" in x["qtype"] else "local") == s
                elif "/" in r.group:
                    corpus, scope = r.group.split("/")
                    wanted = lambda x, c=corpus, s=scope: x["corpus"] == c and ("global" if "global" in x["qtype"] else "local") == s
                selected = routes if wanted is None else [x for x in routes if wanted(x)]
                route_tok = sum(float(x.get("usage_prompt_tokens") or 0) + float(x.get("usage_completion_tokens") or 0)
                                for x in selected) / len(selected)
            rows.append(dict(
                baseline=baseline, group=r.group, n=int(r.n), wins=int(r.wins), losses=int(r.losses), ties=int(r.ties),
                win_rate=r.win_rate, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_vs_half=r.p_vs_half,
                mean_K_method=r.mean_K_method, mean_K_baseline=mean_k_base,
                mean_tok_method=r.mean_tok_method, mean_tok_baseline=mean_tok_base,
                mean_route_tokens=route_tok, mean_tok_baseline_incl_route=mean_tok_base + route_tok,
                method_token_change_vs_context=r.mean_tok_method / mean_tok_base - 1,
                method_token_change_vs_total=r.mean_tok_method / (mean_tok_base + route_tok) - 1))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "all_groups.csv", index=False)
    pooled = d[d.group == "pooled"].copy()
    pooled.to_csv(OUT / "pooled.csv", index=False)

    lines = ["# Common-component K0 vs dynamic baselines (GTE, 360 queries)", "",
             "All comparisons use the same GTE top-350, BGE reranker, generator, and bidirectional judge; only K selection differs.", "",
             "| baseline | WR [95% CI] | p vs .5 | W/L/T | K (method/base) | tokens (method/base) | method token change |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in pooled.itertuples():
        p = f"{r.p_vs_half:.2e}" if r.p_vs_half < .001 else f"{r.p_vs_half:.3f}"
        base_tok = r.mean_tok_baseline_incl_route if r.baseline == "Self-Route" else r.mean_tok_baseline
        lines.append(f"| {r.baseline} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {p} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.mean_K_method:.1f}/{r.mean_K_baseline:.1f} | "
                     f"{r.mean_tok_method:,.0f}/{base_tok:,.0f} | {(r.mean_tok_method/base_tok-1):+.1%} |")
    lines += ["", "Interpretation:", "",
              "- Common-component K0 is significantly better than Taguchi, TAA-k, and Self-Route.",
              "- Against Surprise, no significant quality difference is detected, while common-component K0 uses substantially fewer tokens.",
              "- Self-Route tokens in the table include its routing call; its answer-context-only mean is reported in `all_groups.csv`.",
              "- AB-RAG and DynamicRAG are excluded as legacy/abandoned baselines; fixed-budget comparisons are intentionally deferred.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(pooled.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
