#!/usr/bin/env python3
"""Mixture evaluation: subsample local+global to simulate realistic query mix.

For each corpus and each pi_local in {0.2, 0.5, 0.8}, draw B bootstrap mixtures
with n_local = round(pi * n), n_global = n - n_local (sampling with replacement
within scope), and report mean wr / token savings vs baselines.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(r"C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace")
OUT = WS / "results"
JUD = OUT / "judgments"
ANS = OUT / "answers"
RNG = np.random.default_rng(20260924)
N_BOOT = 2000
PI_LIST = [0.2, 0.5, 0.8]
CORPORA = ["ap_news", "podcast", "ect_qa"]
BASELINES = ["fixed_10_rr", "fixed_100_rr", "fixed_300_rr", "matched_mean_rr"]
METHOD = "residual_k3_rr"


def load_judgments(corpus: str, baseline: str) -> pd.DataFrame:
    p = JUD / f"{corpus}__{METHOD}__vs__{baseline}__judge_v2.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["question_id"] = df["question_id"].astype(str)
    df["score"] = df["overall"].map({"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0})
    return df


def load_tokens(corpus: str) -> pd.DataFrame:
    rows = []
    for method_dir in ANS.iterdir():
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        cdir = method_dir / corpus
        if not cdir.exists():
            continue
        for jf in cdir.glob("*.json"):
            qtype = jf.stem
            scope = "local" if "local" in qtype else "global"
            for a in json.loads(jf.read_text(encoding="utf-8")):
                rows.append(
                    dict(
                        question_id=str(a["question_id"]),
                        method=method,
                        scope=scope,
                        qtype=qtype,
                        k=a.get("k"),
                        context_tokens=a.get("context_tokens"),
                    )
                )
    return pd.DataFrame(rows)


def mixture_indices(n_loc: int, n_glo: int, n_draw_loc: int, n_draw_glo: int, rng) -> tuple[np.ndarray, np.ndarray]:
    loc_idx = rng.integers(0, n_loc, size=n_draw_loc)
    glo_idx = rng.integers(0, n_glo, size=n_draw_glo)
    return loc_idx, glo_idx


def main():
    summary_rows = []
    detail_rows = []

    for corpus in CORPORA:
        tok = load_tokens(corpus)
        adapt = tok[tok.method == METHOD][["question_id", "scope", "context_tokens", "k"]].rename(
            columns={"context_tokens": "tok_a", "k": "k_a"}
        )

        for baseline in BASELINES:
            jud = load_judgments(corpus, baseline)
            if len(jud) == 0:
                print(f"skip {corpus} {baseline}: no judgments", flush=True)
                continue
            base = tok[tok.method == baseline][["question_id", "context_tokens", "k"]].rename(
                columns={"context_tokens": "tok_b", "k": "k_b"}
            )
            df = jud.merge(adapt, on="question_id", how="inner", suffixes=("", "_tok"))
            # scope from judgment preferred
            if "scope_x" in df.columns:
                df["scope"] = df["scope_x"]
            df = df.merge(base, on="question_id", how="inner")
            df["tok_saved"] = df["tok_b"] - df["tok_a"]  # positive => adaptive saves

            loc = df[df.scope == "local"].reset_index(drop=True)
            glo = df[df.scope == "global"].reset_index(drop=True)
            n_loc, n_glo = len(loc), len(glo)
            if n_loc == 0 or n_glo == 0:
                print(f"skip {corpus} {baseline}: empty scope", flush=True)
                continue

            # reference: empirical balanced pool size = n_loc + n_glo
            n_total = n_loc + n_glo

            for pi in PI_LIST:
                n_draw_loc = int(round(pi * n_total))
                n_draw_glo = n_total - n_draw_loc
                # guard
                n_draw_loc = max(1, min(n_draw_loc, n_total - 1))
                n_draw_glo = n_total - n_draw_loc

                wr_boot = np.empty(N_BOOT)
                saved_boot = np.empty(N_BOOT)
                rel_boot = np.empty(N_BOOT)
                for b in range(N_BOOT):
                    li, gi = mixture_indices(n_loc, n_glo, n_draw_loc, n_draw_glo, RNG)
                    scores = np.concatenate([loc.score.to_numpy()[li], glo.score.to_numpy()[gi]])
                    saved = np.concatenate([loc.tok_saved.to_numpy()[li], glo.tok_saved.to_numpy()[gi]])
                    tok_b = np.concatenate([loc.tok_b.to_numpy()[li], glo.tok_b.to_numpy()[gi]])
                    wr_boot[b] = scores.mean()
                    saved_boot[b] = saved.mean()
                    rel_boot[b] = saved.mean() / tok_b.mean() if tok_b.mean() else np.nan

                # also one point estimate using all data reweighted? use bootstrap mean
                row = dict(
                    corpus=corpus,
                    baseline=baseline.replace("_rr", ""),
                    pi_local=pi,
                    n_total=n_total,
                    n_draw_local=n_draw_loc,
                    n_draw_global=n_draw_glo,
                    n_boot=N_BOOT,
                    wr_mean=float(wr_boot.mean()),
                    wr_ci_lo=float(np.quantile(wr_boot, 0.025)),
                    wr_ci_hi=float(np.quantile(wr_boot, 0.975)),
                    noninf=bool(np.quantile(wr_boot, 0.025) > 0.45),
                    superior=bool(np.quantile(wr_boot, 0.025) > 0.5),
                    tok_saved_mean=float(np.nanmean(saved_boot)),
                    tok_saved_ci_lo=float(np.nanquantile(saved_boot, 0.025)),
                    tok_saved_ci_hi=float(np.nanquantile(saved_boot, 0.975)),
                    rel_saved_mean=float(np.nanmean(rel_boot)),
                    rel_saved_ci_lo=float(np.nanquantile(rel_boot, 0.025)),
                    rel_saved_ci_hi=float(np.nanquantile(rel_boot, 0.975)),
                    # empirical scope wr for reference
                    wr_local_emp=float(loc.score.mean()),
                    wr_global_emp=float(glo.score.mean()),
                    mean_tok_a=float(df.tok_a.mean()),
                    mean_tok_b=float(df.tok_b.mean()),
                )
                summary_rows.append(row)
                detail_rows.append(row)
                print(
                    f"{corpus} vs {row['baseline']} pi={pi}: wr={row['wr_mean']:.3f} "
                    f"[{row['wr_ci_lo']:.3f},{row['wr_ci_hi']:.3f}] "
                    f"rel_saved={row['rel_saved_mean']:.1%}",
                    flush=True,
                )

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT / "significance_mixture_v2.csv", index=False)

    lines = [
        "# Mixture evaluation: random local+global traffic mix (judge v2)",
        "",
        "Simulates production where the local/global mix is unknown.",
        "For each corpus and π_local ∈ {0.2, 0.5, 0.8}, draw bootstrap mixtures of size n=n_local+n_global",
        "with n_local=round(π·n), sampling **with replacement within scope** (B=2000).",
        "Quality: adaptive=1 / TIE=0.5 / baseline=0. Token saved = tok_baseline − tok_adaptive.",
        "",
        "## vs fixed_10 / fixed_300 / matched_mean (main)",
        "",
    ]

    def add_table(baselines, title):
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| Corpus | π_local | vs | wr [95% CI] | non-inf | superior | rel token saved [95% CI] |"
        )
        lines.append("|--------|---------|----|-------------|---------|----------|-------------------------|")
        sub = sdf[sdf.baseline.isin(baselines)].sort_values(["corpus", "baseline", "pi_local"])
        for _, r in sub.iterrows():
            wr = f"{r.wr_mean:.3f} [{r.wr_ci_lo:.3f}, {r.wr_ci_hi:.3f}]"
            rel = f"{r.rel_saved_mean:.1%} [{r.rel_saved_ci_lo:.1%}, {r.rel_saved_ci_hi:.1%}]"
            lines.append(
                f"| {r.corpus} | {r.pi_local:.1f} | {r.baseline} | {wr} | "
                f"{'yes' if r.noninf else 'no'} | {'yes' if r.superior else 'no'} | {rel} |"
            )
        lines.append("")

    add_table(["fixed_10", "fixed_300"], "Deep vs shallow fixed (operating-regime stress)")
    add_table(["matched_mean"], "Matched-mean (allocation vs average depth under mix)")
    add_table(["fixed_100"], "Fixed-100 (AP-matched; stress other corpora)")

    # Stability: does ranking flip with pi?
    lines += ["## Stability readout", ""]
    for corpus in CORPORA:
        lines.append(f"### {corpus}")
        for bl in ["fixed_10", "fixed_300", "matched_mean"]:
            sub = sdf[(sdf.corpus == corpus) & (sdf.baseline == bl)].sort_values("pi_local")
            if len(sub) == 0:
                continue
            wr_range = sub.wr_mean.max() - sub.wr_mean.min()
            bits = ", ".join(
                f"π={r.pi_local:.1f}→wr={r.wr_mean:.3f}{'*sup' if r.superior else ('*ni' if r.noninf else '')}"
                for _, r in sub.iterrows()
            )
            lines.append(f"- vs {bl}: Δwr across π = {wr_range:.3f}; {bits}")
        lines.append("")

    lines += [
        "## Takeaway template",
        "- If residual stays non-inferior (or superior) across π while fixed-10/300 trade off quality vs tokens: adaptive is the robust default under unknown mix.",
        "- If wr vs matched_mean stays ≥0.5 across π: allocation value is not an artifact of the eval’s 50/50 balance.",
    ]

    md = OUT / "SUMMARY_mixture_v2.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'significance_mixture_v2.csv'}", flush=True)
    print(f"wrote {md}", flush=True)


if __name__ == "__main__":
    main()
