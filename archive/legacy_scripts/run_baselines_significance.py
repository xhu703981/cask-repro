#!/usr/bin/env python3
"""Bootstrap significance: residual-k3_rr vs four dynamic-K baselines (AQ judge v2)."""
from __future__ import annotations

import math
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

WS = _REPO
OUT = WS / "results"
FLAT = OUT / "judgments_flat_baselines_aq_judge_v2.csv"
BUDGET = OUT / "budget_tokens_baselines_aq.csv"

SEED = 20260925
N_BOOT = 10000
RNG = np.random.default_rng(SEED)

METHOD = "residual_k3_rr"
BASELINES = ["taguchi", "taa_k_top350", "surprise_top350", "self_route"]
CORPORA = ["ap_news", "podcast", "ect_qa", "ALL"]


def wr_scores(overall: pd.Series) -> np.ndarray:
    m = {"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}
    return overall.map(m).astype(float).to_numpy()


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    n = len(x)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = float(RNG.choice(x, size=n, replace=True).mean())
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def bootstrap_p_vs_half(scores: np.ndarray, n_boot: int = N_BOOT) -> float:
    """Two-sided bootstrap p for H0: E[score]=0.5 (paired mean wr vs chance)."""
    x = np.asarray(scores, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    n = len(x)
    obs = float(x.mean())
    # center under H0
    x0 = x - obs + 0.5
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = float(RNG.choice(x0, size=n, replace=True).mean())
    # two-sided: as extreme as observed relative to 0.5
    extreme = np.abs(means - 0.5) >= abs(obs - 0.5)
    p = (extreme.sum() + 1) / (n_boot + 1)  # +1 continuity
    return float(min(1.0, p))


def sign_test_p(overall: pd.Series) -> tuple[int, int, int, float]:
    wins = int((overall == "adaptive").sum())
    losses = int((overall == "baseline").sum())
    ties = int((overall == "TIE").sum())
    n = wins + losses
    if n == 0:
        return wins, losses, ties, float("nan")
    if scipy_stats is not None:
        p = float(scipy_stats.binomtest(wins, n=n, p=0.5, alternative="two-sided").pvalue)
    else:
        z = (wins - n / 2 - 0.5 * np.sign(wins - n / 2)) / math.sqrt(n / 4)
        p = float(math.erfc(abs(z) / math.sqrt(2)))
    return wins, losses, ties, p


def wilcoxon_p(diffs: np.ndarray) -> float:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    diffs = diffs[diffs != 0]
    if len(diffs) < 5:
        return float("nan")
    if scipy_stats is not None:
        try:
            return float(scipy_stats.wilcoxon(diffs, alternative="two-sided").pvalue)
        except ValueError:
            return float("nan")
    pos = int((diffs > 0).sum())
    neg = int((diffs < 0).sum())
    n = pos + neg
    if n == 0:
        return float("nan")
    z = (pos - n / 2) / math.sqrt(n / 4)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def summarize(jsub: pd.DataFrame, tp: pd.DataFrame, corpus: str, baseline: str, stratum: str) -> dict:
    n = len(jsub)
    wins, losses, ties, p_sign = sign_test_p(jsub["overall"])
    scores = wr_scores(jsub["overall"])
    wr, wr_lo, wr_hi = bootstrap_mean_ci(scores)
    # delta = wr - 0.5
    d_scores = scores - 0.5
    d_wr, d_lo, d_hi = bootstrap_mean_ci(d_scores)
    p_boot = bootstrap_p_vs_half(scores)

    row = dict(
        corpus=corpus,
        baseline=baseline,
        stratum=stratum,
        n=n,
        wins=wins,
        losses=losses,
        ties=ties,
        residual_wr=wr,
        wr_ci_lo=wr_lo,
        wr_ci_hi=wr_hi,
        delta_wr=d_wr,
        delta_wr_ci_lo=d_lo,
        delta_wr_ci_hi=d_hi,
        p_boot_vs_0_5=p_boot,
        sign_test_p=p_sign,
        wr_sig_05=bool(np.isfinite(p_boot) and p_boot < 0.05),
        superior_wr_ci_gt_0_5=bool(np.isfinite(wr_lo) and wr_lo > 0.5),
    )

    if tp is not None and len(tp):
        ids = set(jsub["question_id"].astype(str))
        t = tp[tp["question_id"].astype(str).isin(ids)].drop_duplicates("question_id")
        # delta_tok = residual - baseline; negative => residual cheaper
        d = (t["tok_residual"] - t["tok_baseline"]).to_numpy(dtype=float)
        mean_d, d_lo, d_hi = bootstrap_mean_ci(d)
        mean_r = float(np.nanmean(t["tok_residual"]))
        mean_b = float(np.nanmean(t["tok_baseline"]))
        row.update(
            n_token=int(len(t)),
            mean_tok_residual=mean_r,
            mean_tok_baseline=mean_b,
            delta_tok=mean_d,
            delta_tok_ci_lo=d_lo,
            delta_tok_ci_hi=d_hi,
            rel_delta_vs_baseline=(mean_d / mean_b) if mean_b else float("nan"),
            wilcoxon_p_delta_tok=wilcoxon_p(d),
            tok_sig_05=bool(np.isfinite(wilcoxon_p(d)) and wilcoxon_p(d) < 0.05),
            mean_k_residual=float(np.nanmean(t["k_residual"])) if "k_residual" in t else float("nan"),
            mean_k_baseline=float(np.nanmean(t["k_baseline"])) if "k_baseline" in t else float("nan"),
        )
    else:
        row.update(
            n_token=0,
            mean_tok_residual=float("nan"),
            mean_tok_baseline=float("nan"),
            delta_tok=float("nan"),
            delta_tok_ci_lo=float("nan"),
            delta_tok_ci_hi=float("nan"),
            rel_delta_vs_baseline=float("nan"),
            wilcoxon_p_delta_tok=float("nan"),
            tok_sig_05=False,
            mean_k_residual=float("nan"),
            mean_k_baseline=float("nan"),
        )
    return row


def main():
    jud = pd.read_csv(FLAT)
    jud["question_id"] = jud["question_id"].astype(str)
    if "scope" not in jud.columns or jud["scope"].isna().any():
        jud["scope"] = jud["qtype"].map(lambda q: "local" if "local" in str(q) else "global")

    tok = pd.read_csv(BUDGET)
    tok["question_id"] = tok["question_id"].astype(str)

    residual = tok[tok.method == METHOD][
        ["corpus", "question_id", "scope", "k", "context_tokens"]
    ].rename(columns={"k": "k_residual", "context_tokens": "tok_residual"})

    paired_rows = []
    rows = []

    for baseline in BASELINES:
        base = tok[tok.method == baseline][
            ["corpus", "question_id", "k", "context_tokens"]
        ].rename(columns={"k": "k_baseline", "context_tokens": "tok_baseline"})
        pair_all = residual.merge(base, on=["corpus", "question_id"], how="inner")

        j_base = jud[jud.baseline == baseline].copy()

        for corpus in CORPORA:
            if corpus == "ALL":
                j = j_base
                pair = pair_all
            else:
                j = j_base[j_base.corpus == corpus]
                pair = pair_all[pair_all.corpus == corpus]
            if len(j) == 0:
                print(f"skip empty {corpus} vs {baseline}", flush=True)
                continue

            for stratum, jsub in [
                ("all", j),
                ("local", j[j.scope == "local"]),
                ("global", j[j.scope == "global"]),
            ]:
                if len(jsub) == 0:
                    continue
                if stratum == "all":
                    tp = pair
                else:
                    tp = pair[pair.scope == stratum]
                rows.append(summarize(jsub, tp, corpus, baseline, stratum))

                # per-query paired file (stratum=all only, for each corpus incl ALL)
                if stratum == "all":
                    ids = set(jsub["question_id"].astype(str))
                    t = tp[tp["question_id"].astype(str).isin(ids)].drop_duplicates("question_id")
                    jmerge = jsub[["question_id", "corpus", "qtype", "scope", "overall", "k_residual", "k_baseline"]].copy()
                    # prefer judgment k if present; else from tokens
                    jm = jmerge.merge(
                        t[["question_id", "tok_residual", "tok_baseline", "k_residual", "k_baseline"]],
                        on="question_id",
                        how="left",
                        suffixes=("_j", "_t"),
                    )
                    # resolve k columns
                    if "k_residual_j" in jm.columns:
                        jm["k_residual"] = jm["k_residual_j"].fillna(jm.get("k_residual_t"))
                        jm["k_baseline"] = jm["k_baseline_j"].fillna(jm.get("k_baseline_t"))
                        jm = jm.drop(columns=[c for c in jm.columns if c.endswith("_j") or c.endswith("_t")], errors="ignore")
                    # re-attach tokens if dropped
                    if "tok_residual" not in jm.columns:
                        jm = jm.merge(t[["question_id", "tok_residual", "tok_baseline"]], on="question_id", how="left")
                    jm["baseline"] = baseline
                    jm["corpus_label"] = corpus
                    jm["residual_score"] = wr_scores(jm["overall"])
                    jm["delta_tok"] = jm["tok_residual"] - jm["tok_baseline"]
                    paired_rows.append(jm)

    df = pd.DataFrame(rows)
    out_csv = OUT / "baselines_significance.csv"
    df.to_csv(out_csv, index=False)

    if paired_rows:
        paired = pd.concat(paired_rows, ignore_index=True)
        # keep one row per (baseline, corpus_label, question_id); ALL duplicates the per-corpus rows intentionally as separate labels
        out_paired = OUT / "baselines_significance_paired.csv"
        paired.to_csv(out_paired, index=False)
    else:
        out_paired = None

    def fmt_p(p):
        if not np.isfinite(p):
            return "-"
        if p < 1e-3:
            return f"{p:.2e}"
        return f"{p:.4f}"

    lines = [
        "# Significance: residual-k3_rr vs dynamic-K baselines (AQ judge v2)",
        "",
        "Quality score: residual(adaptive)=1, TIE=0.5, baseline=0.",
        f"Bootstrap 95% CI and p vs 0.5: B={N_BOOT}, seed={SEED}.",
        "Sign test: two-sided binomial on decisive (non-TIE) pairs, H0 P(win)=P(loss).",
        "Tokens: context_tokens; delta_tok = residual - baseline (negative = residual cheaper).",
        "Wilcoxon signed-rank two-sided on nonzero paired token diffs.",
        "Significance at alpha=0.05 flagged with * on p-values / yes in sig columns.",
        "",
        "## Main table (stratum = all)",
        "",
        "| Corpus | vs | n | residual_wr [95% CI] | delta_wr [95% CI] | p_boot vs 0.5 | W/L/T | sign p | mean_tok_res | mean_tok_base | delta_tok [95% CI] | Wilcoxon p | wr* | tok* |",
        "|--------|----|---|----------------------|-------------------|---------------|-------|--------|--------------|---------------|--------------------|------------|-----|------|",
    ]

    main_df = df[df.stratum == "all"].copy()
    # order: baselines x corpora
    order_c = {c: i for i, c in enumerate(CORPORA)}
    order_b = {b: i for i, b in enumerate(BASELINES)}
    main_df["_cb"] = main_df.baseline.map(order_b)
    main_df["_cc"] = main_df.corpus.map(order_c)
    main_df = main_df.sort_values(["_cb", "_cc"])

    for _, r in main_df.iterrows():
        wr = f"{r.residual_wr:.3f} [{r.wr_ci_lo:.3f}, {r.wr_ci_hi:.3f}]"
        dwr = f"{r.delta_wr:+.3f} [{r.delta_wr_ci_lo:+.3f}, {r.delta_wr_ci_hi:+.3f}]"
        dtok = (
            f"{r.delta_tok:+.0f} [{r.delta_tok_ci_lo:+.0f}, {r.delta_tok_ci_hi:+.0f}]"
            if pd.notna(r.delta_tok)
            else "-"
        )
        pb = fmt_p(r.p_boot_vs_0_5)
        if r.wr_sig_05:
            pb += "*"
        sp = fmt_p(r.sign_test_p)
        if pd.notna(r.sign_test_p) and r.sign_test_p < 0.05:
            sp += "*"
        wp = fmt_p(r.wilcoxon_p_delta_tok)
        if r.tok_sig_05:
            wp += "*"
        lines.append(
            f"| {r.corpus} | {r.baseline} | {r.n} | {wr} | {dwr} | {pb} | "
            f"{int(r.wins)}/{int(r.losses)}/{int(r.ties)} | {sp} | "
            f"{r.mean_tok_residual:.0f} | {r.mean_tok_baseline:.0f} | {dtok} | {wp} | "
            f"{'yes' if r.wr_sig_05 else 'no'} | {'yes' if r.tok_sig_05 else 'no'} |"
        )

    lines += [
        "",
        "## Local / global (stratum = local|global)",
        "",
        "| Corpus | scope | vs | n | residual_wr [95% CI] | p_boot | W/L/T | sign p | mean_tok_res | mean_tok_base | delta_tok | Wilcoxon p |",
        "|--------|-------|----|---|----------------------|--------|-------|--------|--------------|---------------|-----------|------------|",
    ]
    sub = df[df.stratum.isin(["local", "global"])].copy()
    sub["_cb"] = sub.baseline.map(order_b)
    sub["_cc"] = sub.corpus.map(order_c)
    sub = sub.sort_values(["_cb", "_cc", "stratum"])
    for _, r in sub.iterrows():
        wr = f"{r.residual_wr:.3f} [{r.wr_ci_lo:.3f}, {r.wr_ci_hi:.3f}]"
        pb = fmt_p(r.p_boot_vs_0_5) + ("*" if r.wr_sig_05 else "")
        sp = fmt_p(r.sign_test_p)
        if pd.notna(r.sign_test_p) and r.sign_test_p < 0.05:
            sp += "*"
        wp = fmt_p(r.wilcoxon_p_delta_tok) + ("*" if r.tok_sig_05 else "")
        dtok = f"{r.delta_tok:+.0f}" if pd.notna(r.delta_tok) else "-"
        lines.append(
            f"| {r.corpus} | {r.stratum} | {r.baseline} | {r.n} | {wr} | {pb} | "
            f"{int(r.wins)}/{int(r.losses)}/{int(r.ties)} | {sp} | "
            f"{r.mean_tok_residual:.0f} | {r.mean_tok_baseline:.0f} | {dtok} | {wp} |"
        )

    lines += ["", "## Readout (stratum=all, alpha=0.05)", ""]
    for baseline in BASELINES:
        lines.append(f"### vs {baseline}")
        for corpus in CORPORA:
            r = main_df[(main_df.baseline == baseline) & (main_df.corpus == corpus)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            if r.superior_wr_ci_gt_0_5:
                q = "superior (wr CI > 0.5)"
            elif r.wr_sig_05 and r.residual_wr > 0.5:
                q = "better than chance (p_boot<0.05, wr>0.5)"
            elif r.wr_sig_05 and r.residual_wr < 0.5:
                q = "worse than chance (p_boot<0.05, wr<0.5)"
            else:
                q = "ns vs 0.5"
            if pd.notna(r.delta_tok):
                direction = "cheaper" if r.delta_tok < 0 else "costlier"
                tok_note = (
                    f"tokens {direction} by {abs(r.delta_tok):.0f} "
                    f"({r.rel_delta_vs_baseline:+.1%} vs baseline; Wilcoxon p={fmt_p(r.wilcoxon_p_delta_tok)}"
                    f"{'*' if r.tok_sig_05 else ''})"
                )
            else:
                tok_note = "tokens n/a"
            lines.append(
                f"- **{corpus}** (n={int(r.n)}): quality **{q}** "
                f"wr={r.residual_wr:.3f} [{r.wr_ci_lo:.3f},{r.wr_ci_hi:.3f}] "
                f"p_boot={fmt_p(r.p_boot_vs_0_5)}; {tok_note}"
            )
        lines.append("")

    lines += [
        "## Files",
        f"- `{out_csv}`",
        f"- `{OUT / 'SUMMARY_baselines_significance.md'}`",
    ]
    if out_paired:
        lines.append(f"- `{out_paired}` (per-query paired scores/tokens)")

    out_md = OUT / "SUMMARY_baselines_significance.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_csv}", flush=True)
    print(f"wrote {out_md}", flush=True)
    if out_paired:
        print(f"wrote {out_paired}", flush=True)
    print(
        main_df[
            [
                "corpus",
                "baseline",
                "n",
                "residual_wr",
                "wr_ci_lo",
                "wr_ci_hi",
                "p_boot_vs_0_5",
                "delta_tok",
                "wilcoxon_p_delta_tok",
                "wr_sig_05",
                "tok_sig_05",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
