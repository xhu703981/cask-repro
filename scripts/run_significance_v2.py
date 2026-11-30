#!/usr/bin/env python3
"""Significance: non-inferior quality + token savings for residual-k3 vs fixed baselines (judge v2)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

WS = Path(r"C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace")
OUT = WS / "results"
JUD = OUT / "judgments"
ANS = OUT / "answers"
RNG = np.random.default_rng(20260924)
N_BOOT = 5000
NONINF_DELTA = 0.45  # wr CI lower > this => non-inferior to baseline under TIE=0.5 scoring

CORPORA = ["ap_news", "podcast", "ect_qa"]
BASELINES = ["fixed_10_rr", "fixed_100_rr", "fixed_300_rr"]
METHOD = "residual_k3_rr"


def scope_of(qtype: str) -> str:
    return "local" if "local" in qtype else "global"


def load_judgments() -> pd.DataFrame:
    rows = []
    for p in sorted(JUD.glob("*__judge_v2.jsonl")):
        if "gate30" in p.name:
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                dict(
                    corpus=r["corpus"],
                    qtype=r["qtype"],
                    scope=r.get("scope") or scope_of(r["qtype"]),
                    question_id=str(r["question_id"]),
                    baseline=r["baseline"],
                    overall=r["overall"],
                    k_residual=r.get("k_residual"),
                )
            )
    return pd.DataFrame(rows)


def load_tokens_from_answers() -> pd.DataFrame:
    rows = []
    for method_dir in ANS.iterdir():
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        for corpus_dir in method_dir.iterdir():
            if not corpus_dir.is_dir():
                continue
            corpus = corpus_dir.name
            for jf in corpus_dir.glob("*.json"):
                qtype = jf.stem
                data = json.loads(jf.read_text(encoding="utf-8"))
                for a in data:
                    rows.append(
                        dict(
                            corpus=corpus,
                            qtype=qtype,
                            scope=scope_of(qtype),
                            question_id=str(a["question_id"]),
                            method=method,
                            k=a.get("k"),
                            context_tokens=a.get("context_tokens"),
                        )
                    )
    return pd.DataFrame(rows)


def wr_scores(overall: pd.Series) -> np.ndarray:
    # adaptive=1, TIE=0.5, baseline=0
    m = {"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}
    return overall.map(m).astype(float).to_numpy()


def sign_scores(overall: pd.Series) -> np.ndarray:
    # +1 / 0 / -1 for sign test (TIE contributes 0)
    m = {"adaptive": 1.0, "TIE": 0.0, "baseline": -1.0}
    return overall.map(m).astype(float).to_numpy()


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    means = np.empty(n_boot)
    n = len(x)
    for i in range(n_boot):
        means[i] = float(RNG.choice(x, size=n, replace=True).mean())
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def sign_test_p(overall: pd.Series) -> tuple[int, int, int, float]:
    """Two-sided sign test on decisive (non-TIE) pairs; H0: P(win)=P(loss)."""
    wins = int((overall == "adaptive").sum())
    losses = int((overall == "baseline").sum())
    ties = int((overall == "TIE").sum())
    n = wins + losses
    if n == 0:
        return wins, losses, ties, float("nan")
    if scipy_stats is not None:
        # binomtest two-sided
        p = float(scipy_stats.binomtest(wins, n=n, p=0.5, alternative="two-sided").pvalue)
    else:
        # normal approx with continuity
        z = (wins - n / 2 - 0.5 * np.sign(wins - n / 2)) / math.sqrt(n / 4)
        # crude two-sided from erf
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
    # fallback: sign test on diffs
    pos = int((diffs > 0).sum())
    neg = int((diffs < 0).sum())
    n = pos + neg
    if n == 0:
        return float("nan")
    z = (pos - n / 2) / math.sqrt(n / 4)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def summarize_block(jsub: pd.DataFrame, tok_pair: pd.DataFrame, corpus: str, baseline: str, stratum: str) -> dict:
    n = len(jsub)
    wins, losses, ties, p_sign = sign_test_p(jsub["overall"])
    scores = wr_scores(jsub["overall"])
    wr, wr_lo, wr_hi = bootstrap_mean_ci(scores)
    noninf = bool(wr_lo > NONINF_DELTA) if np.isfinite(wr_lo) else False
    superior = bool(wr_lo > 0.5) if np.isfinite(wr_lo) else False

    row = dict(
        corpus=corpus,
        baseline=baseline.replace("_rr", ""),
        stratum=stratum,
        n=n,
        wins=wins,
        losses=losses,
        ties=ties,
        wr=wr,
        wr_ci_lo=wr_lo,
        wr_ci_hi=wr_hi,
        noninferior_wr_ci_gt_0_45=noninf,
        superior_wr_ci_gt_0_5=superior,
        sign_test_p=p_sign,
    )

    if tok_pair is not None and len(tok_pair):
        # aligned to judgment ids
        ids = set(jsub["question_id"].astype(str))
        tp = tok_pair[tok_pair["question_id"].astype(str).isin(ids)].copy()
        # one row per question
        tp = tp.drop_duplicates("question_id")
        d = (tp["tok_base"] - tp["tok_adapt"]).to_numpy(dtype=float)  # positive => adaptive saves
        mean_d, d_lo, d_hi = bootstrap_mean_ci(d)
        mean_a = float(np.nanmean(tp["tok_adapt"]))
        mean_b = float(np.nanmean(tp["tok_base"]))
        rel = mean_d / mean_b if mean_b else float("nan")
        row.update(
            n_token=int(len(tp)),
            mean_tok_adapt=mean_a,
            mean_tok_base=mean_b,
            mean_tok_saved=mean_d,
            tok_saved_ci_lo=d_lo,
            tok_saved_ci_hi=d_hi,
            rel_saved_vs_base=rel,
            wilcoxon_p_tok_saved=wilcoxon_p(d),
            mean_k_adapt=float(np.nanmean(tp["k_adapt"])) if "k_adapt" in tp else float("nan"),
            mean_k_base=float(np.nanmean(tp["k_base"])) if "k_base" in tp else float("nan"),
        )
    else:
        row.update(
            n_token=0,
            mean_tok_adapt=float("nan"),
            mean_tok_base=float("nan"),
            mean_tok_saved=float("nan"),
            tok_saved_ci_lo=float("nan"),
            tok_saved_ci_hi=float("nan"),
            rel_saved_vs_base=float("nan"),
            wilcoxon_p_tok_saved=float("nan"),
            mean_k_adapt=float("nan"),
            mean_k_base=float("nan"),
        )
    return row


def main():
    jud = load_judgments()
    tok = load_tokens_from_answers()
    print(f"judgments={len(jud)} tokens_rows={len(tok)} scipy={scipy_stats is not None}", flush=True)

    # pivot tokens: adapt vs each baseline
    adapt = tok[tok.method == METHOD][
        ["corpus", "qtype", "question_id", "scope", "k", "context_tokens"]
    ].rename(columns={"k": "k_adapt", "context_tokens": "tok_adapt"})

    rows = []
    for corpus in CORPORA:
        for baseline in BASELINES:
            j = jud[(jud.corpus == corpus) & (jud.baseline == baseline)]
            if len(j) == 0:
                print(f"skip empty {corpus} vs {baseline}", flush=True)
                continue
            base = tok[tok.method == baseline][
                ["corpus", "question_id", "k", "context_tokens"]
            ].rename(columns={"k": "k_base", "context_tokens": "tok_base"})
            pair = adapt[adapt.corpus == corpus].merge(
                base[base.corpus == corpus], on=["corpus", "question_id"], how="inner"
            )
            for stratum, jsub in [
                ("all", j),
                ("local", j[j.scope == "local"]),
                ("global", j[j.scope == "global"]),
            ]:
                if len(jsub) == 0:
                    continue
                # token pair filtered by scope
                if stratum == "all":
                    tp = pair
                else:
                    tp = pair[pair.scope == stratum]
                rows.append(summarize_block(jsub, tp, corpus, baseline, stratum))

    df = pd.DataFrame(rows)
    out_csv = OUT / "significance_noninf_tokens.csv"
    df.to_csv(out_csv, index=False)

    # Markdown summary focused on claim
    lines = [
        "# Significance: residual-k3 vs fixed baselines (judge v2)",
        "",
        "Quality score: adaptive=1, TIE=0.5, baseline=0. Bootstrap 95% CI (B=5000).",
        f"Non-inferiority (pre-specified): wr CI lower bound > {NONINF_DELTA}.",
        "Superiority: wr CI lower bound > 0.5.",
        "Sign test: two-sided binomial on decisive (non-TIE) pairs, H0 P(win)=P(loss).",
        "Tokens: paired (baseline − adaptive); positive = adaptive saves tokens. Wilcoxon two-sided on nonzero diffs.",
        "",
        "## Main claim table (stratum = all)",
        "",
        "| Corpus | vs | n | wr [95% CI] | non-inf | superior | W/L/T | sign p | mean tok adapt | mean tok base | saved [95% CI] | rel saved | Wilcoxon p |",
        "|--------|----|---|-------------|---------|----------|-------|--------|----------------|---------------|----------------|-----------|------------|",
    ]

    def fmt_row(r):
        wr = f"{r.wr:.3f} [{r.wr_ci_lo:.3f}, {r.wr_ci_hi:.3f}]"
        saved = (
            f"{r.mean_tok_saved:.0f} [{r.tok_saved_ci_lo:.0f}, {r.tok_saved_ci_hi:.0f}]"
            if pd.notna(r.mean_tok_saved)
            else "—"
        )
        rel = f"{r.rel_saved_vs_base:.1%}" if pd.notna(r.rel_saved_vs_base) else "—"
        sp = f"{r.sign_test_p:.3g}" if pd.notna(r.sign_test_p) else "—"
        wp = f"{r.wilcoxon_p_tok_saved:.3g}" if pd.notna(r.wilcoxon_p_tok_saved) else "—"
        return (
            f"| {r.corpus} | {r.baseline} | {r.n} | {wr} | "
            f"{'yes' if r.noninferior_wr_ci_gt_0_45 else 'no'} | "
            f"{'yes' if r.superior_wr_ci_gt_0_5 else 'no'} | "
            f"{r.wins}/{r.losses}/{r.ties} | {sp} | "
            f"{r.mean_tok_adapt:.0f} | {r.mean_tok_base:.0f} | {saved} | {rel} | {wp} |"
        )

    for _, r in df[df.stratum == "all"].sort_values(["corpus", "baseline"]).iterrows():
        lines.append(fmt_row(r))

    lines += ["", "## Local / global (vs fixed_10 and fixed_300)", ""]
    lines += [
        "| Corpus | scope | vs | n | wr [95% CI] | non-inf | W/L/T | sign p | mean tok adapt | mean tok base | rel saved | Wilcoxon p |",
        "|--------|-------|----|---|-------------|---------|-------|--------|----------------|---------------|-----------|------------|",
    ]
    sub = df[(df.stratum.isin(["local", "global"])) & (df.baseline.isin(["fixed_10", "fixed_300"]))]
    for _, r in sub.sort_values(["corpus", "stratum", "baseline"]).iterrows():
        wr = f"{r.wr:.3f} [{r.wr_ci_lo:.3f}, {r.wr_ci_hi:.3f}]"
        rel = f"{r.rel_saved_vs_base:.1%}" if pd.notna(r.rel_saved_vs_base) else "—"
        sp = f"{r.sign_test_p:.3g}" if pd.notna(r.sign_test_p) else "—"
        wp = f"{r.wilcoxon_p_tok_saved:.3g}" if pd.notna(r.wilcoxon_p_tok_saved) else "—"
        lines.append(
            f"| {r.corpus} | {r.stratum} | {r.baseline} | {r.n} | {wr} | "
            f"{'yes' if r.noninferior_wr_ci_gt_0_45 else 'no'} | "
            f"{r.wins}/{r.losses}/{r.ties} | {sp} | "
            f"{r.mean_tok_adapt:.0f} | {r.mean_tok_base:.0f} | {rel} | {wp} |"
        )

    # Narrative bullets
    lines += ["", "## Readout (auto)", ""]
    for corpus in CORPORA:
        lines.append(f"### {corpus}")
        for bl in ["fixed_10", "fixed_100", "fixed_300"]:
            r = df[(df.corpus == corpus) & (df.baseline == bl) & (df.stratum == "all")]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            q = (
                "superior"
                if r.superior_wr_ci_gt_0_5
                else ("non-inferior" if r.noninferior_wr_ci_gt_0_45 else "NOT non-inferior")
            )
            if bl == "fixed_10":
                tok_note = (
                    f"tokens ~{r.rel_saved_vs_base:+.0%} vs fixed-10 (expected higher cost)"
                    if pd.notna(r.rel_saved_vs_base)
                    else ""
                )
            else:
                tok_note = (
                    f"saves {r.rel_saved_vs_base:.0%} tokens vs {bl} (Wilcoxon p={r.wilcoxon_p_tok_saved:.3g})"
                    if pd.notna(r.rel_saved_vs_base)
                    else ""
                )
            lines.append(
                f"- vs {bl}: quality **{q}** (wr={r.wr:.3f} [{r.wr_ci_lo:.3f},{r.wr_ci_hi:.3f}]); {tok_note}"
            )
        lines.append("")

    out_md = OUT / "SUMMARY_significance_v2.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_csv}", flush=True)
    print(f"wrote {out_md}", flush=True)
    print(df[df.stratum == "all"][
        ["corpus", "baseline", "n", "wr", "wr_ci_lo", "wr_ci_hi", "noninferior_wr_ci_gt_0_45",
         "superior_wr_ci_gt_0_5", "rel_saved_vs_base", "wilcoxon_p_tok_saved"]
    ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
