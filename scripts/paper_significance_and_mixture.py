#!/usr/bin/env python3
"""Paper-facing significance and local/global mixture analyses.

This script is deliberately offline: it consumes the completed 360-query GTE
answer-quality comparisons and common-component budgets and makes no API calls.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")

R = WS / "results" / "gte_mainline"
OUT = R / "paper_analysis"
SEED = 20260929
B = 20_000

COMPARISONS = {
    "Surprise": R / "full_common_component_vs_surprise" / "per_query.csv",
    "Taguchi": R / "common_component_vs_taguchi" / "per_query.csv",
    "TAA-k": R / "common_component_vs_taa_k_top350" / "per_query.csv",
    "Self-Route": R / "common_component_vs_self_route" / "per_query.csv",
    "Fixed-10": R / "common_component_vs_fixed_10" / "per_query.csv",
    "Fixed-100": R / "common_component_vs_fixed_100" / "per_query.csv",
    "Fixed-300": R / "common_component_vs_fixed_300" / "per_query.csv",
}


def holm_adjust(values: pd.Series) -> pd.Series:
    """Holm family-wise error correction, preserving the original index."""
    p = values.astype(float).to_numpy()
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return pd.Series(adjusted, index=values.index)


def add_group_holm(d: pd.DataFrame, group_cols: list[str], p_col: str, out_col: str) -> pd.DataFrame:
    d = d.copy()
    d[out_col] = d.groupby(group_cols, group_keys=False)[p_col].apply(holm_adjust)
    return d


def boot_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    draws = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def load_comparison(name: str, path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"question_id": str})
    if name == "Surprise":
        d = d.rename(columns={"K_surprise": "K_baseline", "tok_surprise": "tok_baseline"})
        d["tok_baseline_incl_route"] = d["tok_baseline"]
    d["scope"] = d["qtype"].str.contains("global").map({True: "global", False: "local"})
    for col in ("score", "K_method", "K_baseline", "tok_method", "tok_baseline", "tok_baseline_incl_route"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["baseline"] = name
    if len(d) != 360 or d.score.isna().any():
        raise RuntimeError(f"incomplete comparison {name}: n={len(d)}, missing scores={d.score.isna().sum()}")
    if name != "Self-Route":
        d["tok_baseline_incl_route"] = d["tok_baseline"]
    return d


def groups(d: pd.DataFrame):
    yield "pooled", d
    for corpus in sorted(d.corpus.unique()):
        yield corpus, d[d.corpus == corpus]
    for scope in ("local", "global"):
        yield scope, d[d.scope == scope]
    for corpus in sorted(d.corpus.unique()):
        for scope in ("local", "global"):
            yield f"{corpus}/{scope}", d[(d.corpus == corpus) & (d.scope == scope)]


def scope_separation(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = pd.read_csv(R / "full_common_component_vs_surprise" / "budgets.csv", dtype={"question_id": str})
    b["scope"] = b.qtype.str.contains("global").map({True: "global", False: "local"})
    rows = []
    per_corpus = {}
    for corpus in sorted(b.corpus.unique()):
        x = b[b.corpus == corpus]
        local = x.loc[x.scope == "local", "K_common_component"].to_numpy(float)
        glob = x.loc[x.scope == "global", "K_common_component"].to_numpy(float)
        diff = glob.mean() - local.mean()
        draws = glob[rng.integers(0, len(glob), size=(B, len(glob)))].mean(1) - local[
            rng.integers(0, len(local), size=(B, len(local)))
        ].mean(1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        u = stats.mannwhitneyu(glob, local, alternative="two-sided")
        auc = float(u.statistic / (len(glob) * len(local)))
        per_corpus[corpus] = (local, glob, auc)
        rows.append(dict(group=corpus, n_local=len(local), n_global=len(glob), mean_K_local=local.mean(),
                         mean_K_global=glob.mean(), mean_difference=diff, ci_lo=lo, ci_hi=hi,
                         auc_global_vs_local=auc, cliffs_delta=2 * auc - 1, p_value=u.pvalue,
                         test="Mann-Whitney U"))

    # Pooled result preserves equal corpus weight and permutes scope labels only
    # within corpora, preventing corpus identity from creating separation.
    macro_diff = float(np.mean([g.mean() - l.mean() for l, g, _ in per_corpus.values()]))
    boot_parts = []
    for local, glob, _ in per_corpus.values():
        boot_parts.append(glob[rng.integers(0, len(glob), size=(B, len(glob)))].mean(1) - local[
            rng.integers(0, len(local), size=(B, len(local)))
        ].mean(1))
    boot_macro = np.mean(np.vstack(boot_parts), axis=0)
    lo, hi = np.quantile(boot_macro, [0.025, 0.975])
    perm = np.empty(B)
    for i in range(B):
        ds = []
        for local, glob, _ in per_corpus.values():
            z = np.concatenate([local, glob])
            z = rng.permutation(z)
            ds.append(z[len(local):].mean() - z[:len(local)].mean())
        perm[i] = np.mean(ds)
    p = (np.sum(np.abs(perm) >= abs(macro_diff)) + 1) / (B + 1)
    corpus_rows = pd.DataFrame(rows)
    corpus_rows["holm_p_three_corpora"] = holm_adjust(corpus_rows.p_value)
    rows = corpus_rows.to_dict("records")
    rows.insert(0, dict(group="pooled-macro", n_local=180, n_global=180,
                        mean_K_local=np.mean([l.mean() for l, _, _ in per_corpus.values()]),
                        mean_K_global=np.mean([g.mean() for _, g, _ in per_corpus.values()]),
                        mean_difference=macro_diff, ci_lo=lo, ci_hi=hi,
                        auc_global_vs_local=np.mean([a for _, _, a in per_corpus.values()]),
                        cliffs_delta=np.mean([2 * a - 1 for _, _, a in per_corpus.values()]),
                        p_value=p, holm_p_three_corpora=np.nan, test="stratified permutation"))
    qtype = b.groupby(["corpus", "qtype"], as_index=False).agg(
        n=("question_id", "size"), mean_K=("K_common_component", "mean"),
        median_K=("K_common_component", "median"), std_K=("K_common_component", "std"))
    return pd.DataFrame(rows), qtype


def token_significance(comparisons: dict[str, pd.DataFrame], rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for baseline, d in comparisons.items():
        for group, x in groups(d):
            base = x.tok_baseline_incl_route.to_numpy(float)
            method = x.tok_method.to_numpy(float)
            savings = base - method
            mean, lo, hi = boot_mean(savings, rng)
            nonzero = savings[savings != 0]
            p = 1.0 if len(nonzero) == 0 else float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue)
            rows.append(dict(baseline=baseline, group=group, n=len(x), mean_tokens_method=method.mean(),
                             mean_tokens_baseline=base.mean(), mean_token_savings=mean,
                             savings_ci_lo=lo, savings_ci_hi=hi,
                             relative_token_savings=mean / base.mean(), wilcoxon_p=p))
    return pd.DataFrame(rows)


def mixture_draws(x: pd.DataFrame, pi_local: float, rng: np.random.Generator):
    """Stratified draws preserving 120 queries per corpus."""
    score_sums = np.zeros(B)
    method_token_sums = np.zeros(B)
    base_token_sums = np.zeros(B)
    method_k_sums = np.zeros(B)
    base_k_sums = np.zeros(B)
    total_n = 0
    for corpus in sorted(x.corpus.unique()):
        c = x[x.corpus == corpus]
        n = len(c)
        nl = int(round(pi_local * n))
        ng = n - nl
        total_n += n
        for scope, take in (("local", nl), ("global", ng)):
            s = c[c.scope == scope]
            idx = rng.integers(0, len(s), size=(B, take))
            score_sums += s.score.to_numpy(float)[idx].sum(1)
            method_token_sums += s.tok_method.to_numpy(float)[idx].sum(1)
            base_token_sums += s.tok_baseline_incl_route.to_numpy(float)[idx].sum(1)
            method_k_sums += s.K_method.to_numpy(float)[idx].sum(1)
            base_k_sums += s.K_baseline.to_numpy(float)[idx].sum(1)
    wr = score_sums / total_n
    mt = method_token_sums / total_n
    bt = base_token_sums / total_n
    mk = method_k_sums / total_n
    bk = base_k_sums / total_n
    rel_save = (bt - mt) / bt
    return wr, mt, bt, mk, bk, rel_save, total_n


def mixture_analysis(comparisons: dict[str, pd.DataFrame], rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for baseline, d in comparisons.items():
        for group, x in [("pooled", d), *[(c, d[d.corpus == c]) for c in sorted(d.corpus.unique())]]:
            for pi in (0.2, 0.5, 0.8):
                wr, mt, bt, mk, bk, rs, n = mixture_draws(x, pi, rng)
                wr_lo, wr_hi = np.quantile(wr, [0.025, 0.975])
                rs_lo, rs_hi = np.quantile(rs, [0.025, 0.975])
                p = 2 * min((np.sum(wr <= 0.5) + 1) / (B + 1), (np.sum(wr >= 0.5) + 1) / (B + 1))
                rows.append(dict(baseline=baseline, group=group, pi_local=pi, n_per_draw=n,
                                 win_rate=wr.mean(), wr_ci_lo=wr_lo, wr_ci_hi=wr_hi,
                                 p_vs_half=min(1.0, p), mean_K_method=mk.mean(), mean_K_baseline=bk.mean(),
                                 mean_tokens_method=mt.mean(), mean_tokens_baseline=bt.mean(),
                                 relative_token_savings=rs.mean(), savings_ci_lo=rs_lo, savings_ci_hi=rs_hi))
    return pd.DataFrame(rows)


def answer_quality_table() -> pd.DataFrame:
    fixed = pd.read_csv(R / "common_component_fixed_baselines" / "all_groups.csv")
    # A corpus-specific fixed K matched to our method's observed mean is a
    # post-hoc diagnostic, not a deployable baseline for the K-selection task.
    fixed = fixed[fixed.baseline != "Fixed matched-mean"].copy()
    dynamic = pd.read_csv(R / "common_component_dynamic_baselines" / "all_groups.csv")
    keep = ["baseline", "group", "n", "wins", "losses", "ties", "win_rate", "ci_lo", "ci_hi", "p_vs_half",
            "mean_K_method", "mean_K_baseline", "mean_tok_method", "mean_tok_baseline"]
    out = pd.concat([dynamic[keep], fixed[keep]], ignore_index=True)
    return add_group_holm(out, ["group"], "p_vs_half", "holm_p_within_group")


def ir_f1_significance(rng: np.random.Generator) -> pd.DataFrame:
    """Paired F1 tests for the paper's GTE->BGE ranking, with groupwise Holm."""
    p = R / "relevance_annotations" / "full_top500_evaluation" / "per_query_metrics.csv"
    d = pd.read_csv(p, dtype={"question_id": str})
    d = d[d.ranker == "gte_to_bge_rerank"].copy()
    wide = d.pivot(index=["corpus", "qtype", "question_id"], columns="method", values="f1_at_top500")
    baselines = ["Surprise", "Taguchi", "TAA-k", "Self-Route", "fixed-10", "fixed-100", "fixed-300"]
    rows = []
    for group, corpora in [("pooled", None), *[(c, [c]) for c in sorted(d.corpus.unique())]]:
        x = wide if corpora is None else wide[wide.index.get_level_values("corpus").isin(corpora)]
        for baseline in baselines:
            delta = (x["common-component"] - x[baseline]).to_numpy(float)
            boot = delta[rng.integers(0, len(delta), size=(B, len(delta)))].mean(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            signs = rng.choice(np.array([-1.0, 1.0]), size=(B, len(delta)))
            perm = (signs * delta).mean(1)
            p_value = (np.sum(np.abs(perm) >= abs(delta.mean())) + 1) / (B + 1)
            rows.append(dict(group=group, baseline=baseline, n=len(delta), mean_f1_delta=delta.mean(),
                             ci_lo=lo, ci_hi=hi, paired_permutation_p=p_value))
    out = pd.DataFrame(rows)
    return add_group_holm(out, ["group"], "paired_permutation_p", "holm_p_within_group")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    comparisons = {name: load_comparison(name, path) for name, path in COMPARISONS.items()}

    separation, qtype = scope_separation(rng)
    aq = answer_quality_table()
    tok = add_group_holm(token_significance(comparisons, rng), ["group"], "wilcoxon_p", "holm_p_within_group")
    mix = mixture_analysis(comparisons, rng)
    mix = add_group_holm(mix, ["group"], "p_vs_half", "holm_p_within_group")
    ir = ir_f1_significance(rng)
    separation.to_csv(OUT / "scope_separation.csv", index=False)
    qtype.to_csv(OUT / "scope_qtype_summary.csv", index=False)
    aq.to_csv(OUT / "answer_quality_significance.csv", index=False)
    tok.to_csv(OUT / "token_significance.csv", index=False)
    mix.to_csv(OUT / "mixture_sensitivity.csv", index=False)
    ir.to_csv(OUT / "ir_f1_significance.csv", index=False)

    sep = separation.copy()
    aq0 = aq[aq.group == "pooled"].copy()
    tok0 = tok[tok.group == "pooled"].copy()
    mix0 = mix[(mix.group == "pooled") & mix.baseline.isin(["Surprise", "Self-Route", "Fixed-100", "Fixed-300"])].copy()
    lines = ["# Paper-facing significance and mixture analyses", "",
             "All analyses use the completed 360-query GTE/common-component experiment. No model calls were made.", "",
             "## Common-component budget separation", "",
             "| group | K local | K global | difference [95% CI] | AUC | Cliff delta | p | Holm p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sep.itertuples():
        hp = "-" if pd.isna(r.holm_p_three_corpora) else f"{r.holm_p_three_corpora:.2g}"
        lines.append(f"| {r.group} | {r.mean_K_local:.1f} | {r.mean_K_global:.1f} | {r.mean_difference:+.1f} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}] | {r.auc_global_vs_local:.3f} | {r.cliffs_delta:.3f} | {r.p_value:.2g} | {hp} |")
    lines += ["", "## Answer quality (pooled)", "",
              "| baseline | WR | 95% CI | p vs .5 | W/L/T |",
              "|---|---:|---:|---:|---:|"]
    for r in aq0.itertuples():
        lines.append(f"| {r.baseline} | {r.win_rate:.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.p_vs_half:.2g} | {int(r.wins)}/{int(r.losses)}/{int(r.ties)} |")
    lines += ["", "## Paired token significance (pooled; positive means common-component saves tokens)", "",
              "| baseline | method/base tokens | savings [95% CI] | relative | Wilcoxon p |",
              "|---|---:|---:|---:|---:|"]
    for r in tok0.itertuples():
        lines.append(f"| {r.baseline} | {r.mean_tokens_method:,.0f}/{r.mean_tokens_baseline:,.0f} | {r.mean_token_savings:+,.0f} [{r.savings_ci_lo:+,.0f}, {r.savings_ci_hi:+,.0f}] | {r.relative_token_savings:+.1%} | {r.wilcoxon_p:.2g} |")
    lines += ["", "## Local/global mixture sensitivity (pooled)", "",
              "| baseline | local share | WR [95% CI] | token savings [95% CI] |",
              "|---|---:|---:|---:|"]
    for r in mix0.itertuples():
        lines.append(f"| {r.baseline} | {r.pi_local:.0%} | {r.win_rate:.3f} [{r.wr_ci_lo:.3f}, {r.wr_ci_hi:.3f}] | {r.relative_token_savings:+.1%} [{r.savings_ci_lo:+.1%}, {r.savings_ci_hi:+.1%}] |")
    lines += ["", "Positive token savings means the proposed method uses fewer tokens. Mixture resampling preserves equal corpus weight and changes the local/global ratio within each corpus.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT)
    print(separation.round(4).to_string(index=False))
    print("\nPooled answer quality\n", aq0.round(4).to_string(index=False))
    print("\nPooled token tests\n", tok0.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
