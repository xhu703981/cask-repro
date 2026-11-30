#!/usr/bin/env python3
"""Paper figures for CASK. All numbers are read from `result for paper/`; rerun after the
package is regenerated with the final K formula."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / "result for paper"
BLUE, ORANGE = "#2a78d6", "#eb6834"      # validated categorical pair (CVD dE 24.7)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
CORPORA = [("ap_news", "AP News"), ("podcast", "Podcast"), ("ect_qa", "Earnings calls")]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "hatch.linewidth": 0.6,
})


def k_by_scope() -> None:
    d = pd.read_csv(PKG / "00_key_tables" / "gte_budgets_360.csv")
    d["scope"] = d.qtype.str.split("_").str[1]
    fig, ax = plt.subplots(figsize=(3.1, 1.35))
    pos, data, colors, hatches = [], [], [], []
    for i, (c, _) in enumerate(CORPORA):
        for j, (s, col, h) in enumerate([("local", BLUE, "////"), ("global", ORANGE, "")]):
            pos.append(i * 1.0 + (j - 0.5) * 0.36)
            data.append(d[(d.corpus == c) & (d.scope == s)].K_common_component.to_numpy())
            colors.append(col)
            hatches.append(h)
    bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=MUTED, lw=0.8),
                    capprops=dict(color=MUTED, lw=0.8), boxprops=dict(lw=0.8))
    for patch, col, h in zip(bp["boxes"], colors, hatches):
        patch.set_facecolor("white" if h else col + "88")  # hollow local vs filled global: grayscale-safe
        patch.set_edgecolor(col)
        patch.set_linewidth(1.1)
    ax.set_xticks(range(len(CORPORA)))
    ax.set_xticklabels([n for _, n in CORPORA])
    ax.set_ylabel("Estimated K (passages)")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, fc="white", ec=BLUE, lw=1.1, label="local"),
               plt.Rectangle((0, 0), 1, 1, fc=ORANGE + "88", ec=ORANGE, lw=1.1, label="global")]
    ax.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, fontsize=7, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "k_by_scope.pdf")


def quality_cost() -> None:
    aq = pd.read_csv(PKG / "03_answer_quality" / "answer_quality_significance.csv")
    aq = aq[aq.group == "pooled"].copy()
    route = pd.read_csv(PKG / "03_answer_quality" / "dynamic_baselines_pooled.csv")
    route = dict(zip(route.baseline, route.mean_tok_baseline_incl_route))
    aq["tok"] = [route.get(b, t) for b, t in zip(aq.baseline, aq.mean_tok_baseline)]
    names = {"TAA-k@top350": "TAA-k", "Surprise@top350": "Surprise", "Taguchi": "Adaptive-k"}
    aq["name"] = aq.baseline.map(lambda b: names.get(b, b))
    cask_tok = aq.mean_tok_method.iloc[0]
    fig, ax = plt.subplots(figsize=(3.1, 1.4))
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.axvline(cask_tok, color=MUTED, lw=0.8, ls=":")
    ax.text(cask_tok * 1.05, 0.86, "CASK tokens", color=MUTED, fontsize=6.5, va="top")
    for r in aq.itertuples():
        sig = r.holm_p_within_group < 0.05
        ax.errorbar(r.tok, r.win_rate, yerr=[[r.win_rate - r.ci_lo], [r.ci_hi - r.win_rate]],
                    fmt="o", ms=5, color=BLUE, mfc=BLUE if sig else "white", mew=1.2,
                    elinewidth=0.8, capsize=2)
        off, ha = {"Fixed-10": ((0, -19), "center"), "Surprise": ((0, -19), "center"),
                   "Fixed-300": ((6, -3), "left"), "Fixed-100": ((-6, 3), "right")}.get(
            r.name, ((6, 2), "left"))
        ax.annotate(r.name, (r.tok, r.win_rate), textcoords="offset points", xytext=off,
                    ha=ha, fontsize=6.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(4e3, 4.5e5)
    ax.set_xlabel("Baseline mean context tokens per query (log)")
    ax.set_ylabel("CASK win rate")
    ax.set_ylim(0.33, 0.88)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "quality_cost.pdf")


def b_calibration() -> None:
    """Topic sub-corpora: scale bias of the uncalibrated count (S1) vs CASK against b."""
    from scipy.stats import spearmanr
    m = pd.read_csv(PKG / "16_subcorpus" / "topic_subcorpora_summary.csv")
    m = m.drop_duplicates(["corpus", "n_chunks", "n_queries", "b"])  # identical clusters across k
    fig, ax = plt.subplots(figsize=(3.1, 1.5))
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    for r in m.itertuples():
        ax.plot([r.b, r.b], [r.bias_S1, r.bias_CASK], color=GRID, lw=1.0, zorder=1)
    r1 = spearmanr(m.b, m.bias_S1).statistic
    r2 = spearmanr(m.b, m.bias_CASK).statistic
    ax.scatter(m.b, m.bias_S1, s=22, facecolor="white", edgecolor=ORANGE, lw=1.2, zorder=2,
               label=f"uncalibrated $S_1$ ($\\rho$={r1:.2f})")
    ax.scatter(m.b, m.bias_CASK, s=22, color=BLUE, zorder=3, label=f"CASK ($\\rho$={r2:.2f})")
    ax.set_xlabel("Sub-corpus background $b$")
    ax.set_ylabel(r"Median $\log_2(K/K_{\mathrm{oracle}})$", fontsize=7)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "b_calibration.pdf")


def alpha_heatmap() -> None:
    """Spread of scale bias across topic sub-corpora for T = g^a_T and multiplier g^a_M."""
    import numpy as np
    keep = pd.read_csv(PKG / "16_subcorpus" / "topic_subcorpora_summary.csv").drop_duplicates(
        ["corpus", "n_chunks", "n_queries", "b"]).subcorpus  # same 21 distinct sub-corpora as Fig. b_calibration
    q = pd.read_csv(PKG / "16_subcorpus" / "topic_subcorpora_per_query.csv")
    q = q[q.subcorpus.isin(keep)]
    rows = []
    for aT in (0.0, 0.25, 0.5, 0.75, 1.0):
        for aM in (0.0, 0.5, 1.0, 1.5, 2.0):
            bias = q.groupby("subcorpus").apply(
                lambda h: np.median(np.log2(h[f"K_{aT}_{aM}"] / h.K_oracle)), include_groups=False)
            rows.append((aT, aM, bias.std(), q[f"F1_{aT}_{aM}"].mean()))
    long = pd.DataFrame(rows, columns=["alpha_T", "alpha_M", "sd", "f1"])
    p = long.pivot(index="alpha_T", columns="alpha_M", values="sd").sort_index(ascending=False)
    f1 = long.pivot(index="alpha_T", columns="alpha_M", values="f1").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    im = ax.imshow(p.to_numpy(), cmap="Blues_r", aspect="auto")
    for i, aT in enumerate(p.index):
        for j, aM in enumerate(p.columns):
            v = p.iloc[i, j]
            cask = (aT, aM) == (0.5, 1.0)
            ax.text(j, i, f"{v:.2f}\n{f1.iloc[i, j]:.3f}", ha="center", va="center", fontsize=5.8,
                    linespacing=1.1, color="white" if v < p.to_numpy().mean() else INK,
                    fontweight="bold" if cask else "normal")
            if cask:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=ORANGE, lw=1.6))
    ax.set_xticks(range(len(p.columns)), [f"{x:g}" for x in p.columns])
    ax.set_yticks(range(len(p.index)), [f"{x:g}" for x in p.index])
    ax.set_xlabel(r"multiplier exponent $\alpha_M$")
    ax.set_ylabel(r"temperature exponent $\alpha_T$")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("SD of sub-corpus bias", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "alpha_heatmap.pdf")


def intuition() -> None:
    """(a) Where relevant passages lie below the best match, before and after dividing by T.
    (b) Number of relevant passages per question divided by each count (1 = the count is right)."""
    import numpy as np
    AQUA = "#1baf7a"
    R = pd.read_csv(PKG / "12_reviewer_checks" / "intuition_relevant_z.csv")
    Q = pd.read_csv(PKG / "12_reviewer_checks" / "intuition_per_query.csv")
    Q = Q[Q.n_rel > 0]
    order = [("ap_news", "AP News"), ("ect_qa", "Earnings"), ("podcast", "Podcast")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 1.6), gridspec_kw=dict(width_ratios=[1, 1.15]))

    data, pos, face = [], [], []
    for i, (c, _) in enumerate(order):
        for j, (colname, filled) in enumerate([("z", False), ("z_over_T", True)]):
            data.append(R[R.corpus == c][colname].to_numpy())
            pos.append(i + (j - 0.5) * 0.36)
            face.append(filled)
    bp = ax1.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                     medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=MUTED, lw=0.8),
                     capprops=dict(color=MUTED, lw=0.8))
    for patch, filled in zip(bp["boxes"], face):
        patch.set_facecolor(BLUE + "88" if filled else "white")
        patch.set_edgecolor(BLUE if filled else MUTED)
        patch.set_linewidth(1.1)
    for i, (c, _) in enumerate(order):
        b = Q[Q.corpus == c].b.iloc[0]
        ax1.text(i, -0.35, f"b={b:.2f}", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax1.set_xticks(range(3), [n for _, n in order])
    ax1.set_ylim(-0.75, 6.6)
    ax1.set_ylabel("SDs below best match")
    ax1.set_title("(a) Where relevant passages lie", fontsize=8, loc="left")
    ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=MUTED, label="raw gap $z$"),
                        plt.Rectangle((0, 0), 1, 1, fc=BLUE + "88", ec=BLUE, label="gap in background units $z/T$")],
               frameon=False, fontsize=6.3, loc="upper left")
    ax1.yaxis.grid(True, color=GRID, lw=0.6)
    ax1.set_axisbelow(True)

    variants = [("S1", "uncalibrated $S_1$", ORANGE), ("ST", "temperature only $S_T$", AQUA),
                ("CASK", "CASK $T^2 S_T$", BLUE)]
    w = 0.26
    for k, (v, lab, col) in enumerate(variants):
        vals = []
        for c, _ in order:
            g = Q[Q.corpus == c]
            cnt = g.S1 if v == "S1" else (g.ST if v == "ST" else g.T2 * g.ST)
            vals.append(float(np.median(g.n_rel / cnt)))
        xs = np.arange(3) + (k - 1) * w
        ax2.bar(xs, vals, width=w - 0.03, color=col, label=lab)
        for x, y in zip(xs, vals):
            ax2.text(x, y + 0.05, f"{y:.1f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax2.axhline(1, color=INK, lw=0.8, ls="--")
    ax2.set_xticks(range(3), [n for _, n in order])
    ax2.set_ylabel("relevant passages / count")
    ax2.set_title("(b) How many passages each count misses", fontsize=8, loc="left")
    ax2.legend(frameon=False, fontsize=6.3, loc="upper left")
    ax2.yaxis.grid(True, color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(HERE / "intuition.pdf")


if __name__ == "__main__":
    k_by_scope()
    quality_cost()
    b_calibration()
    alpha_heatmap()
    intuition()
    print("wrote", sorted(p.name for p in HERE.glob("*.pdf")))
