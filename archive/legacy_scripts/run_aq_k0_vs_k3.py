#!/usr/bin/env python3
"""K3 (residual top-3 removed, mainline residual_k3_rr) vs K0 (soft-support K, no removal).

Reuses run_aq_k_ablation.py pipeline (same AQ shell: dense top-350 -> bge-reranker-v2-m3 cache
-> top-K; same GEN prompt; OpenRouter google/gemini-2.5-flash; JUDGE_PROMPT_V2 bidirectional).
K0 from k_budgets/per_query_k3.csv column K0.  New outputs only:
  answers   -> results/answers/residual_k0_rr/
  judgments -> results/judgments/k0_vs_k3/
  summary   -> results/k0_vs_k3/
Usage: python run_aq_k0_vs_k3.py smoke|gen|judge|all|significance [--workers 2]
"""
from __future__ import annotations
import argparse, json, math, re, sys, time
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_aq_k_ablation as base  # noqa: E402

OUTDIR = base.OUT / "k0_vs_k3"
OUTDIR.mkdir(parents=True, exist_ok=True)
base.LOG_PATH = OUTDIR / "run_log.txt"
base.JUD_ROOT = base.OUT / "judgments" / "k0_vs_k3"
base.METHODS = {
    "residual_k0": {"csv": base.WS / "archive" / "residual_k3" / "k_budgets" / "per_query_k3.csv", "k_col": "K0",
                    "dir": "residual_k0_rr"},
}
METHOD = "residual_k0"
MDIR = "residual_k0_rr"
log = base.log

FATAL = ("Key limit exceeded", "prepayment credits are depleted")


def _is_402(msg: str) -> bool:
    return "402" in msg or "RESOURCE_EXHAUSTED" in msg or ("403" in msg and "limit" in msg.lower())


def call_gen(question, chunks):
    context = "\n\n---\n\n".join(chunks)[: base.MAX_CONTEXT_CHARS]
    last = None
    for attempt in range(40):
        try:
            resp = base.client.chat.completions.create(
                model=base.GEN_MODEL, temperature=0.0, max_tokens=8192,
                messages=[{"role": "user",
                           "content": base.GEN_PROMPT.format(context=context, question=question)}],
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return ans
            last = RuntimeError("empty answer")
            time.sleep(10)
        except Exception as e:
            last = e
            msg = str(e)
            if any(f.lower() in msg.lower() for f in FATAL):
                raise RuntimeError(f"fatal billing/key error: {msg[:200]}") from e
            wait = min(30 + 15 * attempt, 180) if _is_402(msg) else min(5 * (attempt + 1), 120)
            log(f"gen retry {attempt+1}/40 wait={wait}s: {msg[:140]}")
            time.sleep(wait)
    raise RuntimeError(f"generation failed: {last}")


def call_judge(question, a, b):
    a = (a or "")[:12000]
    b = (b or "")[:12000]
    last = None
    for attempt in range(40):
        try:
            resp = base.client.chat.completions.create(
                model=base.JUDGE_MODEL, temperature=0.0, max_tokens=8192,
                messages=[{"role": "user",
                           "content": base.JUDGE_PROMPT.format(question=question, answer_a=a, answer_b=b)}],
            )
            parsed = base.parse_judge(resp.choices[0].message.content or "")
            if parsed:
                return parsed
            last = RuntimeError("parse failed")
            if attempt >= 6:
                break
            time.sleep(2 * (attempt + 1))
        except Exception as e:
            last = e
            msg = str(e)
            if any(f.lower() in msg.lower() for f in FATAL):
                raise RuntimeError(f"fatal billing/key error (judge): {msg[:200]}") from e
            wait = min(30 + 15 * attempt, 180) if _is_402(msg) else min(5 * (attempt + 1), 120)
            log(f"judge retry {attempt+1}/40 wait={wait}s: {msg[:140]}")
            time.sleep(wait)
    log(f"judge failed: {type(last).__name__}: {str(last)[:200]}")
    return None


base.call_gen = call_gen
base.call_judge = call_judge

# ---------------- stats (as run_baselines_significance.py) ----------------
SEED = 20260925
N_BOOT = 10000
try:
    from scipy import stats as sst
except ImportError:
    sst = None


def boot_ci(x, rng):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan,) * 3
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def boot_p(x, null, rng):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    obs = x.mean(); x0 = x - obs + null
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x0[idx].mean(1)
    return float(min(1.0, ((np.abs(m - null) >= abs(obs - null)).sum() + 1) / (N_BOOT + 1)))


def sign_p(w, l):
    n = w + l
    if n == 0:
        return np.nan
    if sst is not None:
        return float(sst.binomtest(w, n=n, p=0.5).pvalue)
    z = (w - n / 2 - 0.5 * np.sign(w - n / 2)) / math.sqrt(n / 4)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def wilcox(d):
    d = np.asarray(d, float); d = d[np.isfinite(d) & (d != 0)]
    if len(d) < 5 or sst is None:
        return np.nan
    return float(sst.wilcoxon(d).pvalue)


def collect():
    rows = []
    for corpus in base.CORPORA:
        p = base.judge_path(corpus, MDIR)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    jud = pd.DataFrame(rows)
    if len(jud):
        jud["question_id"] = jud["question_id"].astype(str)
        jud = jud.drop_duplicates(["corpus", "qtype", "question_id"], keep="last")
    trows = []
    for corpus in base.CORPORA:
        for qtype in base.QTYPES:
            k3 = base.load_answers(base.RES_METHOD, corpus, qtype, residual=True)
            k0 = base.load_answers(MDIR, corpus, qtype)
            for qid, a in k3.items():
                b = k0.get(qid, {})
                trows.append(dict(corpus=corpus, qtype=qtype,
                                  scope="local" if "local" in qtype else "global",
                                  question_id=qid, K3=a.get("k"), tok_K3=a.get("context_tokens"),
                                  K0=b.get("k"), tok_K0=b.get("context_tokens"),
                                  ans_chars_K3=len(a.get("answer") or ""),
                                  ans_chars_K0=len(b.get("answer") or "") if b else np.nan))
    tok = pd.DataFrame(trows)
    if len(jud):
        tok = tok.merge(jud[["corpus", "qtype", "question_id", "overall"]],
                        on=["corpus", "qtype", "question_id"], how="left")
    else:
        tok["overall"] = np.nan
    return jud, tok


def significance():
    jud, tok = collect()
    tok.to_csv(OUTDIR / "per_query_k0_vs_k3.csv", index=False)
    if len(jud):
        jud.to_csv(OUTDIR / "judgments_flat_k0_vs_k3.csv", index=False)
    rng = np.random.default_rng(SEED)
    score_map = {"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}
    strata = [("all", lambda d: d)] + [("scope=" + s, (lambda s: lambda d: d[d.scope == s])(s))
                                        for s in ["local", "global"]] + \
             [("qtype=" + q, (lambda q: lambda d: d[d.qtype == q])(q)) for q in base.QTYPES]
    out = []
    for corpus in base.CORPORA + ["ALL"]:
        dc = tok if corpus == "ALL" else tok[tok.corpus == corpus]
        for sname, f in strata:
            d = f(dc)
            dj = d[d.overall.notna()]
            dt = d[d.tok_K0.notna()]
            r = dict(corpus=corpus, stratum=sname, n_answers_pair=len(dt), n_judged=len(dj))
            s = dj.overall.map(score_map).to_numpy(float)
            w = int((dj.overall == "adaptive").sum()); l = int((dj.overall == "baseline").sum())
            t = int((dj.overall == "TIE").sum())
            wr, lo, hi = boot_ci(s, rng)
            r.update(wins_K3=w, wins_K0=l, ties=t, wr_K3=wr, wr_ci_lo=lo, wr_ci_hi=hi,
                     p_boot_vs_0_5=boot_p(s, 0.5, rng), sign_p=sign_p(w, l))
            dd = (dt.tok_K3 - dt.tok_K0).to_numpy(float)
            md, dlo, dhi = boot_ci(dd, rng)
            r.update(mean_K3=dt.K3.mean(), mean_K0=dt.K0.mean(),
                     median_K3=dt.K3.median(), median_K0=dt.K0.median(),
                     mean_tok_K3=dt.tok_K3.mean(), mean_tok_K0=dt.tok_K0.mean(),
                     delta_tok=md, delta_tok_ci_lo=dlo, delta_tok_ci_hi=dhi,
                     rel_delta_tok=md / dt.tok_K0.mean() if len(dt) else np.nan,
                     p_boot_delta_tok=boot_p(dd, 0.0, rng), wilcoxon_p_delta_tok=wilcox(dd),
                     mean_ans_chars_K3=dt.ans_chars_K3.mean(), mean_ans_chars_K0=dt.ans_chars_K0.mean())
            out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(OUTDIR / "SUMMARY_k0_vs_k3.csv", index=False)

    def fp(p):
        if not np.isfinite(p):
            return "-"
        return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"

    def table(sub, title, first):
        L = [f"## {title}", "",
             f"| {first} | n | wr(K3) [95% CI] | p_boot | W/L/T | sign p | mean K3 | mean K0 | mean tok K3 | mean tok K0 | Δtok=K3−K0 [95% CI] | rel | p_boot Δtok | Wilcoxon p |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sub.itertuples():
            lab = r.corpus if first == "corpus" else f"{r.corpus} / {r.stratum.split('=')[-1]}"
            L.append(f"| {lab} | {r.n_judged} | {r.wr_K3:.3f} [{r.wr_ci_lo:.3f},{r.wr_ci_hi:.3f}] | {fp(r.p_boot_vs_0_5)} | "
                     f"{r.wins_K3}/{r.wins_K0}/{r.ties} | {fp(r.sign_p)} | {r.mean_K3:.1f} | {r.mean_K0:.1f} | "
                     f"{r.mean_tok_K3:.0f} | {r.mean_tok_K0:.0f} | {r.delta_tok:.0f} [{r.delta_tok_ci_lo:.0f},{r.delta_tok_ci_hi:.0f}] | "
                     f"{r.rel_delta_tok:+.1%} | {fp(r.p_boot_delta_tok)} | {fp(r.wilcoxon_p_delta_tok)} |")
        return L + [""]

    lines = [
        "# Residual top-3 correction: K3 (residual_k3_rr, main) vs K0 (no removal, residual_k0_rr)",
        "",
        "AQ shell identical for both: dense top-350 -> bge-reranker-v2-m3 (cached `bge_m3_cache.json`) -> top-K.",
        "K3/K0 from `k_budgets/per_query_k3.csv` (K3 matches residual_k3_rr answers 359/359).",
        f"K0 generation: OpenRouter `{base.GEN_MODEL}`, temperature 0, same GEN prompt. "
        "(residual_k3_rr: AP/Podcast via Gemini-direct `gemini-2.5-flash`, ECT via OpenRouter `google/gemini-2.5-flash`.)",
        f"Judge v2: OpenRouter `{base.JUDGE_MODEL}`, JUDGE_PROMPT_V2, bidirectional (A/B swapped), per-criterion TIE unless consistent, overall majority>=2.",
        f"Score: K3 win=1, TIE=0.5, K0 win=0; wr>0.5 => residual correction (K3) preferred. Bootstrap B={N_BOOT}, seed={SEED}; "
        "p_boot two-sided vs 0.5 (wr) / vs 0 (Δtok); sign test on decisive pairs; Wilcoxon on nonzero Δtok.",
        "Tokens = retrieved context tokens per answer (sum of chunk n_tokens).",
        "",
    ]
    lines += table(df[df.stratum == "all"], "Overall by corpus", "corpus")
    lines += table(df[df.stratum.str.startswith("scope=")], "By scope", "corpus / scope")
    lines += table(df[df.stratum.str.startswith("qtype=")], "By qtype", "corpus / qtype")
    lines += ["## Paths", "",
              f"- K0 answers: `{base.ANS_ROOT / MDIR}`",
              f"- judgments: `{base.JUD_ROOT}`",
              f"- per-query: `{OUTDIR / 'per_query_k0_vs_k3.csv'}`",
              f"- flat judgments: `{OUTDIR / 'judgments_flat_k0_vs_k3.csv'}`",
              f"- summary CSV: `{OUTDIR / 'SUMMARY_k0_vs_k3.csv'}`",
              f"- script: `scripts/run_aq_k0_vs_k3.py`; log `{base.LOG_PATH}`", ""]
    (OUTDIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote {OUTDIR / 'SUMMARY.md'}")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "gen", "judge", "all", "significance"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    log(f"=== k0_vs_k3 mode={args.mode} workers={args.workers} ===")
    if args.mode == "significance":
        significance(); return
    base.setup_client("openrouter")
    ids = base.aq_ids()
    log(f"AQ ids={sum(len(v) for v in ids.values())}")
    ce = json.loads(base.CACHE_PATH.read_text(encoding="utf-8"))
    log(f"rerank cache entries={len(ce)}")
    if args.mode == "smoke":
        smoke = base.pick_smoke_qid(ids)
        recs = base.build_contexts(METHOD, ce, ids, smoke=smoke)
        base.run_generation(METHOD, recs, workers=1)
        base.run_judge(METHOD, workers=1, smoke_qid=smoke[2])
        log("=== smoke done ==="); return
    if args.mode in ("gen", "all"):
        recs = base.build_contexts(METHOD, ce, ids)
        del ce
        base.run_generation(METHOD, recs, workers=args.workers)
    if args.mode in ("judge", "all"):
        base.run_judge(METHOD, workers=args.workers)
    significance()
    log("=== k0_vs_k3 done ===")


if __name__ == "__main__":
    main()
