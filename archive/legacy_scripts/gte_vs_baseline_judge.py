#!/usr/bin/env python3
"""gte mainline side experiment: judge v2 of K3 vs <baseline> and K0 vs <baseline> (decide main method).

Answers (read-only):
  K3 / K0     results/gte_mainline/full_k0_vs_k3/answers_K3.jsonl, answers_K0.jsonl
  baseline    results/gte_mainline/baselines_gen/answers_<baseline>.jsonl  (gte_baselines_gen.py)
Judge: JUDGE_PROMPT (v2, general-corpus wording) / parse_judge / resolve_pair imported from
run_aq_k_ablation.py via gte_k0_vs_k3_aq.py - the same prompt for all three corpora (the ECT-specific
copy in judge_v2.py is NOT used). OpenRouter google/gemini-2.5-flash, T=0. Bidirectional: fwd A=method,
rev A=baseline; per-criterion win only if both directions agree, overall = majority (>=2 and more than
the other side), else TIE. Score method win=1, TIE=0.5, loss=0. Bootstrap B=10000.

Stages (resume-safe, append-only):
  judge    <out>/judgments_{K3,K0}_vs_<baseline>.jsonl
  summary  <out>/per_query.csv, summary_stats.csv, token_stats.csv, SUMMARY.md (Chinese)
  all

  python gte_vs_baseline_judge.py all --baseline surprise_top350 --out-dir results/gte_mainline/vs_surprise --workers 4
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gte_k0_vs_k3_aq as g  # noqa: E402

WS = g.WS
R = WS / "results" / "gte_mainline"
FULL, BASEDIR = R / "full_k0_vs_k3", R / "baselines_gen"
SIDES = ("K3", "K0")
LABEL = {"taguchi": "Taguchi", "taa_k_top350": "TAA-k@top350", "surprise_top350": "surprise@top350", "self_route": "Self-Route {10,300}"}
BGE_REF = {"taguchi": "0.887 [0.858, 0.915]", "taa_k_top350": "0.748 [0.714, 0.781]",
           "surprise_top350": "0.595 [0.556, 0.635]（W/L/T 146/78/135，n=359）", "self_route": "0.585 [0.545, 0.624]"}
BGE_TOK = {"taguchi": 5062, "taa_k_top350": 18235, "surprise_top350": 99128, "self_route": 116930}
BASELINE = "surprise_top350"
OUT = R / "vs_surprise"


def log(m):
    g.log(m)


def amap(p: Path) -> dict:
    return {(r["corpus"], r["qtype"], r["question_id"]): r for r in g.read_jsonl(p) if r.get("answer")}


def qtexts():
    q = {}
    for c in g.CORPORA:
        for t in g.QTYPES:
            q.update({(c, t, str(x["id"])): x["text"] for x in g.queries(c, t)})
    return q


def jpath(side):
    return OUT / f"judgments_{side}_vs_{BASELINE}.jsonl"


def stage_judge(workers):
    sample = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    keys_all = list(zip(sample.corpus, sample.qtype, sample.question_id))
    bb = amap(BASEDIR / f"answers_{BASELINE}.jsonl")
    qt = qtexts()
    tasks = []
    for side in SIDES:
        aa = amap(FULL / f"answers_{side}.jsonl")
        done = {(r["corpus"], r["qtype"], r["question_id"]) for r in g.read_jsonl(jpath(side)) if r.get("overall")}
        ks = [k for k in keys_all if k in aa and k in bb and k not in done]
        log(f"judge {side} vs {BASELINE}: {len(done)} cached, {len(ks)} to judge; "
            f"missing answers: {side} {sum(k not in aa for k in keys_all)}, {BASELINE} {sum(k not in bb for k in keys_all)}")
        tasks += [(side, k, aa[k]) for k in ks]

    def one(q, a, b):
        return g.call_api(g.base.JUDGE_PROMPT.format(question=q, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000]),
                          "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

    def work(t):
        side, k, a = t
        b = bb[k]
        f, uf, nf = one(qt[k], a["answer"], b["answer"])  # fwd: A = method
        if f is None:
            return t, None, None, nf
        r, ur, nr = one(qt[k], b["answer"], a["answer"])  # rev: A = baseline
        u = {x: uf[x] + ur[x] for x in uf}
        if r is None:
            return t, None, u, nf + nr
        return t, dict(fwd=f[0], rev=r[0], raw_fwd=f[1], raw_rev=r[1], **g.base.resolve_pair(f[0], r[0])), u, nf + nr

    n_ok, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, t) for t in tasks]):
            try:
                t, res, u, n = fu.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}"); continue
            side, k, a = t
            if res is None:
                log(f"judge failed {side} {k}"); continue
            g.append_jsonl(jpath(side), dict(corpus=k[0], qtype=k[1], question_id=k[2], adaptive=side, baseline=BASELINE,
                                             k_method=a["k"], k_baseline=bb[k]["k"], api_calls=n,
                                             usage_prompt_tokens=u["prompt_tokens"], usage_completion_tokens=u["completion_tokens"],
                                             usage_cost=u["cost"], model=g.base.JUDGE_MODEL, **res))
            n_ok += 1
            if n_ok % 20 == 0 or n_ok == len(tasks):
                log(f"judged {n_ok}/{len(tasks)} ({(time.time() - t0) / 60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error during judge")


def stage_summary(seed=20260927):
    rng = np.random.default_rng(seed)
    sample = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    bb = amap(BASEDIR / f"answers_{BASELINE}.jsonl")
    route = {(r["corpus"], r["qtype"], r["question_id"]): r for r in g.read_jsonl(BASEDIR / "routing_self_route.jsonl")}
    ans = {s: amap(FULL / f"answers_{s}.jsonl") for s in SIDES}
    jud = {s: {(r["corpus"], r["qtype"], r["question_id"]): r for r in g.read_jsonl(jpath(s)) if r.get("overall")} for s in SIDES}
    rows = []
    for c, t, q in zip(sample.corpus, sample.qtype, sample.question_id):
        k = (c, t, q)
        b = bb.get(k, {})
        rt = route.get(k) if BASELINE == "self_route" else None
        row = dict(corpus=c, qtype=t, question_id=q, scope="global" if "global" in t else "local",
                   K_base=b.get("k"), tok_base=b.get("context_tokens"),
                   route_tok=(float(rt["usage_prompt_tokens"]) + float(rt["usage_completion_tokens"])) if rt else 0.0)
        for s in SIDES:
            a, j = ans[s].get(k, {}), jud[s].get(k, {})
            row.update({f"K_{s}": a.get("k"), f"tok_{s}": a.get("context_tokens"), f"overall_{s}": j.get("overall"),
                        f"score_{s}": g.SCORE.get(j.get("overall"), np.nan)})
        rows.append(row)
    d = pd.DataFrame(rows)
    d["tok_base_incl_route"] = d.tok_base + d.route_tok
    d.to_csv(OUT / "per_query.csv", index=False)

    groups = [("pooled", d)] + [(c, d[d.corpus == c]) for c in g.CORPORA] + [(s, d[d.scope == s]) for s in ("local", "global")] + \
             [(f"{c}/{s}", d[(d.corpus == c) & (d.scope == s)]) for c in g.CORPORA for s in ("local", "global")]
    st, tk = [], []
    for s in SIDES:
        for gname, x in groups:
            xj = x[x[f"overall_{s}"].notna()]
            w, l, ti = (int((xj[f"overall_{s}"] == v).sum()) for v in ("adaptive", "baseline", "TIE"))
            wr, lo, hi = g.boot_ci(xj[f"score_{s}"], rng)
            st.append(dict(method=s, group=gname, n_judged=len(xj), wins=w, losses=l, ties=ti, wr=wr, ci_lo=lo, ci_hi=hi,
                           p_boot=g.boot_p(xj[f"score_{s}"], 0.5, rng), sign_p=g.sign_p(w, l),
                           mean_K=x[f"K_{s}"].mean(), mean_K_base=x.K_base.mean(),
                           mean_tok=x[f"tok_{s}"].mean(), mean_tok_base=x.tok_base.mean()))
            for kind, col in (("context", "tok_base"),) + ((("incl_route", "tok_base_incl_route"),) if BASELINE == "self_route" else ()):
                y = x[[f"tok_{s}", col]].dropna()
                diff = (y[f"tok_{s}"] - y[col]).to_numpy(float)
                m, dlo, dhi = g.boot_ci(diff, rng)
                tk.append(dict(method=s, group=gname, tokens=kind, n=len(y), mean_method=y[f"tok_{s}"].mean(), mean_base=y[col].mean(),
                               diff=m, ci_lo=dlo, ci_hi=dhi, p_boot=g.boot_p(diff, 0.0, rng),
                               ratio=y[f"tok_{s}"].mean() / y[col].mean() if len(y) else np.nan))
    # K3 vs K0 head-to-head on the same baseline: paired difference of scores
    hh = []
    for gname, x in groups:
        y = x[["score_K3", "score_K0"]].dropna()
        m, lo, hi = g.boot_ci((y.score_K3 - y.score_K0).to_numpy(float), rng)
        hh.append(dict(group=gname, n=len(y), wr_K3=y.score_K3.mean(), wr_K0=y.score_K0.mean(), diff=m, ci_lo=lo, ci_hi=hi,
                       p_boot=g.boot_p((y.score_K3 - y.score_K0).to_numpy(float), 0.0, rng)))
    st, tk, hh = pd.DataFrame(st), pd.DataFrame(tk), pd.DataFrame(hh)
    st.to_csv(OUT / "summary_stats.csv", index=False)
    tk.to_csv(OUT / "token_stats.csv", index=False)
    hh.to_csv(OUT / "k3_minus_k0_vs_baseline.csv", index=False)

    jrows = [r for s in SIDES for r in g.read_jsonl(jpath(s))]
    brows = g.read_jsonl(BASEDIR / f"answers_{BASELINE}.jsonl")
    jcost = sum(float(r.get("usage_cost") or 0) for r in jrows)
    bcost = sum(float(r.get("usage_cost") or 0) for r in brows)
    lb = LABEL[BASELINE]
    CN = {"pooled": "合并", "ap_news": "AP News", "podcast": "Podcast", "ect_qa": "ECT-QA"}

    def tab(sub):
        L = [f"| 方法 | 组 | n判定 | wr(方法 vs {lb}) [95% CI] | p_boot | 胜/负/平 | sign p | 平均K (方法/{lb}) | 平均输入token (方法/{lb}) |",
             "|---|---|---|---|---|---|---|---|---|"]
        for r in sub.itertuples():
            L.append(f"| {r.method} | {CN.get(r.group, r.group)} | {r.n_judged} | {r.wr:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {g.fp(r.p_boot)} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {g.fp(r.sign_p)} | {r.mean_K:.1f} / {r.mean_K_base:.1f} | {r.mean_tok:,.0f} / {r.mean_tok_base:,.0f} |")
        return L

    main_g = ["pooled"] + g.CORPORA + ["local", "global"]
    sub_g = [f"{c}/{s}" for c in g.CORPORA for s in ("local", "global")]
    order = lambda df, gs: pd.concat([df[(df.method == s) & (df.group == gg)] for s in SIDES for gg in gs])
    L = [f"# gte 主线附加实验：K3 / K0 vs {lb}（judge v2，用于选择主方法）", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}（America/New_York）。脚本：`archive/legacy_scripts/{Path(__file__).name}`"
         f"（评审/统计）、`gte_baselines_gen.py`（{lb} 答案生成）。", "",
         "## 设置",
         "- 查询：360 条（3 语料 × 4 类 × 30），与 `full_k0_vs_k3/` 相同。",
         "- 答案流程（三方相同）：gte-large-en-v1.5 全语料 cosine top-350 → bge-reranker-v2-m3（`caches/bge_m3_rerank_gte_top350.json`）→ 取前 K → "
         "GEN_PROMPT → OpenRouter `google/gemini-2.5-flash`，T=0。K3/K0 答案直接取自 `full_k0_vs_k3/`；"
         f"{lb} 答案在 `baselines_gen/answers_{BASELINE}.jsonl`（K 表 `results/embedding_swap_gte-large-en-v1.5/per_query_{BASELINE}.csv`，超参数与 bge 版一致）。",
         "- 评审：judge v2，`run_aq_k_ablation.py` 中通用措辞的 JUDGE_PROMPT（三个语料统一使用，未用 `judge_v2.py` 的 ECT 版），"
         "OpenRouter `google/gemini-2.5-flash`，T=0；双向（A/B 互换），单准则两次一致才算胜，否则 TIE；4 准则中 ≥2 且多于对方定 overall。",
         f"- wr 从方法（K3 或 K0）视角：胜=1、平=0.5、负=0；wr>0.5 表示方法优于 {lb}。Bootstrap B=10000，seed={seed}；p_boot 双侧对 0.5；sign p 为决定性对的二项检验。",
         "- 输入 token = 所选 chunk 的 `n_tokens` 之和。", "",
         f"## 主表：wr vs {lb}（合并 / 分语料 / local-global）", ""] + tab(order(st, main_g)) + [
         "", "## 语料 × scope", ""] + tab(order(st, sub_g)) + [
         "", f"## K3 与 K0 对 {lb} 的胜率差（同一批查询成对，score_K3 − score_K0，bootstrap 95% CI）", "",
         "| 组 | n | wr(K3) | wr(K0) | 差 [95% CI] | p_boot |", "|---|---|---|---|---|---|"]
    for r in hh[hh.group.isin(main_g)].itertuples():
        L.append(f"| {CN.get(r.group, r.group)} | {r.n} | {r.wr_K3:.3f} | {r.wr_K0:.3f} | {r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {g.fp(r.p_boot)} |")
    L += ["", f"## 成对 token 差（方法 − {lb}，bootstrap 95% CI）", "",
          "| 方法 | 组 | 口径 | n | 平均方法 | 平均基线 | 差 [95% CI] | 比值 | p_boot |", "|---|---|---|---|---|---|---|---|---|"]
    for r in tk[tk.group.isin(main_g)].itertuples():
        L.append(f"| {r.method} | {CN.get(r.group, r.group)} | {'仅输入' if r.tokens == 'context' else '含路由'} | {r.n} | {r.mean_method:,.0f} | {r.mean_base:,.0f} | "
                 f"{r.diff:,.0f} [{r.ci_lo:,.0f}, {r.ci_hi:,.0f}] | {r.ratio:.2f} | {g.fp(r.p_boot)} |")
    p3 = st[(st.method == "K3") & (st.group == "pooled")].iloc[0]
    L += ["", "## 与 bge 版对照", "",
          f"- bge 版 K3 vs {lb}：{BGE_REF[BASELINE]}；bge 版 {lb} 平均输入 token {BGE_TOK[BASELINE]:,}。",
          f"- gte 版 K3 vs {lb}：{p3.wr:.3f} [{p3.ci_lo:.3f}, {p3.ci_hi:.3f}]（n={p3.n_judged}，W/L/T {p3.wins}/{p3.losses}/{p3.ties}）。",
          "- 两者差异同时包含 dense 检索器变化（候选池、rerank 顺序、所有 K 表）与生成路径变化（bge 版 surprise 有 139 条走 Gemini 直连、K3 AP/Podcast 走 Gemini 直连；gte 版全部 OpenRouter）。",
          "", "## API 用量（OpenRouter usage 回报，含重试）", "",
          f"- {lb} 答案生成：{len(brows)} 条，{sum(r.get('api_calls', 0) for r in brows)} 次调用，prompt {sum(r.get('usage_prompt_tokens') or 0 for r in brows):,.0f} tokens，${bcost:.3f}",
          f"- 评审：{len(jrows)} 对（{sum(r.get('api_calls', 0) for r in jrows)} 次调用），${jcost:.3f}",
          f"- 合计：${bcost + jcost:.3f}", "",
          "## 注意事项",
          "- 单一 LLM 裁判（gemini-2.5-flash），与生成模型同族；bge 版 gpt-4o 抽检显示非 TIE 方向一致但 TIE 率差异大。",
          "- 本实验只比较 K3/K0 与一个基线；其余基线（Taguchi、TAA-k、Self-Route）在 gte 下尚未评审。", "",
          "## 文件",
          f"- `judgments_K3_vs_{BASELINE}.jsonl`、`judgments_K0_vs_{BASELINE}.jsonl`：双向评审原文与结果；`per_query.csv`；`summary_stats.csv`；`token_stats.csv`；"
          "`k3_minus_k0_vs_baseline.csv`；`run_log.txt`。", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary written; judge cost ${jcost:.3f}, {BASELINE} gen cost ${bcost:.3f}")
    print(st[st.group.isin(main_g)].round(3).to_string(index=False))


def main():
    global OUT, BASELINE
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["judge", "summary", "all"])
    ap.add_argument("--baseline", default=BASELINE, choices=list(LABEL))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    BASELINE = a.baseline
    OUT = Path(a.out_dir) if a.out_dir else R / f"vs_{BASELINE.split('_')[0]}"
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT; g.base.LOG_PATH = OUT / "run_log.txt"
    log(f"=== {Path(__file__).name} stage={a.stage} baseline={BASELINE} workers={a.workers} ===")
    if a.stage in ("judge", "all"):
        g.set_low_priority()
        g.base.setup_client("openrouter")
        stage_judge(a.workers)
    if a.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
