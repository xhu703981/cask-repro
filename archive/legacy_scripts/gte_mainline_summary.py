#!/usr/bin/env python3
"""gte mainline: top-level results/gte_mainline/SUMMARY.md (Chinese), stages 1-3 only.

Reads only (never regenerates answers/judgments):
  full_k0_vs_k3/{summary_stats.csv, per_query.csv, answers_K3/K0.jsonl, judgments_judge_v2.jsonl, run_log.txt}
  baselines_gen/{summary_k_tokens.csv, token_diff_bootstrap.csv, routing_self_route.jsonl, answers_*.jsonl, run_log.txt}
  caches/bge_m3_rerank_gte_top350.json (coverage check)
Stage 4 (judging K3/K0 vs baselines) was deliberately NOT run (user decision 2026-09-27).

  python gte_mainline_summary.py
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

WS = _REPO
R = WS / "results" / "gte_mainline"
FULL, BASE = R / "full_k0_vs_k3", R / "baselines_gen"
CORPORA = ["ap_news", "podcast", "ect_qa"]
CN = {"pooled": "合并", "ap_news": "AP News", "podcast": "Podcast", "ect_qa": "ECT-QA", "local": "local", "global": "global"}
BMETH = ["taguchi", "taa_k_top350", "surprise_top350", "self_route"]
LABEL = {"K3": "K3 (residual-k3)", "K0": "K0", "taguchi": "Taguchi（全语料 K）", "taa_k_top350": "TAA-k@top350",
         "surprise_top350": "surprise@top350", "self_route": "Self-Route {10,300}"}
BGE_WR = {"taguchi": ("0.887 [0.858, 0.915]", "5,062"), "taa_k_top350": ("0.748 [0.714, 0.781]", "18,235"),
          "surprise_top350": ("0.595 [0.556, 0.635]", "99,128"), "self_route": ("0.585 [0.545, 0.624]", "116,930（+约 6.4k 路由）")}


def jl(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def fp(p):
    return "-" if not np.isfinite(p) else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")


def stage_minutes(log: Path, script: str) -> dict:
    """Wall-clock minutes per stage: from each '=== script stage=X' header to the last line before the next header."""
    spans, cur = {}, None
    if not log.exists():
        return {}
    for line in log.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (.*)", line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        h = re.search(rf"=== {re.escape(script)} stage=(\w+)", m.group(2))
        if h:
            cur = h.group(1)
            spans.setdefault(cur, []).append([ts, ts])
        elif cur:
            spans[cur][-1][1] = ts
    return {k: sum((b - a).total_seconds() for a, b in v) / 60 for k, v in spans.items()}


def usage(rows, only_new=True):
    rs = [r for r in rows if not (only_new and r.get("reused_from"))]
    return len(rs), sum(float(r.get("api_calls") or 0) for r in rs), sum(float(r.get("usage_cost") or 0) for r in rs)


def main():
    st = pd.read_csv(FULL / "summary_stats.csv") if (FULL / "summary_stats.csv").exists() else None
    kt = pd.read_csv(BASE / "summary_k_tokens.csv") if (BASE / "summary_k_tokens.csv").exists() else None
    td = pd.read_csv(BASE / "token_diff_bootstrap.csv") if (BASE / "token_diff_bootstrap.csv").exists() else None
    sample = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    cache = json.loads((WS / "caches" / "bge_m3_rerank_gte_top350.json").read_text(encoding="utf-8"))
    from collections import Counter
    per_q = Counter(k.rsplit("|", 1)[0] for k in cache)  # only top-350 pool pairs are ever inserted
    n_cov = sum(per_q.get(f"{c}|{t}|{q}", 0) >= 350 for c, t, q in zip(sample.corpus, sample.qtype, sample.question_id))
    a3, a0, jj = jl(FULL / "answers_K3.jsonl"), jl(FULL / "answers_K0.jsonl"), jl(FULL / "judgments_judge_v2.jsonl")
    route = jl(BASE / "routing_self_route.jsonl")
    bans = {m: jl(BASE / f"answers_{m}.jsonl") for m in BMETH}
    tf, tb = stage_minutes(FULL / "run_log.txt", "gte_k0_vs_k3_aq.py"), stage_minutes(BASE / "run_log.txt", "gte_baselines_gen.py")
    n = len(sample)
    VS = {}  # baseline -> (summary_stats, token_stats, head-to-head, judgments count, judge cost)
    for m in BMETH:
        vd = R / f"vs_{m.split('_')[0]}"
        if (vd / "summary_stats.csv").exists():
            jr = jl(vd / f"judgments_K3_vs_{m}.jsonl") + jl(vd / f"judgments_K0_vs_{m}.jsonl")
            VS[m] = (pd.read_csv(vd / "summary_stats.csv"), pd.read_csv(vd / "token_stats.csv"),
                     pd.read_csv(vd / "k3_minus_k0_vs_baseline.csv"), len(jr), sum(float(r.get("usage_cost") or 0) for r in jr), vd.name)

    # ---- costs (new calls only; pilot-reused rows listed separately)
    _, gc2, gcost2 = usage(a3 + a0)
    _, jc2, jcost2 = usage(jj)
    pil_cost = sum(float(r.get("usage_cost") or 0) for r in a3 + a0 + jj if r.get("reused_from"))
    rcost = sum(float(r.get("usage_cost") or 0) for r in route)
    bcost = {m: sum(float(r.get("usage_cost") or 0) for r in v) for m, v in bans.items()}
    vs_cost = sum(v[4] for v in VS.values())
    total_new = gcost2 + jcost2 + rcost + sum(bcost.values()) + vs_cost

    L = ["# gte 主线实验（gte-large-en-v1.5）总览", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}（America/New_York）。由 `archive/legacy_scripts/gte_mainline_summary.py` 汇总生成，只读取各子目录产物。", "",
         "> 范围：stage 1（重排缓存扩到 360 条）、stage 2（K0 vs K3 全量生成+评审）、Self-Route 路由（360 条）；"
         "另按用户指定生成了 surprise@top350 答案并评审 K3/K0 vs surprise（见主表 3）。"
         "其余基线（Taguchi、TAA-k、Self-Route）在 gte 下尚未评审，答案也未生成完"
         f"（Taguchi {len(bans['taguchi'])}/{n}、TAA-k {len(bans['taa_k_top350'])}/{n}、Self-Route {len(bans['self_route'])}/{n}，可续跑）。", "",
         "## 统一流程", "",
         "gte-large-en-v1.5 全语料 cosine top-350 → BAAI/bge-reranker-v2-m3（fp32，max_length=8192，缓存 `caches/bge_m3_rerank_gte_top350.json`）→ 按方法取前 K → "
         "GEN_PROMPT（`run_aq_k_ablation.py`）→ OpenRouter `google/gemini-2.5-flash`，T=0。所有生成、路由、评审都走 OpenRouter 同一路径。"
         "K 表来自 `results/embedding_swap_gte-large-en-v1.5/`，超参数与 bge 版一致，未调参。"
         "评审 v2 使用 `run_aq_k_ablation.py` 中的通用措辞 JUDGE_PROMPT（三个语料统一使用；`judge_v2.py` 里带 “earnings-call transcripts” 的 ECT 版本未使用）。", "",
         "## 各阶段状态", "",
         "| 阶段 | 内容 | 完成度 | 墙钟时间 | OpenRouter 实际费用 | 产物 |", "|---|---|---|---|---|---|",
         f"| 1 | 重排缓存扩到全部查询（本地 GPU） | {n_cov}/{n} 条查询有 top-350 分数；缓存 {len(cache):,} 个 pair | {tf.get('rerank', float('nan')):.0f} min | $0 | `caches/bge_m3_rerank_gte_top350.json` |",
         f"| 2 | K0 vs K3 全量：生成 + 双向评审 v2 | 答案 K3 {len(a3)}/{n}、K0 {len(a0)}/{n}；判定 {len(jj)}/{n}（其中 pilot 复用 {sum(1 for r in jj if r.get('reused_from'))}） | "
         f"生成 {tf.get('gen', float('nan')):.0f} + 评审 {tf.get('judge', float('nan')):.0f} min | 新调用 ${gcost2 + jcost2:.2f}（生成 ${gcost2:.2f} / 评审 ${jcost2:.2f}）；pilot 复用部分原花费 ${pil_cost:.2f} | `full_k0_vs_k3/` |",
         f"| 3 | 基线答案生成（Taguchi / TAA-k / surprise / Self-Route 含路由） | 路由 {len(route)}/{n}；答案 " + "、".join(f"{m} {len(v)}/{n}" for m, v in bans.items()) +
         f" | 合计 {sum(tb.values()):.0f} min（路由+生成） | ${rcost + sum(bcost.values()):.2f}（路由 ${rcost:.2f}；" + "，".join(f"{m} ${c:.2f}" for m, c in bcost.items()) + ") | `baselines_gen/` |",
         ("| 4 | K3/K0 vs 基线评审 | **未运行**（用户决定） | - | - | - |" if not VS else
          "| 4（部分） | K3/K0 vs 基线评审（仅用户指定的基线） | " + "；".join(f"{LABEL[m]}：{v[3]} 对判定（K3+K0）" for m, v in VS.items()) +
          f" | - | ${vs_cost:.2f}（评审） | " + "、".join(f"`{v[5]}/`" for v in VS.values()) + " |"),
         "", f"本轮新产生的 OpenRouter 费用合计：**${total_new:.2f}**（另：pilot 已花 $1.74，其中与本轮复用的行对应 ${pil_cost:.2f}）。", ""]

    # ---- K3 vs K0
    if st is not None:
        L += ["## 主表 1：K3 vs K0（双向评审 v2，TIE=0.5，bootstrap B=10000）", "",
              "wr(K3) > 0.5 表示 K3 更好。p_boot 双侧对 0.5；sign p 为决定性对的二项检验。", "",
              "| 组 | n判定 | wr(K3) [95% CI] | p_boot | K3胜/K0胜/平 | sign p | 平均K (K3/K0) | 平均输入token (K3/K0) |", "|---|---|---|---|---|---|---|---|"]
        order = ["pooled"] + CORPORA + ["local", "global"] + [f"{c}/{s}" for c in CORPORA for s in ("local", "global")]
        for gname in order:
            r = st[st.group == gname]
            if not len(r):
                continue
            r = r.iloc[0]
            L.append(f"| {CN.get(gname, gname)} | {r.n_judged} | {r.wr_K3:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {fp(r.p_boot)} | "
                     f"{r.wins_K3}/{r.wins_K0}/{r.ties} | {fp(r.sign_p)} | {r.mean_K3:.1f} / {r.mean_K0:.1f} | {r.mean_tok_K3:,.0f} / {r.mean_tok_K0:,.0f} |")
        L += ["", "逐查询与三分位细节见 `full_k0_vs_k3/SUMMARY.md`。", ""]

    # ---- K / tokens per method
    if kt is not None:
        L += ["## 主表 2：各方法平均 K 与平均 token（gte，360 条；尚无基线胜率）", "",
              "输入 token = 所选 chunk 的 `n_tokens` 之和；Self-Route 另加路由调用 token（OpenRouter usage 的 prompt+completion）。", "",
              "| 方法 | 平均K 合并 | 平均K AP/Podcast/ECT | 平均K local/global | 平均输入token 合并 | 输入token AP/Podcast/ECT | 含路由合计 | bge版平均token |", "|---|---|---|---|---|---|---|---|"]
        bge_tok = {"K3": "60,532", "K0": "61,395"}
        for m in LABEL:
            x = kt[kt.method == m].set_index("group")
            if "pooled" not in x.index or not x.loc["pooled", "n_answers"]:
                continue
            f = lambda col, gs, fmt: " / ".join(fmt.format(x.loc[gg, col]) if gg in x.index else "-" for gg in gs)
            tot = f"{x.loc['pooled', 'mean_total_tokens_incl_route']:,.0f}（路由 {x.loc['pooled', 'mean_route_tokens']:,.0f}，升级率 {x.loc['pooled', 'escalate_rate']:.3f}）" if m == "self_route" else "同左"
            L.append(f"| {LABEL[m]} | {x.loc['pooled', 'mean_K']:.1f} | {f('mean_K', CORPORA, '{:.1f}')} | {f('mean_K', ['local', 'global'], '{:.1f}')} | "
                     f"{x.loc['pooled', 'mean_context_tokens']:,.0f} | {f('mean_context_tokens', CORPORA, '{:,.0f}')} | {tot} | {bge_tok.get(m, BGE_WR.get(m, ('', '-'))[1])} |")
        if route:
            rd = pd.DataFrame(route)
            rd["scope"] = np.where(rd.qtype.str.contains("global"), "global", "local")
            L += ["", "Self-Route 升级率（gte 路由）：" + "；".join(f"{CN[c]} {rd[rd.corpus == c].escalated.mean():.3f}" for c in CORPORA) +
                  "；" + "；".join(f"{s} {rd[rd.scope == s].escalated.mean():.3f}" for s in ("local", "global")) +
                  f"。合并 {rd.escalated.mean():.3f}（bge 版 0.653）；路由平均 {(rd.usage_prompt_tokens + rd.usage_completion_tokens).mean():,.0f} token/查询（bge 版约 6,378），"
                  f"路由总费用 ${rcost:.2f}；空回答（按原规则记为升级）{int(rd.empty_draft.sum())} 条。"]
        L += [""]

    if td is not None:
        L += ["## 成对 token 差（A − B，合并 360 条，bootstrap 95% CI）", "",
              "| A | B | 口径 | 平均A | 平均B | 差 [95% CI] |", "|---|---|---|---|---|---|"]
        for r in td[td.group == "pooled"].itertuples():
            L.append(f"| {r.a} | {LABEL[r.b]} | {'仅输入' if r.tokens == 'context' else '含路由'} | {r.mean_a:,.0f} | {r.mean_b:,.0f} | {r.mean_diff:,.0f} [{r.ci_lo:,.0f}, {r.ci_hi:,.0f}] |")
        L += ["", "分语料见 `baselines_gen/token_diff_bootstrap.csv`。", ""]

    # ---- method vs baseline (judged ones only)
    for m, (vs, vt, vh, nj, vc, vname) in VS.items():
        L += [f"## 主表 3：K3 / K0 vs {LABEL[m]}（judge v2，双向，TIE=0.5，bootstrap B=10000）", "",
              f"| 方法 | 组 | n判定 | wr(方法 vs {LABEL[m]}) [95% CI] | p_boot | 胜/负/平 | 平均K (方法/基线) | 平均输入token (方法/基线) |", "|---|---|---|---|---|---|---|---|"]
        for sd in ("K3", "K0"):
            for gname in ["pooled"] + CORPORA + ["local", "global"]:
                r = vs[(vs.method == sd) & (vs.group == gname)]
                if len(r):
                    r = r.iloc[0]
                    L.append(f"| {sd} | {CN[gname]} | {r.n_judged} | {r.wr:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {fp(r.p_boot)} | {r.wins}/{r.losses}/{r.ties} | "
                             f"{r.mean_K:.1f} / {r.mean_K_base:.1f} | {r.mean_tok:,.0f} / {r.mean_tok_base:,.0f} |")
        h = vh[vh.group == "pooled"].iloc[0]
        L += ["", f"K3 与 K0 对 {LABEL[m]} 的胜率差（成对）：合并 {h.wr_K3:.3f} vs {h.wr_K0:.3f}，差 {h['diff']:+.3f} [{h.ci_lo:+.3f}, {h.ci_hi:+.3f}]，p_boot={fp(h.p_boot)}。"
              f"详见 `{vname}/SUMMARY.md`。", ""]

    # ---- bge comparison
    L += ["## 与 bge 版主线的对照", "",
          "| 对比 | bge 版 wr(K3) [95% CI]（n=359） | gte 版 |", "|---|---|---|"]
    if st is not None:
        r = st[st.group == "pooled"].iloc[0]
        L.append(f"| K3 vs K0 | 0.632 [0.596, 0.669] | {r.wr_K3:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]（n={r.n_judged}） |")
    for m in BMETH:
        if m in VS:
            r = VS[m][0]; r = r[(r.method == "K3") & (r.group == "pooled")].iloc[0]
            L.append(f"| K3 vs {LABEL[m]} | {BGE_WR[m][0]} | {r.wr:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]（n={r.n_judged}） |")
        else:
            L.append(f"| K3 vs {LABEL[m]} | {BGE_WR[m][0]} | 未评审 |")
    L += ["", "- gte 与 bge 的差异不只来自 K 选择器：dense 检索器改变了 top-350 候选池、rerank 后的顺序以及所有 K 表。",
          "- bge 版 AP/Podcast 的 K3 答案走 Gemini 直连、K0 走 OpenRouter；gte 版两侧都走 OpenRouter，所以 gte 版 K3 vs K0 没有生成路径混杂。",
          "- bge 版 n=359（1 条 Podcast 缺 bge 重排分数）；gte 版 n=360。", ""]

    # ---- recommendation data
    if st is not None and kt is not None:
        r = st[st.group == "pooled"].iloc[0]
        x3 = kt[(kt.method == "K3") & (kt.group == "pooled")].iloc[0]
        x0 = kt[(kt.method == "K0") & (kt.group == "pooled")].iloc[0]
        L += ["## 主方法选择的参考数据（K0 vs K3；只陈述数字）", "",
              f"- 质量：合并 wr(K3 vs K0) = {r.wr_K3:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]，p_boot={fp(r.p_boot)}，K3胜/K0胜/平 = {r.wins_K3}/{r.wins_K0}/{r.ties}。"
              + ("CI 下界 > 0.5：K3 在答案质量上显著优于 K0。" if r.ci_lo > 0.5 else
                 ("CI 上界 < 0.5：K0 显著优于 K3。" if r.ci_hi < 0.5 else "CI 覆盖 0.5：两者质量差异不显著。")),
              f"- 成本：平均输入 token K3 {x3.mean_context_tokens:,.0f} vs K0 {x0.mean_context_tokens:,.0f}"
              f"（K0 相对 K3 {100 * (x0.mean_context_tokens / x3.mean_context_tokens - 1):+.1f}%）；平均 K {x3.mean_K:.1f} vs {x0.mean_K:.1f}。"]
        for gname in CORPORA + ["local", "global"]:
            s = st[st.group == gname]
            if len(s):
                s = s.iloc[0]
                L.append(f"- {CN[gname]}：wr(K3)={s.wr_K3:.3f} [{s.ci_lo:.3f}, {s.ci_hi:.3f}]，token K3/K0 = {s.mean_tok_K3:,.0f} / {s.mean_tok_K0:,.0f}")
        for m, (vs, vt, vh, nj, vc, vname) in VS.items():
            r3 = vs[(vs.method == "K3") & (vs.group == "pooled")].iloc[0]; r0 = vs[(vs.method == "K0") & (vs.group == "pooled")].iloc[0]
            h = vh[vh.group == "pooled"].iloc[0]
            L.append(f"- 对 {LABEL[m]}：K3 wr={r3.wr:.3f} [{r3.ci_lo:.3f}, {r3.ci_hi:.3f}]，K0 wr={r0.wr:.3f} [{r0.ci_lo:.3f}, {r0.ci_hi:.3f}]；"
                     f"成对差 {h['diff']:+.3f} [{h.ci_lo:+.3f}, {h.ci_hi:+.3f}]；基线平均输入 token {r3.mean_tok_base:,.0f}。")
        L += ["- 解读边界：以上只说明 K3、K0 之间以及它们与已评审基线之间的相对质量/成本；未评审的基线不下结论。评审为单一 LLM 裁判（gemini-2.5-flash，双向），"
              "bge 版 gpt-4o 抽检显示两裁判在非 TIE 判定上方向一致但 TIE 率差异大。", ""]

    L += ["## 目录", "",
          "- `pilot_local_k0_vs_k3/`：60 条 local pilot（未改动；其答案/判定按键复用到 full，复用条件为 K 与 chunk 行号完全一致）。",
          "- `full_k0_vs_k3/`：K0 vs K3 全量（`SUMMARY.md`、`summary_stats.csv`、`per_query.csv`、答案与判定 jsonl、`run_log.txt`）。",
          "- `baselines_gen/`：四个基线答案、Self-Route 路由记录、K/token 汇总（`SUMMARY.md`）。",
          "- `pipeline_console.log`：后台流水线的控制台输出。",
          ] + [f"- `{v[5]}/`：K3/K0 vs {LABEL[m]} 评审与统计（`SUMMARY.md`）。" for m, v in VS.items()] + [
          "- 脚本：`scripts/gte_k0_vs_k3_aq.py`（stage 1–2）、`scripts/gte_baselines_gen.py`（stage 3）、`scripts/gte_vs_baseline_judge.py`（K3/K0 vs 指定基线评审）、`scripts/gte_mainline_summary.py`（本文件）。", ""]
    (R / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
