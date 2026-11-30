#!/usr/bin/env python3
"""gte mainline, stage 3: answer generation for the four dynamic-K baselines (no judging).

Methods (K tables from results/embedding_swap_gte-large-en-v1.5/, hyper-parameters unchanged from bge runs):
  taguchi          per_query_taguchi.csv        column K  (full-corpus pool, largest gap + retrieve_more=5)
  taa_k_top350     per_query_taa_k_top350.csv   column K  (dense top-350 pool)
  surprise_top350  per_query_surprise_top350.csv column K (dense top-350 pool)
  self_route       routing re-run here under gte contexts: seed = top-10 after gte dense top-350 ->
                   bge-reranker-v2-m3; ROUTE_PROMPT and parse_route are read verbatim (AST) from
                   scripts/self_route_adapter.py; OpenRouter google/gemini-2.5-flash, T=0, max_tokens=512
                   (as the bge run). "unanswerable" (or empty) => effective_K=300, else 10.

Answer shell identical to gte_k0_vs_k3_aq.py (functions imported from it): gte dense top-350 ->
bge-reranker-v2-m3 (shared cache caches/bge_m3_rerank_gte_top350.json, must already cover all 360
queries) -> top-K -> GEN_PROMPT, OpenRouter google/gemini-2.5-flash, T=0, max_tokens=8192.

Stages (resume-safe, append-only jsonl):
  route    <out>/routing_self_route.jsonl
  gen      <out>/answers_<method>.jsonl
  summary  <out>/per_query_k_tokens.csv, summary_k_tokens.csv, SUMMARY.md (Chinese)
  all      route -> gen -> summary

  python gte_baselines_gen.py all --workers 2
"""
from __future__ import annotations

import argparse
import ast
import re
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
KDIR = WS / "results" / "embedding_swap_gte-large-en-v1.5"
OUT = WS / "results" / "gte_mainline" / "baselines_gen"
FULL = WS / "results" / "gte_mainline" / "full_k0_vs_k3"  # sampled_queries.csv (360) + K3/K0 answers
METHODS = {
    "taguchi": KDIR / "per_query_taguchi.csv",
    "taa_k_top350": KDIR / "per_query_taa_k_top350.csv",
    "surprise_top350": KDIR / "per_query_surprise_top350.csv",
    "self_route": None,
}
K_SEED, K_FULL = 10, 300
ROUTE_MAX_TOKENS = 512
ROUTE_MAX_CONTEXT_CHARS = 120_000


def _load_route_defs():
    """Take ROUTE_PROMPT and parse_route verbatim from the bge-era adapter (no import side effects)."""
    src = (WS / "archive" / "legacy_scripts" / "self_route_adapter.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "ROUTE_PROMPT" for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "parse_route")]
    assert len(keep) == 2
    ns = {"re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "self_route_adapter.py", "exec"), ns)
    return ns["ROUTE_PROMPT"], ns["parse_route"]


ROUTE_PROMPT, parse_route = _load_route_defs()


def log(msg):
    g.log(msg)


def keys360() -> pd.DataFrame:
    s = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    assert len(s) == 360, len(s)
    return s


def pools(cache):
    """(corpus, qtype, qid, qtext, reranked top-350 row ids)."""
    out = []
    for c, t, q, qt, top in g.iter_pool(keys360()):
        sc = np.asarray([cache[f"{c}|{t}|{q}|{int(i)}"] for i in top], float)  # KeyError => rerank incomplete
        out.append((c, t, q, qt, top[np.argsort(-sc)]))
    return out


def load_cache():
    import json
    return json.loads(g.CACHE.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ route
def stage_route(cache, workers):
    rp = OUT / "routing_self_route.jsonl"
    done = {(r["corpus"], r["qtype"], r["question_id"]) for r in g.read_jsonl(rp)}
    texts = {c: pd.read_parquet(g.DATA / c / "text_units.parquet")["text"].astype(str).tolist() for c in g.CORPORA}
    todo = [p for p in pools(cache) if p[:3] not in done]
    log(f"route: {len(done)} cached, {len(todo)} to route (workers={workers}, max_tokens={ROUTE_MAX_TOKENS})")

    def work(p):
        c, t, q, qt, rr = p
        seed = [int(i) for i in rr[:K_SEED]]
        context = "\n\n".join(f"[{i + 1}] {texts[c][j]}" for i, j in enumerate(seed))[:ROUTE_MAX_CONTEXT_CHARS]
        out, u, n = g.call_api(ROUTE_PROMPT.format(context=context, question=qt), "route",
                               lambda s: (s,), max_tokens=ROUTE_MAX_TOKENS)  # any output (even empty) is a decision
        return p, seed, out, u, n

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(work, p) for p in todo]):
            try:
                p, seed, out, u, n = f.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}"); continue
            if out is None:
                log(f"route failed {p[:3]}"); continue
            draft = out[0]
            esc, dec = parse_route(draft)
            g.append_jsonl(rp, dict(corpus=p[0], qtype=p[1], question_id=p[2], seed_k=K_SEED, full_k=K_FULL,
                                    seed_chunk_rows=seed, draft=draft, empty_draft=not draft.strip(),
                                    escalated=int(esc), route_decision=dec, effective_K=K_FULL if esc else K_SEED,
                                    api_calls=n, usage_prompt_tokens=u["prompt_tokens"],
                                    usage_completion_tokens=u["completion_tokens"], usage_cost=u["cost"],
                                    model=g.base.GEN_MODEL))
            n_ok += 1
            if n_ok % 20 == 0 or n_ok == len(todo):
                log(f"routed {n_ok}/{len(todo)}")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error during route")


# ------------------------------------------------------------------ gen
def kmap(method):
    if method == "self_route":
        r = g.read_jsonl(OUT / "routing_self_route.jsonl")
        return {(x["corpus"], x["qtype"], x["question_id"]): int(x["effective_K"]) for x in r}
    d = pd.read_csv(METHODS[method], dtype={"question_id": str})
    return {(a, b, c): int(k) for a, b, c, k in zip(d.corpus, d.qtype, d.question_id, d.K)}


def stage_gen(cache, workers, methods):
    tu = {c: pd.read_parquet(g.DATA / c / "text_units.parquet") for c in g.CORPORA}
    txt = {c: tu[c]["text"].astype(str).tolist() for c in g.CORPORA}
    ntk = {c: tu[c]["n_tokens"].astype(int).to_numpy() for c in g.CORPORA}
    P = pools(cache)
    for m in methods:
        km = kmap(m)
        ap = OUT / f"answers_{m}.jsonl"
        done = {(r["corpus"], r["qtype"], r["question_id"]) for r in g.read_jsonl(ap) if r.get("answer")}
        recs, miss = [], 0
        for c, t, q, qt, rr in P:
            if (c, t, q) not in km:
                miss += 1; continue
            if (c, t, q) in done:
                continue
            k = max(1, min(km[(c, t, q)], g.TOP_POOL))
            sel = rr[:k]
            recs.append(dict(corpus=c, qtype=t, question_id=q, question=qt, k=k, chunk_rows=[int(i) for i in sel],
                             chunks=[txt[c][int(i)] for i in sel], context_tokens=int(ntk[c][sel].sum())))
        log(f"gen {m}: {len(done)} cached, {len(recs)} to generate, {miss} without K (workers={workers})")

        def work(r):
            context = "\n\n---\n\n".join(r["chunks"])[: g.base.MAX_CONTEXT_CHARS]
            ans, u, n = g.call_api(g.base.GEN_PROMPT.format(context=context, question=r["question"]), "gen", lambda s: s or None)
            return r, ans, u, n

        n_ok, t0 = 0, time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(work, r) for r in recs]):
                try:
                    r, ans, u, n = f.result()
                except g.FatalAPIError as e:
                    log(f"FATAL {e}"); continue
                if not ans:
                    log(f"gen {m} failed {r['corpus']}/{r['question_id']}"); continue
                g.append_jsonl(ap, dict(corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"], method=m,
                                        k=r["k"], context_tokens=r["context_tokens"], chunk_rows=r["chunk_rows"],
                                        answer=ans, api_calls=n, usage_prompt_tokens=u["prompt_tokens"],
                                        usage_completion_tokens=u["completion_tokens"], usage_cost=u["cost"],
                                        model=g.base.GEN_MODEL))
                n_ok += 1
                if n_ok % 20 == 0 or n_ok == len(recs):
                    log(f"gen {m} {n_ok}/{len(recs)} ({(time.time() - t0) / 60:.1f} min)")
        if g.STOP.is_set():
            raise SystemExit(f"stopped on billing error during gen {m}")


# ------------------------------------------------------------------ summary
BGE_REF_TOK = {"K3": 60532, "K0": 61395, "taguchi": 5062, "taa_k_top350": 18235, "surprise_top350": 99128, "self_route": 116930}
LABEL = {"K3": "K3 (residual-k3)", "K0": "K0", "taguchi": "Taguchi", "taa_k_top350": "TAA-k@top350",
         "surprise_top350": "surprise@top350", "self_route": "Self-Route {10,300}"}


def per_query_table() -> pd.DataFrame:
    s = keys360()
    rows = []
    srcs = {"K3": FULL / "answers_K3.jsonl", "K0": FULL / "answers_K0.jsonl",
            **{m: OUT / f"answers_{m}.jsonl" for m in METHODS}}
    for m, p in srcs.items():
        for r in g.read_jsonl(p):
            if r.get("answer"):
                rows.append(dict(corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"], method=m,
                                 k=r["k"], context_tokens=r["context_tokens"], gen_cost=r.get("usage_cost"),
                                 reused=bool(r.get("reused_from"))))
    d = pd.DataFrame(rows).drop_duplicates(["corpus", "qtype", "question_id", "method"], keep="last")
    route = pd.DataFrame(g.read_jsonl(OUT / "routing_self_route.jsonl"))
    if len(route):
        route = route.drop_duplicates(["corpus", "qtype", "question_id"], keep="last")
        route["route_tokens"] = route.usage_prompt_tokens.astype(float) + route.usage_completion_tokens.astype(float)
        d = d.merge(route[["corpus", "qtype", "question_id", "escalated", "empty_draft", "route_tokens", "usage_cost"]]
                    .rename(columns={"usage_cost": "route_cost"}).assign(method="self_route"),
                    on=["corpus", "qtype", "question_id", "method"], how="left")
    else:
        d["escalated"] = d["route_tokens"] = d["route_cost"] = np.nan
    d["scope"] = np.where(d.qtype.str.contains("global"), "global", "local")
    d["total_tokens_incl_route"] = d.context_tokens + d.route_tokens.fillna(0)
    key = s[["corpus", "qtype", "question_id"]]
    return key.merge(d, on=["corpus", "qtype", "question_id"], how="left")


def stage_summary(seed=20260927):
    d = per_query_table()
    d.to_csv(OUT / "per_query_k_tokens.csv", index=False)
    groups = [("pooled", lambda x: x)] + [(c, lambda x, c=c: x[x.corpus == c]) for c in g.CORPORA] + \
             [(sc, lambda x, sc=sc: x[x.scope == sc]) for sc in ("local", "global")]
    rows = []
    for m in LABEL:
        dm = d[d.method == m]
        for gname, f in groups:
            x = f(dm)
            rows.append(dict(method=m, group=gname, n_answers=len(x), mean_K=x.k.mean(), median_K=x.k.median(),
                             mean_context_tokens=x.context_tokens.mean(),
                             escalate_rate=x.escalated.astype(float).mean() if m == "self_route" else np.nan,
                             mean_route_tokens=x.route_tokens.mean() if m == "self_route" else np.nan,
                             mean_total_tokens_incl_route=x.total_tokens_incl_route.mean(),
                             gen_cost=float(np.nansum(x.gen_cost.astype(float))),
                             route_cost=float(np.nansum(x.route_cost.astype(float))) if m == "self_route" else 0.0))
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "summary_k_tokens.csv", index=False)

    # paired token difference (K3 / K0 minus baseline), bootstrap CI (B=10000)
    rng = np.random.default_rng(seed)
    wide = d.pivot_table(index=["corpus", "qtype", "question_id"], columns="method", values="context_tokens")
    wide_tot = d.pivot_table(index=["corpus", "qtype", "question_id"], columns="method", values="total_tokens_incl_route")
    trows = []
    for a in ("K3", "K0"):
        for b in METHODS:
            for gname in ["pooled"] + g.CORPORA:
                for kind, W in (("context", wide), ("incl_route", wide_tot)):
                    if a not in W or b not in W:
                        continue
                    w = W if gname == "pooled" else W.loc[W.index.get_level_values(0) == gname]
                    diff = (w[a] - w[b]).dropna().to_numpy()
                    m, lo, hi = g.boot_ci(diff, rng)
                    trows.append(dict(a=a, b=b, group=gname, tokens=kind, n=len(diff), mean_a=w[a].mean(), mean_b=w[b].mean(),
                                      mean_diff=m, ci_lo=lo, ci_hi=hi, p_boot=g.boot_p(diff, 0.0, rng)))
    tt = pd.DataFrame(trows)
    tt.to_csv(OUT / "token_diff_bootstrap.csv", index=False)

    route = pd.DataFrame(g.read_jsonl(OUT / "routing_self_route.jsonl"))
    L = ["# gte 主线 stage 3：四个动态 K 基线的答案生成（不含评审）", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}（America/New_York）。脚本：`archive/legacy_scripts/{Path(__file__).name}`。", "",
         "## 设置",
         "- 查询：与 `full_k0_vs_k3/sampled_queries.csv` 相同的 360 条（3 语料 × 4 类 × 30）。",
         "- 答案流程与 K3/K0 完全相同：gte-large-en-v1.5 全语料 cosine top-350 → bge-reranker-v2-m3（共享缓存 "
         "`caches/bge_m3_rerank_gte_top350.json`）→ 取前 K → GEN_PROMPT（`run_aq_k_ablation.py`）→ OpenRouter `google/gemini-2.5-flash`，T=0，max_tokens=8192。",
         "- K 表：`results/embedding_swap_gte-large-en-v1.5/per_query_{taguchi,taa_k_top350,surprise_top350}.csv`（超参数与 bge 版相同，未调参）。",
         f"- Self-Route：在 gte 上下文下重跑路由。seed = rerank 后 top-{K_SEED}，路由 prompt 与 parse_route 逐字取自 `scripts/self_route_adapter.py`，"
         f"OpenRouter `google/gemini-2.5-flash`，T=0，max_tokens={ROUTE_MAX_TOKENS}（与 bge 版一致）；回答含 “unanswerable”（或为空）则 K={K_FULL}，否则 K={K_SEED}。",
         "- 输入 token = 所选 chunk 的 `n_tokens` 之和；Self-Route 路由调用的 token（prompt+completion，OpenRouter usage）单列，并给出“含路由”合计。",
         "", "## 每个方法的平均 K 与 token（K3/K0 来自 `full_k0_vs_k3/`）", "",
         "| 方法 | 组 | n答案 | 平均K | 中位K | 平均输入token | 路由token | 含路由合计 | 升级率 | bge版平均token(参考) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in st.itertuples():
        L.append(f"| {LABEL[r.method]} | {r.group} | {r.n_answers} | {r.mean_K:.1f} | {r.median_K:.0f} | {r.mean_context_tokens:,.0f} | "
                 + (f"{r.mean_route_tokens:,.0f} | {r.mean_total_tokens_incl_route:,.0f} | {r.escalate_rate:.3f}" if r.method == "self_route" else "- | - | -")
                 + (f" | {BGE_REF_TOK[r.method]:,} |" if r.group == "pooled" else " | - |"))
    L += ["", "## 成对 token 差（A − B，bootstrap B=10000 95% CI）", "",
          "| A | B | 组 | token 口径 | n | 平均A | 平均B | 差 [95% CI] | p_boot |", "|---|---|---|---|---|---|---|---|---|"]
    for r in tt[tt.group == "pooled"].itertuples():
        L.append(f"| {r.a} | {LABEL[r.b]} | {r.group} | {r.tokens} | {r.n} | {r.mean_a:,.0f} | {r.mean_b:,.0f} | "
                 f"{r.mean_diff:,.0f} [{r.ci_lo:,.0f}, {r.ci_hi:,.0f}] | {g.fp(r.p_boot)} |")
    L += ["", "（分语料见 `token_diff_bootstrap.csv`。）", "", "## API 用量（本目录全部调用，含重试；OpenRouter usage 回报）", ""]
    tot = 0.0
    if len(route):
        rc = float(np.nansum(route.usage_cost.astype(float)))
        tot += rc
        L.append(f"- Self-Route 路由：{len(route)} 条，{route.api_calls.sum():.0f} 次调用，prompt {route.usage_prompt_tokens.sum():,.0f} / completion "
                 f"{route.usage_completion_tokens.sum():,.0f} tokens，${rc:.3f}；空回答（记为升级）{int(route.empty_draft.sum())} 条；"
                 f"升级率 {route.escalated.mean():.3f}（bge 版 0.653）。")
    for m in METHODS:
        a = g.read_jsonl(OUT / f"answers_{m}.jsonl")
        c = float(np.nansum([float(x.get("usage_cost") or 0) for x in a]))
        tot += c
        L.append(f"- 生成 {LABEL[m]}：{len(a)} 条答案，{sum(x.get('api_calls', 0) for x in a)} 次调用，"
                 f"prompt {sum(x.get('usage_prompt_tokens') or 0 for x in a):,.0f} tokens，${c:.3f}")
    L += [f"- 合计：${tot:.3f}", "", "## 注意事项",
          "- 本阶段只生成答案，没有做 K3/K0 对基线的评审（按用户决定，之后只对选定的主方法评审）。",
          "- bge 版基线答案混用了 Gemini 直连与 OpenRouter；gte 版全部走 OpenRouter。",
          "- Self-Route 路由在 gte 上下文下重跑，升级率与 bge 版不同是预期内的（seed top-10 变了）。",
          "", "## 文件",
          "- `routing_self_route.jsonl` 路由原文、决策、usage；`answers_<method>.jsonl` 答案（含 chunk 行号、上下文 token、usage）；",
          "- `per_query_k_tokens.csv` 逐查询 K/token（含 K3/K0）；`summary_k_tokens.csv`；`token_diff_bootstrap.csv`；`run_log.txt`。", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary written; total cost this dir ${tot:.3f}")
    print(st.round(1).to_string(index=False))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["route", "gen", "summary", "all"])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--methods", default="taguchi,taa_k_top350,surprise_top350,self_route")
    a = ap.parse_args()
    OUT = Path(a.out_dir); OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT; g.base.LOG_PATH = OUT / "run_log.txt"
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    assert all(m in METHODS for m in methods), methods
    log(f"=== {Path(__file__).name} stage={a.stage} workers={a.workers} methods={methods} ===")
    cache = None
    if a.stage in ("route", "gen", "all"):
        cache = load_cache()
        g.set_low_priority()
        g.base.setup_client("openrouter")
    if a.stage in ("route", "all") and "self_route" in methods:
        stage_route(cache, a.workers)
    if a.stage in ("gen", "all"):
        stage_gen(cache, a.workers, methods)
    if a.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
