#!/usr/bin/env python3
"""Podcast pilot: corpus-size-normalized K0 versus the existing Surprise baseline.

Everything read or written by this script is under residual_k3_workspace.  The
pilot reuses the existing Podcast Surprise answers, generates only normalized-K0
answers, and evaluates each pair in both answer orders with judge v2.

K_size_norm = ceil(ksup0 * N_ref / N_corpus), clipped to [1, 300], where
N_ref is the median corpus size across the three benchmark corpora (3037).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gte_k0_vs_k3_aq as g  # noqa: E402

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace" or g.WS.resolve() != WS:
    raise RuntimeError(f"workspace guard failed: script={WS}, imported={g.WS}")

OUT = WS / "results" / "gte_mainline" / "podcast_size_normalized_k0_vs_surprise"
FULL = WS / "results" / "gte_mainline" / "full_k0_vs_k3"
BASE = WS / "results" / "gte_mainline" / "baselines_gen"
OLD_VS = WS / "results" / "gte_mainline" / "vs_surprise"
KCSV = WS / "results" / "embedding_swap_gte-large-en-v1.5" / "per_query_residual_k3_k0.csv"
CACHE = WS / "caches" / "bge_m3_rerank_gte_top350.json"
CORPUS = "podcast"
METHOD = "K0_size_norm"
BASELINE = "surprise_top350"
SEED = 20260927


def guard(path: Path) -> Path:
    p = path.resolve()
    if p != WS and WS not in p.parents:
        raise RuntimeError(f"refusing path outside residual_k3_workspace: {p}")
    return p


for _p in (OUT, FULL, BASE, OLD_VS, KCSV, CACHE):
    guard(_p)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def amap(path: Path) -> dict:
    return {(r["corpus"], r["qtype"], str(r["question_id"])): r
            for r in g.read_jsonl(path) if r.get("answer")}


def sample_table() -> pd.DataFrame:
    sample = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    sample = sample[sample.corpus == CORPUS][["corpus", "qtype", "question_id", "scope", "K0"]]
    k = pd.read_csv(KCSV, dtype={"question_id": str})
    k = k[k.corpus == CORPUS][["corpus", "qtype", "question_id", "ksup0"]]
    d = sample.merge(k, on=["corpus", "qtype", "question_id"], how="left", validate="one_to_one")
    if len(d) != 120 or d.ksup0.isna().any():
        raise RuntimeError(f"expected 120 complete Podcast queries, got {len(d)}, missing ksup0={d.ksup0.isna().sum()}")
    sizes = {c: len(pd.read_parquet(WS / "data" / c / "text_units.parquet", columns=["text"]))
             for c in g.CORPORA}
    n_ref = int(np.median(list(sizes.values())))
    d["N_corpus"] = sizes[CORPUS]
    d["N_ref"] = n_ref
    d["K_size_norm"] = np.ceil(d.ksup0 * n_ref / sizes[CORPUS]).clip(1, g.TOP_POOL).astype(int)
    d["K_increase"] = d.K_size_norm - d.K0
    return d.sort_values(["qtype", "question_id"]).reset_index(drop=True)


def build_records(d: pd.DataFrame) -> list[dict]:
    cache = __import__("json").loads(CACHE.read_text(encoding="utf-8"))
    want = {(r.corpus, r.qtype, r.question_id): int(r.K_size_norm) for r in d.itertuples()}
    tu = pd.read_parquet(WS / "data" / CORPUS / "text_units.parquet")
    texts = tu.text.astype(str)
    ntok = tu.n_tokens.astype(int)
    records = []
    missing = 0
    for c, t, q, qt, top in g.iter_pool(d):
        keys = [f"{c}|{t}|{q}|{int(i)}" for i in top]
        absent = [x for x in keys if x not in cache]
        if absent:
            missing += len(absent)
            continue
        scores = np.asarray([cache[x] for x in keys], float)
        rr = top[np.argsort(-scores)]
        kk = want[(c, t, q)]
        sel = rr[:kk]
        records.append(dict(corpus=c, qtype=t, question_id=q, question=qt, k=kk,
                            chunk_rows=[int(i) for i in sel], chunks=[texts.iloc[int(i)] for i in sel],
                            context_tokens=int(ntok.iloc[sel].sum())))
    if missing or len(records) != len(d):
        raise RuntimeError(f"rerank cache incomplete: records={len(records)}/{len(d)}, missing pair scores={missing}")
    return records


def stage_preflight() -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    d = sample_table()
    d.to_csv(OUT / "per_query_size_normalized_k0.csv", index=False)
    records = build_records(d)
    surprise = amap(BASE / f"answers_{BASELINE}.jsonl")
    old = amap(FULL / "answers_K0.jsonl")
    have = amap(OUT / f"answers_{METHOD}.jsonl")
    keys = {(r["corpus"], r["qtype"], r["question_id"]) for r in records}
    exact = sum(k in old and old[k].get("chunk_rows") == r["chunk_rows"]
                for r in records for k in [(r["corpus"], r["qtype"], r["question_id"])])
    if len(keys & set(surprise)) != 120:
        raise RuntimeError(f"existing Surprise coverage is {len(keys & set(surprise))}/120")
    log(f"preflight: Podcast 120; N=1829, N_ref=3037; mean K raw={d.K0.mean():.1f}, normalized={d.K_size_norm.mean():.1f} "
        f"(local={d[d.scope == 'local'].K_size_norm.mean():.1f}, global={d[d.scope == 'global'].K_size_norm.mean():.1f}); "
        f"Surprise answers=120; exact old-K0 contexts reusable={exact}; generated cache={len(keys & set(have))}")
    return records


def stage_gen(workers: int) -> None:
    records = stage_preflight()
    old = amap(FULL / "answers_K0.jsonl")
    dest = OUT / f"answers_{METHOD}.jsonl"
    have = amap(dest)
    for r in records:
        key = (r["corpus"], r["qtype"], r["question_id"])
        if key not in have and key in old and old[key].get("chunk_rows") == r["chunk_rows"]:
            x = dict(old[key]); x["side"] = METHOD; x["reused_from"] = "full_k0_vs_k3/answers_K0.jsonl"
            g.append_jsonl(dest, x); have[key] = x
    todo = [r for r in records if (r["corpus"], r["qtype"], r["question_id"]) not in have]
    log(f"gen: {len(have)}/120 cached or exact-reused; {len(todo)} paid generations (workers={workers})")

    def work(r):
        context = "\n\n---\n\n".join(r["chunks"])[:g.base.MAX_CONTEXT_CHARS]
        answer, usage, calls = g.call_api(g.base.GEN_PROMPT.format(context=context, question=r["question"]),
                                          "gen", lambda s: s or None)
        return r, answer, usage, calls

    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for future in as_completed([ex.submit(work, r) for r in todo]):
            try:
                r, answer, usage, calls = future.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}"); continue
            if not answer:
                log(f"gen failed {r['qtype']}/{r['question_id']}"); continue
            g.append_jsonl(dest, dict(corpus=CORPUS, qtype=r["qtype"], question_id=r["question_id"], side=METHOD,
                                      k=r["k"], context_tokens=r["context_tokens"], chunk_rows=r["chunk_rows"],
                                      answer=answer, api_calls=calls, usage_prompt_tokens=usage["prompt_tokens"],
                                      usage_completion_tokens=usage["completion_tokens"], usage_cost=usage["cost"],
                                      model=g.base.GEN_MODEL))
            done += 1
            if done % 10 == 0 or done == len(todo):
                log(f"gen {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error during generation")


def qtexts() -> dict:
    out = {}
    for t in g.QTYPES:
        out.update({(CORPUS, t, str(q["id"])): q["text"] for q in g.queries(CORPUS, t)})
    return out


def stage_judge(workers: int) -> None:
    method = amap(OUT / f"answers_{METHOD}.jsonl")
    baseline = amap(BASE / f"answers_{BASELINE}.jsonl")
    jp = OUT / f"judgments_{METHOD}_vs_{BASELINE}.jsonl"
    done = {(r["corpus"], r["qtype"], str(r["question_id"])) for r in g.read_jsonl(jp) if r.get("overall")}
    keys = [(r.corpus, r.qtype, r.question_id) for r in sample_table().itertuples()
            if (r.corpus, r.qtype, r.question_id) in method and (r.corpus, r.qtype, r.question_id) in baseline
            and (r.corpus, r.qtype, r.question_id) not in done]
    qt = qtexts()
    log(f"judge: {len(done)}/120 cached; {len(keys)} pairs, two paid calls each (workers={workers})")

    def one(question, a, b):
        prompt = g.base.JUDGE_PROMPT.format(question=question, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000])
        return g.call_api(prompt, "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

    def work(key):
        fwd, uf, nf = one(qt[key], method[key]["answer"], baseline[key]["answer"])
        if fwd is None:
            return key, None, None, nf
        rev, ur, nr = one(qt[key], baseline[key]["answer"], method[key]["answer"])
        usage = {x: uf[x] + ur[x] for x in uf}
        if rev is None:
            return key, None, usage, nf + nr
        result = dict(fwd=fwd[0], rev=rev[0], raw_fwd=fwd[1], raw_rev=rev[1],
                      **g.base.resolve_pair(fwd[0], rev[0]))
        return key, result, usage, nf + nr

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for future in as_completed([ex.submit(work, key) for key in keys]):
            try:
                key, result, usage, calls = future.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}"); continue
            if result is None:
                log(f"judge failed {key}"); continue
            g.append_jsonl(jp, dict(corpus=key[0], qtype=key[1], question_id=key[2], adaptive=METHOD,
                                    baseline=BASELINE, k_method=method[key]["k"], k_baseline=baseline[key]["k"],
                                    api_calls=calls, usage_prompt_tokens=usage["prompt_tokens"],
                                    usage_completion_tokens=usage["completion_tokens"], usage_cost=usage["cost"],
                                    model=g.base.JUDGE_MODEL, **result))
            n += 1
            if n % 10 == 0 or n == len(keys):
                log(f"judge {n}/{len(keys)} ({(time.time() - t0) / 60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error during judging")


def stage_summary() -> None:
    rng = np.random.default_rng(SEED)
    s = sample_table()
    aa = amap(OUT / f"answers_{METHOD}.jsonl")
    bb = amap(BASE / f"answers_{BASELINE}.jsonl")
    jp = OUT / f"judgments_{METHOD}_vs_{BASELINE}.jsonl"
    jj = {(r["corpus"], r["qtype"], str(r["question_id"])): r for r in g.read_jsonl(jp) if r.get("overall")}
    old = pd.read_csv(OLD_VS / "per_query.csv", dtype={"question_id": str})
    old = old[old.corpus == CORPUS].set_index(["corpus", "qtype", "question_id"])
    rows = []
    for r in s.itertuples():
        key = (r.corpus, r.qtype, r.question_id)
        j, a, b = jj.get(key, {}), aa.get(key, {}), bb.get(key, {})
        rows.append(dict(corpus=r.corpus, qtype=r.qtype, question_id=r.question_id, scope=r.scope,
                         K0_raw=r.K0, K0_size_norm=r.K_size_norm, K_surprise=b.get("k"),
                         tok_method=a.get("context_tokens"), tok_surprise=b.get("context_tokens"),
                         overall=j.get("overall"), score=g.SCORE.get(j.get("overall"), np.nan),
                         old_K0_score=(old.loc[key, "score_K0"] if key in old.index else np.nan)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_query.csv", index=False)
    groups = ([("pooled", d), ("local", d[d.scope == "local"]), ("global", d[d.scope == "global"])] +
              [(q, d[d.qtype == q]) for q in g.QTYPES])
    stats = []
    for name, x in groups:
        y = x[x.overall.notna()]
        wins, losses, ties = (int((y.overall == z).sum()) for z in ("adaptive", "baseline", "TIE"))
        mean, lo, hi = g.boot_ci(y.score, rng)
        paired = (y.score - y.old_K0_score).dropna().to_numpy(float)
        dm, dlo, dhi = g.boot_ci(paired, rng)
        stats.append(dict(group=name, n=len(y), wins=wins, losses=losses, ties=ties, win_rate=mean,
                          ci_lo=lo, ci_hi=hi, p_vs_half=g.boot_p(y.score, .5, rng), sign_p=g.sign_p(wins, losses),
                          mean_K_method=y.K0_size_norm.mean(), mean_K_surprise=y.K_surprise.mean(),
                          mean_tok_method=y.tok_method.mean(), mean_tok_surprise=y.tok_surprise.mean(),
                          old_K0_win_rate=y.old_K0_score.mean(), paired_gain=dm, gain_ci_lo=dlo, gain_ci_hi=dhi,
                          p_gain=g.boot_p(paired, 0, rng)))
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "summary_stats.csv", index=False)
    gen_rows = g.read_jsonl(OUT / f"answers_{METHOD}.jsonl")
    judge_rows = g.read_jsonl(jp)
    gen_cost = sum(float(x.get("usage_cost") or 0) for x in gen_rows if not x.get("reused_from"))
    judge_cost = sum(float(x.get("usage_cost") or 0) for x in judge_rows)
    lines = ["# Podcast pilot：语料规模归一化 K0 vs Surprise", "",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}（America/New_York）", "",
             "## 方法", "",
             "- 只使用 `residual_k3_workspace` 内的 GTE、rerank 缓存、Podcast 数据和已有 Surprise 答案。",
             "- `K_norm = ceil(ksup0 × 3037 / 1829)`，并截到 `[1,300]`；3037 是三个语料 chunk 数的中位数。",
             "- 检索/生成壳与主实验一致；Surprise 答案原样复用。judge v2 双向评判。", "",
             "## 结果", "",
             "| 组 | n | wr(K0-norm vs Surprise) [95% CI] | p vs .5 | 胜/负/平 | 原 K0 wr | 对原 K0 增益 [95% CI] | p增益 | K (方法/Surprise) | token (方法/Surprise) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in st.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {g.fp(r.p_vs_half)} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.old_K0_win_rate:.3f} | {r.paired_gain:+.3f} "
                     f"[{r.gain_ci_lo:+.3f}, {r.gain_ci_hi:+.3f}] | {g.fp(r.p_gain)} | "
                     f"{r.mean_K_method:.1f}/{r.mean_K_surprise:.1f} | {r.mean_tok_method:,.0f}/{r.mean_tok_surprise:,.0f} |")
    p = st.iloc[0]
    if p.ci_lo >= .5:
        decision = "归一化 K0 显著不弱于并倾向优于 Surprise；可以进入全量验证。"
    elif p.ci_hi >= .5 and p.paired_gain > 0:
        decision = "归一化 K0 与 Surprise 的差异不显著，且较原 K0 有提升；适合进入全量验证，但还不能宣称优于 Surprise。"
    else:
        decision = "归一化 K0 仍显著或明显弱于 Surprise；暂不建议直接跑全量，应先继续改方法。"
    lines += ["", "## Pilot 判定", "", f"- {decision}", "",
              "## 成本", "", f"- 新 K0 生成：${gen_cost:.3f}；双向评判：${judge_cost:.3f}；本 pilot 新增合计：${gen_cost + judge_cost:.3f}。", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"summary: wr={p.win_rate:.3f} [{p.ci_lo:.3f},{p.ci_hi:.3f}], p={g.fp(p.p_vs_half)}, "
        f"old={p.old_K0_win_rate:.3f}, gain={p.paired_gain:+.3f}; new cost=${gen_cost + judge_cost:.3f}")
    print(st.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "gen", "judge", "summary", "all"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT
    if args.stage in ("preflight", "all"):
        stage_preflight()
    if args.stage in ("gen", "all"):
        g.base.setup_client("openrouter")
        stage_gen(args.workers)
    if args.stage in ("judge", "all"):
        g.base.setup_client("openrouter")
        stage_judge(args.workers)
    if args.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
