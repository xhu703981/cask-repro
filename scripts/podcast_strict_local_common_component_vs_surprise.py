#!/usr/bin/env python3
"""Compare common-component calibrated K0 with Surprise on strict-local Podcast.

Reuses the existing strict-local GTE query embeddings, BGE rerank cache, and
Surprise answers.  It never re-splits the corpus and only pays for the new
common-component answers and paired judging.
"""
from __future__ import annotations

import argparse
import json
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
    raise RuntimeError(f"workspace guard failed: {WS} / {g.WS}")

OLD = WS / "results" / "gte_mainline" / "podcast_strict_local_k0norm_vs_surprise"
PILOT = WS / "results" / "corpus_geometry_temperature_pilot" / "per_query_budgets.csv"
OUT = WS / "results" / "gte_mainline" / "podcast_strict_local_common_component_vs_surprise"
QDIR = WS / "benchmarkqed" / "podcast" / "autoq_full_filtered" / "queries"
DATA = WS / "data" / "podcast" / "text_units.parquet"
CACHE = OLD / "bge_m3_rerank_gte_top350.json"
SURPRISE_ANS = OLD / "answers_surprise_top350.jsonl"
METHOD = "K0_common_component"
QTYPES = ["data_local", "activity_local"]
SEED = 20260927


def guard(path: Path) -> Path:
    p = path.resolve()
    if p != WS and WS not in p.parents:
        raise RuntimeError(f"path outside residual_k3_workspace: {p}")
    return p


for _p in (OLD, PILOT, OUT, QDIR, DATA, CACHE, SURPRISE_ANS):
    guard(_p)


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def questions(qtype: str) -> list[dict]:
    return json.loads((QDIR / f"{qtype}.json").read_text(encoding="utf-8"))


def amap(path: Path) -> dict:
    return {(r["qtype"], str(r["question_id"])): r for r in g.read_jsonl(path) if r.get("answer")}


def budgets() -> pd.DataFrame:
    p = pd.read_csv(PILOT)
    p = p[(p.corpus == "podcast_strict") & (p.method == "K0_common_amplitude")].copy()
    if len(p) != 60:
        raise RuntimeError(f"expected 60 common-component budgets, got {len(p)}")
    rows = []
    for qtype in QTYPES:
        qs = questions(qtype)
        x = p[p.qtype == qtype].sort_values("query_index")
        if len(qs) != 30 or len(x) != 30:
            raise RuntimeError(f"query mismatch for {qtype}: {len(qs)} / {len(x)}")
        for q, (_, r) in zip(qs, x.iterrows()):
            rows.append(dict(qtype=qtype, question_id=str(q["id"]), question=q["text"],
                             temperature=float(r.temperature), raw_support=float(r.raw_support),
                             K_common_component=int(r.K)))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "budgets.csv", index=False)
    return out


def records() -> list[dict]:
    b = budgets()
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    old_b = pd.read_csv(OLD / "budgets.csv", dtype={"question_id": str})
    old_k = {(r.qtype, r.question_id): int(r.K_surprise) for r in old_b.itertuples()}
    tu = pd.read_parquet(DATA)
    texts, ntok = tu.text.astype(str), tu.n_tokens.astype(int)
    out = []
    for r in b.itertuples():
        prefix = f"podcast|{r.qtype}|{r.question_id}|"
        pairs = [(int(key.rsplit("|", 1)[1]), float(val)) for key, val in cache.items() if key.startswith(prefix)]
        if len(pairs) != g.TOP_POOL:
            raise RuntimeError(f"expected {g.TOP_POOL} reranked candidates for {r.qtype}/{r.question_id}, got {len(pairs)}")
        rr = np.asarray([i for i, _ in sorted(pairs, key=lambda z: -z[1])], dtype=int)
        sel = rr[: int(r.K_common_component)]
        out.append(dict(qtype=r.qtype, question_id=r.question_id, question=r.question,
                        method=METHOD, k=int(r.K_common_component), temperature=float(r.temperature),
                        chunk_rows=[int(i) for i in sel], chunks=[texts.iloc[int(i)] for i in sel],
                        context_tokens=int(ntok.iloc[sel].sum()), K_surprise=old_k[(r.qtype, r.question_id)]))
    return out


def preflight() -> None:
    recs = records()
    have = amap(OUT / f"answers_{METHOD}.jsonl")
    surprise = amap(SURPRISE_ANS)
    if len(surprise) != 60:
        raise RuntimeError(f"expected 60 cached Surprise answers, got {len(surprise)}")
    log(f"preflight: method={METHOD}, T={np.mean([r['temperature'] for r in recs]):.4f}, "
        f"n={len(recs)}, cached new answers={len(have)}, cached Surprise={len(surprise)}, "
        f"mean K={np.mean([r['k'] for r in recs]):.1f}, "
        f"mean tokens={np.mean([r['context_tokens'] for r in recs]):,.0f}, "
        f"total context tokens={sum(r['context_tokens'] for r in recs):,.0f}")


def stage_gen(workers: int) -> None:
    recs = records()
    have = amap(OUT / f"answers_{METHOD}.jsonl")
    todo = [r for r in recs if (r["qtype"], r["question_id"]) not in have]
    log(f"gen: {len(have)}/60 cached; {len(todo)} paid generations, workers={workers}")

    def work(r):
        context = "\n\n---\n\n".join(r["chunks"])[:g.base.MAX_CONTEXT_CHARS]
        ans, usage, calls = g.call_api(g.base.GEN_PROMPT.format(context=context, question=r["question"]),
                                       "gen", lambda s: s or None)
        return r, ans, usage, calls

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, r) for r in todo]):
            try:
                r, ans, usage, calls = fu.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}")
                continue
            if not ans:
                log(f"gen failed {r['qtype']}/{r['question_id']}")
                continue
            g.append_jsonl(OUT / f"answers_{METHOD}.jsonl", dict(
                corpus="podcast", qtype=r["qtype"], question_id=r["question_id"], method=METHOD,
                k=r["k"], temperature=r["temperature"], context_tokens=r["context_tokens"],
                chunk_rows=r["chunk_rows"], answer=ans, api_calls=calls,
                usage_prompt_tokens=usage["prompt_tokens"], usage_completion_tokens=usage["completion_tokens"],
                usage_cost=usage["cost"], model=g.base.GEN_MODEL))
            n += 1
            if n % 10 == 0 or n == len(todo):
                log(f"gen {n}/{len(todo)} ({(time.time()-t0)/60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error")


def stage_judge(workers: int) -> None:
    aa = amap(OUT / f"answers_{METHOD}.jsonl")
    bb = amap(SURPRISE_ANS)
    jp = OUT / f"judgments_{METHOD}_vs_surprise_top350.jsonl"
    done = {(r["qtype"], str(r["question_id"])) for r in g.read_jsonl(jp) if r.get("overall")}
    qtext = {(t, str(q["id"])): q["text"] for t in QTYPES for q in questions(t)}
    keys = [k for k in qtext if k in aa and k in bb and k not in done]
    log(f"judge: {len(done)}/60 cached; {len(keys)} pairs x2 calls, workers={workers}")

    def one(q, a, b):
        prompt = g.base.JUDGE_PROMPT.format(question=q, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000])
        return g.call_api(prompt, "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

    def work(k):
        f, uf, nf = one(qtext[k], aa[k]["answer"], bb[k]["answer"])
        if f is None:
            return k, None, None, nf
        r, ur, nr = one(qtext[k], bb[k]["answer"], aa[k]["answer"])
        usage = {x: uf[x] + ur[x] for x in uf}
        if r is None:
            return k, None, usage, nf + nr
        return k, dict(fwd=f[0], rev=r[0], raw_fwd=f[1], raw_rev=r[1], **g.base.resolve_pair(f[0], r[0])), usage, nf + nr

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, k) for k in keys]):
            try:
                k, result, usage, calls = fu.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}")
                continue
            if result is None:
                log(f"judge failed {k}")
                continue
            g.append_jsonl(jp, dict(corpus="podcast", qtype=k[0], question_id=k[1], adaptive=METHOD,
                                    baseline="surprise_top350", k_method=aa[k]["k"], k_baseline=bb[k]["k"],
                                    api_calls=calls, usage_prompt_tokens=usage["prompt_tokens"],
                                    usage_completion_tokens=usage["completion_tokens"], usage_cost=usage["cost"],
                                    model=g.base.JUDGE_MODEL, **result))
            n += 1
            if n % 10 == 0 or n == len(keys):
                log(f"judge {n}/{len(keys)} ({(time.time()-t0)/60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error")


def stage_summary() -> None:
    rng = np.random.default_rng(SEED)
    b = budgets()
    aa, bb = amap(OUT / f"answers_{METHOD}.jsonl"), amap(SURPRISE_ANS)
    jp = OUT / f"judgments_{METHOD}_vs_surprise_top350.jsonl"
    jj = {(r["qtype"], str(r["question_id"])): r for r in g.read_jsonl(jp) if r.get("overall")}
    old_b = pd.read_csv(OLD / "budgets.csv", dtype={"question_id": str})
    sk = {(r.qtype, r.question_id): int(r.K_surprise) for r in old_b.itertuples()}
    rows = []
    for r in b.itertuples():
        key = (r.qtype, r.question_id)
        a, z, j = aa.get(key, {}), bb.get(key, {}), jj.get(key, {})
        rows.append(dict(qtype=r.qtype, question_id=r.question_id, question=r.question,
                         temperature=r.temperature, K_method=r.K_common_component, K_surprise=sk[key],
                         tok_method=a.get("context_tokens"), tok_surprise=z.get("context_tokens"),
                         overall=j.get("overall"), score=g.SCORE.get(j.get("overall"), np.nan)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_query.csv", index=False)
    stats = []
    for name, x in [("pooled", d)] + [(t, d[d.qtype == t]) for t in QTYPES]:
        y = x[x.overall.notna()]
        w, loss, tie = (int((y.overall == v).sum()) for v in ("adaptive", "baseline", "TIE"))
        m, lo, hi = g.boot_ci(y.score, rng)
        stats.append(dict(group=name, n=len(y), wins=w, losses=loss, ties=tie, win_rate=m,
                          ci_lo=lo, ci_hi=hi, p_vs_half=g.boot_p(y.score, .5, rng), sign_p=g.sign_p(w, loss),
                          mean_K_method=y.K_method.mean(), mean_K_surprise=y.K_surprise.mean(),
                          mean_tok_method=y.tok_method.mean(), mean_tok_surprise=y.tok_surprise.mean()))
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "summary_stats.csv", index=False)
    gen = g.read_jsonl(OUT / f"answers_{METHOD}.jsonl")
    jud = g.read_jsonl(jp)
    gcost = sum(float(r.get("usage_cost") or 0) for r in gen)
    jcost = sum(float(r.get("usage_cost") or 0) for r in jud)
    lines = ["# Podcast strict-local: common-component K0 vs Surprise", "",
             "60 strict-local questions; original Podcast split and passages unchanged. "
             "Corpus temperature is derived from between-document GTE cosine (T=1.2802).", "",
             "| group | n | win rate [95% CI] | p vs .5 | W/L/T | K (method/Surprise) | tokens (method/Surprise) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in st.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {g.fp(r.p_vs_half)} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.mean_K_method:.1f}/{r.mean_K_surprise:.1f} | "
                     f"{r.mean_tok_method:,.0f}/{r.mean_tok_surprise:,.0f} |")
    lines += ["", f"New API cost: generation ${gcost:.3f}; judging ${jcost:.3f}; total ${gcost+jcost:.3f}.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    p = st.iloc[0]
    log(f"summary: wr={p.win_rate:.3f} [{p.ci_lo:.3f},{p.ci_hi:.3f}], p={g.fp(p.p_vs_half)}, cost=${gcost+jcost:.3f}")
    print(st.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "gen", "judge", "summary", "all"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT
    if a.stage in ("preflight", "all"):
        preflight()
    if a.stage in ("gen", "all"):
        g.base.setup_client("openrouter")
        stage_gen(a.workers)
    if a.stage in ("judge", "all"):
        g.base.setup_client("openrouter")
        stage_judge(a.workers)
    if a.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
