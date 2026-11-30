#!/usr/bin/env python3
"""Full 360-query GTE comparison: common-component K0 vs Surprise.

Uses the original corpus chunks and shared GTE top-350 -> BGE rerank cache.
Exact old-K0 contexts and their judgments are reused; all other answers and
judgments are generated afresh.  Resume-safe and workspace-isolated.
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

FULL = WS / "results" / "gte_mainline" / "full_k0_vs_k3"
BASE = WS / "results" / "gte_mainline" / "baselines_gen"
OLD_JUDGE = WS / "results" / "gte_mainline" / "vs_surprise" / "judgments_K0_vs_surprise_top350.jsonl"
PILOT = WS / "results" / "corpus_geometry_temperature_pilot" / "per_query_budgets.csv"
OUT = WS / "results" / "gte_mainline" / "full_common_component_vs_surprise"
CACHE = WS / "caches" / "bge_m3_rerank_gte_top350.json"
SURPRISE = BASE / "answers_surprise_top350.jsonl"
OLD_K0 = FULL / "answers_K0.jsonl"
METHOD = "K0_common_component"
SEED = 20260927


def guard(path: Path) -> Path:
    p = path.resolve()
    if p != WS and WS not in p.parents:
        raise RuntimeError(f"path outside residual_k3_workspace: {p}")
    return p


for _p in (FULL, BASE, OLD_JUDGE, PILOT, OUT, CACHE, SURPRISE, OLD_K0):
    guard(_p)


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def amap(path: Path) -> dict:
    return {(r["corpus"], r["qtype"], str(r["question_id"])): r
            for r in g.read_jsonl(path) if r.get("answer")}


def sample() -> pd.DataFrame:
    x = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    if len(x) != 360:
        raise RuntimeError(f"expected 360 sampled queries, got {len(x)}")
    return x


def budgets() -> pd.DataFrame:
    p = pd.read_csv(PILOT)
    p = p[(p.corpus.isin(g.CORPORA)) & (p.method == "K0_common_amplitude")].copy()
    corpus_sizes = {c: len(pd.read_parquet(g.DATA / c / "text_units.parquet", columns=["text"]))
                    for c in g.CORPORA}
    rows = []
    for corpus in g.CORPORA:
        for qtype in g.QTYPES:
            qs = g.queries(corpus, qtype)
            x = p[(p.corpus == corpus) & (p.qtype == qtype)].sort_values("query_index")
            if len(qs) != 30 or len(x) != 30:
                raise RuntimeError(f"budget/query mismatch {corpus}/{qtype}: {len(x)}/{len(qs)}")
            for q, (_, r) in zip(qs, x.iterrows()):
                k_estimated = max(1, int(np.ceil(float(r.raw_support) * 3037 / corpus_sizes[corpus])))
                rows.append(dict(corpus=corpus, qtype=qtype, question_id=str(q["id"]), question=q["text"],
                                 temperature=float(r.temperature), raw_support=float(r.raw_support),
                                 K_estimated=k_estimated,
                                 K_common_component=min(k_estimated, g.TOP_POOL),
                                 evaluation_pool=g.TOP_POOL))
    b = pd.DataFrame(rows)
    if len(b) != 360:
        raise RuntimeError(f"expected 360 budgets, got {len(b)}")
    OUT.mkdir(parents=True, exist_ok=True)
    b.to_csv(OUT / "budgets.csv", index=False)
    return b


def records() -> list[dict]:
    b = budgets().set_index(["corpus", "qtype", "question_id"])
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    tu = {c: pd.read_parquet(g.DATA / c / "text_units.parquet") for c in g.CORPORA}
    out = []
    for c, t, q, qt, top in g.iter_pool(sample()):
        key = (c, t, q)
        r = b.loc[key]
        scores = np.asarray([cache[f"{c}|{t}|{q}|{int(i)}"] for i in top], float)
        rr = top[np.argsort(-scores)]
        k = max(1, min(int(r.K_common_component), g.TOP_POOL))
        sel = rr[:k]
        texts, ntok = tu[c].text.astype(str), tu[c].n_tokens.astype(int)
        out.append(dict(corpus=c, qtype=t, question_id=q, question=qt, method=METHOD, k=k,
                        temperature=float(r.temperature), chunk_rows=[int(i) for i in sel],
                        chunks=[texts.iloc[int(i)] for i in sel], context_tokens=int(ntok.iloc[sel].sum())))
    return out


def import_exact_reuse(recs: list[dict]) -> tuple[int, int]:
    want = {(r["corpus"], r["qtype"], r["question_id"]): r for r in recs}
    dest = OUT / f"answers_{METHOD}.jsonl"
    have = amap(dest)
    old = amap(OLD_K0)
    reused_keys = set()
    for key, r in want.items():
        if key in have:
            if have[key].get("reused_from"):
                reused_keys.add(key)
            continue
        if key in old and old[key].get("chunk_rows") == r["chunk_rows"]:
            x = dict(old[key])
            x.update(method=METHOD, side=METHOD, temperature=r["temperature"], reused_from="full_k0_vs_k3/answers_K0.jsonl")
            g.append_jsonl(dest, x)
            reused_keys.add(key)

    jp = OUT / f"judgments_{METHOD}_vs_surprise_top350.jsonl"
    done = {(r["corpus"], r["qtype"], str(r["question_id"])) for r in g.read_jsonl(jp) if r.get("overall")}
    oldj = {(r["corpus"], r["qtype"], str(r["question_id"])): r for r in g.read_jsonl(OLD_JUDGE) if r.get("overall")}
    nj = 0
    for key in reused_keys:
        if key not in done and key in oldj:
            x = dict(oldj[key])
            x.update(adaptive=METHOD, reused_from="vs_surprise/judgments_K0_vs_surprise_top350.jsonl")
            g.append_jsonl(jp, x)
            nj += 1
    return len(reused_keys), nj


def preflight() -> None:
    recs = records()
    na, nj = import_exact_reuse(recs)
    have = amap(OUT / f"answers_{METHOD}.jsonl")
    surprise = amap(SURPRISE)
    if len(surprise) != 360:
        raise RuntimeError(f"expected 360 Surprise answers, got {len(surprise)}")
    byc = pd.DataFrame(recs).groupby("corpus").agg(n=("k", "size"), mean_K=("k", "mean"),
                                                        mean_tokens=("context_tokens", "mean"))
    log(f"preflight: answers cached={len(have)}/360 (exact old-K0 reuse={na}); judgments newly reused={nj}; "
        f"Surprise cached={len(surprise)}/360; new generations={360-len(have)}")
    print(byc.round(1).to_string())


def stage_gen(workers: int) -> None:
    recs = records()
    import_exact_reuse(recs)
    have = amap(OUT / f"answers_{METHOD}.jsonl")
    todo = [r for r in recs if (r["corpus"], r["qtype"], r["question_id"]) not in have]
    log(f"gen: {len(have)}/360 cached; {len(todo)} paid generations, workers={workers}")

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
                log(f"gen failed {r['corpus']}/{r['qtype']}/{r['question_id']}")
                continue
            g.append_jsonl(OUT / f"answers_{METHOD}.jsonl", dict(
                corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"], method=METHOD,
                k=r["k"], temperature=r["temperature"], context_tokens=r["context_tokens"],
                chunk_rows=r["chunk_rows"], answer=ans, api_calls=calls,
                usage_prompt_tokens=usage["prompt_tokens"], usage_completion_tokens=usage["completion_tokens"],
                usage_cost=usage["cost"], model=g.base.GEN_MODEL))
            n += 1
            if n % 20 == 0 or n == len(todo):
                log(f"gen {n}/{len(todo)} ({(time.time()-t0)/60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error")


def stage_judge(workers: int) -> None:
    recs = records()
    import_exact_reuse(recs)
    aa, bb = amap(OUT / f"answers_{METHOD}.jsonl"), amap(SURPRISE)
    jp = OUT / f"judgments_{METHOD}_vs_surprise_top350.jsonl"
    done = {(r["corpus"], r["qtype"], str(r["question_id"])) for r in g.read_jsonl(jp) if r.get("overall")}
    qtext = {(r["corpus"], r["qtype"], r["question_id"]): r["question"] for r in recs}
    keys = [k for k in qtext if k in aa and k in bb and k not in done]
    log(f"judge: {len(done)}/360 cached; {len(keys)} pairs x2 calls, workers={workers}")

    def one(q, a, b):
        prompt = g.base.JUDGE_PROMPT.format(question=q, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000])
        return g.call_api(prompt, "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

    def work(key):
        f, uf, nf = one(qtext[key], aa[key]["answer"], bb[key]["answer"])
        if f is None:
            return key, None, None, nf
        r, ur, nr = one(qtext[key], bb[key]["answer"], aa[key]["answer"])
        usage = {x: uf[x] + ur[x] for x in uf}
        if r is None:
            return key, None, usage, nf + nr
        return key, dict(fwd=f[0], rev=r[0], raw_fwd=f[1], raw_rev=r[1],
                         **g.base.resolve_pair(f[0], r[0])), usage, nf + nr

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, key) for key in keys]):
            try:
                key, result, usage, calls = fu.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}")
                continue
            if result is None:
                log(f"judge failed {key}")
                continue
            g.append_jsonl(jp, dict(corpus=key[0], qtype=key[1], question_id=key[2], adaptive=METHOD,
                                    baseline="surprise_top350", k_method=aa[key]["k"], k_baseline=bb[key]["k"],
                                    api_calls=calls, usage_prompt_tokens=usage["prompt_tokens"],
                                    usage_completion_tokens=usage["completion_tokens"], usage_cost=usage["cost"],
                                    model=g.base.JUDGE_MODEL, **result))
            n += 1
            if n % 20 == 0 or n == len(keys):
                log(f"judge {n}/{len(keys)} ({(time.time()-t0)/60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error")


def stage_summary() -> None:
    rng = np.random.default_rng(SEED)
    b = budgets()
    aa, bb = amap(OUT / f"answers_{METHOD}.jsonl"), amap(SURPRISE)
    jp = OUT / f"judgments_{METHOD}_vs_surprise_top350.jsonl"
    jj = {(r["corpus"], r["qtype"], str(r["question_id"])): r for r in g.read_jsonl(jp) if r.get("overall")}
    rows = []
    for r in b.itertuples():
        key = (r.corpus, r.qtype, r.question_id)
        a, z, j = aa.get(key, {}), bb.get(key, {}), jj.get(key, {})
        rows.append(dict(corpus=r.corpus, qtype=r.qtype, scope="local" if "local" in r.qtype else "global",
                         question_id=r.question_id, question=r.question, temperature=r.temperature,
                         K_method=r.K_common_component, K_surprise=z.get("k"), tok_method=a.get("context_tokens"),
                         tok_surprise=z.get("context_tokens"), overall=j.get("overall"),
                         score=g.SCORE.get(j.get("overall"), np.nan), answer_reused=bool(a.get("reused_from")),
                         judgment_reused=bool(j.get("reused_from"))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_query.csv", index=False)
    groups = [("pooled", d)] + [(c, d[d.corpus == c]) for c in g.CORPORA] + \
             [(s, d[d.scope == s]) for s in ("local", "global")] + \
             [(f"{c}/{s}", d[(d.corpus == c) & (d.scope == s)]) for c in g.CORPORA for s in ("local", "global")]
    stats = []
    for name, x in groups:
        y = x[x.overall.notna()]
        w, loss, tie = (int((y.overall == v).sum()) for v in ("adaptive", "baseline", "TIE"))
        m, lo, hi = g.boot_ci(y.score, rng)
        stats.append(dict(group=name, n=len(y), wins=w, losses=loss, ties=tie, win_rate=m,
                          ci_lo=lo, ci_hi=hi, p_vs_half=g.boot_p(y.score, .5, rng), sign_p=g.sign_p(w, loss),
                          mean_K_method=y.K_method.mean(), mean_K_surprise=y.K_surprise.mean(),
                          mean_tok_method=y.tok_method.mean(), mean_tok_surprise=y.tok_surprise.mean()))
    st = pd.DataFrame(stats)
    st.to_csv(OUT / "summary_stats.csv", index=False)

    # Paired change relative to the original K0-vs-Surprise judgments.  This is
    # a comparison of two independently judged answer pairs on identical
    # questions, so report it as diagnostic evidence rather than a direct
    # head-to-head common-component-vs-old-K0 judgment.
    old_score = {(r["corpus"], r["qtype"], str(r["question_id"])): g.SCORE[r["overall"]]
                 for r in g.read_jsonl(OLD_JUDGE) if r.get("overall") in g.SCORE}
    paired = d.copy()
    paired["old_K0_score"] = [old_score.get((r.corpus, r.qtype, r.question_id), np.nan)
                              for r in paired.itertuples()]
    paired["delta_vs_old_K0"] = paired.score - paired.old_K0_score
    imp_rows = []
    imp_rng = np.random.default_rng(SEED)
    imp_groups = [("pooled", paired)] + [(c, paired[paired.corpus == c]) for c in g.CORPORA] + \
                 [(s, paired[paired.scope == s]) for s in ("local", "global")]
    for name, x in imp_groups:
        z = x.delta_vs_old_K0.dropna().to_numpy(float)
        boots = z[imp_rng.integers(0, len(z), size=(10000, len(z)))].mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        p0 = min(1.0, 2 * min(float((boots <= 0).mean()), float((boots >= 0).mean())))
        imp_rows.append(dict(group=name, n=len(z), old_K0_win_rate=x.old_K0_score.mean(),
                             common_component_win_rate=x.score.mean(), paired_delta=z.mean(),
                             ci_lo=lo, ci_hi=hi, p_boot=p0))
    improvement = pd.DataFrame(imp_rows)
    improvement.to_csv(OUT / "improvement_vs_old_K0.csv", index=False)
    new_gen = [r for r in g.read_jsonl(OUT / f"answers_{METHOD}.jsonl") if not r.get("reused_from")]
    new_jud = [r for r in g.read_jsonl(jp) if not r.get("reused_from")]
    gcost = sum(float(r.get("usage_cost") or 0) for r in new_gen)
    jcost = sum(float(r.get("usage_cost") or 0) for r in new_jud)
    lines = ["# GTE full 360: common-component K0 vs Surprise", "",
             "Original corpus splits/passages unchanged. Corpus temperature is computed once from between-document GTE cosine.", "",
             "| group | n | win rate [95% CI] | p vs .5 | W/L/T | K (method/Surprise) | tokens (method/Surprise) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in st.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {g.fp(r.p_vs_half)} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.mean_K_method:.1f}/{r.mean_K_surprise:.1f} | "
                     f"{r.mean_tok_method:,.0f}/{r.mean_tok_surprise:,.0f} |")
    lines += ["", "## Paired diagnostic change from old K0 (both measured against Surprise)", "",
              "| group | n | old K0 WR | common-component WR | paired delta [95% CI] | p |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in improvement.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.old_K0_win_rate:.3f} | {r.common_component_win_rate:.3f} | "
                     f"{r.paired_delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {g.fp(r.p_boot)} |")
    lines += ["", "This paired delta compares separate judgments against the same Surprise answers; it is not a direct head-to-head judgment.",
              "", f"Exact reuse: answers {int(d.answer_reused.sum())}; judgments {int(d.judgment_reused.sum())}.",
              f"New API cost: generation ${gcost:.3f}; judging ${jcost:.3f}; total ${gcost+jcost:.3f}.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    p = st.iloc[0]
    log(f"summary: wr={p.win_rate:.3f} [{p.ci_lo:.3f},{p.ci_hi:.3f}], p={g.fp(p.p_vs_half)}, "
        f"new cost=${gcost+jcost:.3f}")
    print(st.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "gen", "judge", "summary", "all"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT
    g.base.LOG_PATH = OUT / "run_log.txt"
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
