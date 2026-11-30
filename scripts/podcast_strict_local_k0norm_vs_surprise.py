#!/usr/bin/env python3
"""GTE pilot on the 60 strict-local Podcast AutoQ questions.

Compares corpus-size-normalized K0 with Surprise@top350.  The original Podcast
600/100 corpus split is used unchanged.  All data, caches, and outputs are
isolated under residual_k3_workspace.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_swap_k_selection as es  # noqa: E402
import gte_k0_vs_k3_aq as g  # noqa: E402
from surprise_adapter import surprise_k_from_sorted_scores  # noqa: E402

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace" or g.WS.resolve() != WS:
    raise RuntimeError(f"workspace guard failed: {WS} / {g.WS}")

PACK = WS / "benchmarkqed" / "podcast" / "autoq_full_filtered"
QDIR = PACK / "queries"
OUT = WS / "results" / "gte_mainline" / "podcast_strict_local_k0norm_vs_surprise"
EMB = OUT / "query_embeddings"
CACHE = OUT / "bge_m3_rerank_gte_top350.json"
OLD_CACHE = WS / "results" / "podcast_autoq_full_filtered" / "bge_m3_cache.json"
DOC_EMB = WS / "embeddings_gte-large-en-v1.5" / "podcast_doc_emb.npy"
DATA = WS / "data" / "podcast" / "text_units.parquet"
QTYPES = ["data_local", "activity_local"]
METHODS = ["K0_size_norm", "surprise_top350"]
N_REF, N_CORPUS = 3037, 1829
SEED = 20260927


def guard(path: Path) -> Path:
    p = path.resolve()
    if p != WS and WS not in p.parents:
        raise RuntimeError(f"path outside residual_k3_workspace: {p}")
    return p


for _p in (PACK, QDIR, OUT, EMB, CACHE, OLD_CACHE, DOC_EMB, DATA):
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


def support(scores: np.ndarray) -> float:
    sd = float(np.std(scores))
    return float(np.exp((scores - scores.max()) / sd).sum()) if sd > 1e-10 else 1.0


def stage_embed(batch: int = 32) -> None:
    EMB.mkdir(parents=True, exist_ok=True)
    missing = [t for t in QTYPES if not (EMB / f"{t}.npy").exists()]
    if not missing:
        log("embed: both strict-local GTE query caches exist")
        return
    import torch
    es.set_low_priority()
    model, dev = es.load_model("gte-large-en-v1.5")
    check = es.check_model(model)
    log(f"embed: GTE on {dev}; model-card check={check}")
    for t in missing:
        qs = questions(t)
        with torch.inference_mode():
            arr = model.encode([q["text"] for q in qs], batch_size=batch,
                               normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        np.save(EMB / f"{t}.npy", arr)
        log(f"embed: {t} {arr.shape}")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()


def pools_and_budgets() -> tuple[list[dict], pd.DataFrame]:
    D = g.norm(np.load(DOC_EMB))
    budget_path = OUT / "budgets.csv"
    cached = None
    if budget_path.exists():
        x = pd.read_csv(budget_path, dtype={"question_id": str})
        if len(x) == 60 and set(x.qtype) == set(QTYPES):
            cached = x.set_index(["qtype", "question_id"])
    pools, rows = [], []
    for t in QTYPES:
        Q = g.norm(np.load(EMB / f"{t}.npy"))
        qs = questions(t)
        if len(Q) != len(qs) or len(qs) != 30:
            raise RuntimeError(f"query cache mismatch for {t}: {len(Q)} / {len(qs)}")
        for q, qe in zip(qs, Q):
            scores = D @ qe
            top = np.argsort(-scores)[:g.TOP_POOL]
            qid = str(q["id"])
            if cached is not None and (t, qid) in cached.index:
                rows.append(cached.loc[(t, qid)].to_dict() | {"qtype": t, "question_id": qid})
            else:
                ksup0 = support(scores)
                k0n = int(np.clip(math.ceil(ksup0 * N_REF / N_CORPUS), 1, g.TOP_POOL))
                smeta = surprise_k_from_sorted_scores(scores[top].tolist())
                rows.append(dict(corpus="podcast", qtype=t, scope="local", question_id=qid,
                                 question=q["text"], ksup0=ksup0, K0_raw=math.ceil(ksup0),
                                 K0_size_norm=k0n, K_surprise=int(smeta["K"]),
                                 surprise_raw_topn=smeta["raw_topn"]))
            pools.append(dict(qtype=t, question_id=qid, question=q["text"], top=top))
    d = pd.DataFrame(rows)
    d.to_csv(budget_path, index=False)
    return pools, d


def stage_k() -> None:
    pools, d = pools_and_budgets()
    log(f"K: n={len(d)}; K0 raw={d.K0_raw.mean():.1f}, K0 normalized={d.K0_size_norm.mean():.1f}, "
        f"Surprise={d.K_surprise.mean():.1f}; ranges norm={d.K0_size_norm.min()}-{d.K0_size_norm.max()}, "
        f"Surprise={d.K_surprise.min()}-{d.K_surprise.max()}; pools={len(pools)}")


def atomic_cache(obj: dict) -> None:
    tmp = CACHE.with_suffix(CACHE.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(CACHE)


def stage_rerank() -> None:
    pools, _ = pools_and_budgets()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    old = json.loads(OLD_CACHE.read_text(encoding="utf-8")) if OLD_CACHE.exists() else {}
    reused = 0
    for p in pools:
        for i in p["top"]:
            key = f"podcast|{p['qtype']}|{p['question_id']}|{int(i)}"
            oldkey = f"podcast_autoq_full_filtered|{p['qtype']}|{p['question_id']}|{int(i)}"
            if key not in cache and oldkey in old:
                cache[key] = float(old[oldkey]); reused += 1
    atomic_cache(cache)
    need = []
    for p in pools:
        miss = [int(i) for i in p["top"] if f"podcast|{p['qtype']}|{p['question_id']}|{int(i)}" not in cache]
        if miss:
            need.append((p, miss))
    log(f"rerank: cache={len(cache)}, reused from strict-local BGE-pool cache={reused}; "
        f"new pairs={sum(len(x[1]) for x in need)} across {len(need)} queries")
    if not need:
        return
    import torch
    from sentence_transformers import CrossEncoder
    g.set_low_priority()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.7)
    model = CrossEncoder(g.RERANK_MODEL, device=dev)
    texts = pd.read_parquet(DATA)["text"].astype(str).tolist()
    log(f"rerank: {g.RERANK_MODEL} on {dev}, batch={g.RERANK_BATCH}")
    t0 = time.time()
    for j, (p, miss) in enumerate(need, 1):
        with torch.inference_mode():
            pred = np.asarray(model.predict([[p["question"], texts[i]] for i in miss],
                                            batch_size=g.RERANK_BATCH, show_progress_bar=False), float).reshape(-1)
        for i, score in zip(miss, pred):
            cache[f"podcast|{p['qtype']}|{p['question_id']}|{i}"] = float(score)
        atomic_cache(cache)
        if j % 5 == 0 or j == len(need):
            log(f"rerank {j}/{len(need)} cache={len(cache)} ({(time.time()-t0)/60:.1f} min)")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()


def records() -> list[dict]:
    pools, d = pools_and_budgets()
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    km = {(r.qtype, r.question_id): (int(r.K0_size_norm), int(r.K_surprise)) for r in d.itertuples()}
    tu = pd.read_parquet(DATA)
    texts, ntok = tu.text.astype(str), tu.n_tokens.astype(int)
    out = []
    for p in pools:
        keys = [f"podcast|{p['qtype']}|{p['question_id']}|{int(i)}" for i in p["top"]]
        if any(x not in cache for x in keys):
            raise RuntimeError(f"rerank cache incomplete for {p['qtype']}/{p['question_id']}")
        rr = p["top"][np.argsort(-np.asarray([cache[x] for x in keys]))]
        for method, kk in zip(METHODS, km[(p["qtype"], p["question_id"])]):
            sel = rr[:kk]
            out.append(dict(qtype=p["qtype"], question_id=p["question_id"], question=p["question"],
                            method=method, k=kk, chunk_rows=[int(i) for i in sel],
                            chunks=[texts.iloc[int(i)] for i in sel], context_tokens=int(ntok.iloc[sel].sum())))
    return out


def stage_preflight() -> None:
    recs = records()
    for m in METHODS:
        x = [r for r in recs if r["method"] == m]
        have = amap(OUT / f"answers_{m}.jsonl")
        log(f"preflight {m}: n={len(x)}, cached={len(have)}, mean K={np.mean([r['k'] for r in x]):.1f}, "
            f"mean tokens={np.mean([r['context_tokens'] for r in x]):,.0f}, total tokens={sum(r['context_tokens'] for r in x):,.0f}")


def stage_gen(workers: int) -> None:
    recs = records()
    todo = []
    for m in METHODS:
        have = amap(OUT / f"answers_{m}.jsonl")
        todo.extend(r for r in recs if r["method"] == m and (r["qtype"], r["question_id"]) not in have)
    log(f"gen: {len(recs)-len(todo)}/{len(recs)} cached; {len(todo)} paid generations, workers={workers}")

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
                log(f"FATAL {e}"); continue
            if not ans:
                log(f"gen failed {r['method']} {r['qtype']}/{r['question_id']}"); continue
            g.append_jsonl(OUT / f"answers_{r['method']}.jsonl", dict(
                corpus="podcast", qtype=r["qtype"], question_id=r["question_id"], method=r["method"],
                k=r["k"], context_tokens=r["context_tokens"], chunk_rows=r["chunk_rows"], answer=ans,
                api_calls=calls, usage_prompt_tokens=usage["prompt_tokens"],
                usage_completion_tokens=usage["completion_tokens"], usage_cost=usage["cost"], model=g.base.GEN_MODEL))
            n += 1
            if n % 10 == 0 or n == len(todo):
                log(f"gen {n}/{len(todo)} ({(time.time()-t0)/60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error")


def stage_judge(workers: int) -> None:
    aa = amap(OUT / "answers_K0_size_norm.jsonl")
    bb = amap(OUT / "answers_surprise_top350.jsonl")
    jp = OUT / "judgments_K0_size_norm_vs_surprise_top350.jsonl"
    done = {(r["qtype"], str(r["question_id"])) for r in g.read_jsonl(jp) if r.get("overall")}
    qtext = {(t, str(q["id"])): q["text"] for t in QTYPES for q in questions(t)}
    keys = [k for k in qtext if k in aa and k in bb and k not in done]
    log(f"judge: {len(done)}/60 cached; {len(keys)} pairs x2 calls, workers={workers}")

    def one(q, a, b):
        prompt = g.base.JUDGE_PROMPT.format(question=q, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000])
        return g.call_api(prompt, "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

    def work(k):
        f, uf, nf = one(qtext[k], aa[k]["answer"], bb[k]["answer"])
        if f is None: return k, None, None, nf
        r, ur, nr = one(qtext[k], bb[k]["answer"], aa[k]["answer"])
        usage = {x: uf[x] + ur[x] for x in uf}
        if r is None: return k, None, usage, nf + nr
        return k, dict(fwd=f[0], rev=r[0], raw_fwd=f[1], raw_rev=r[1],
                       **g.base.resolve_pair(f[0], r[0])), usage, nf + nr

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, k) for k in keys]):
            try:
                k, result, usage, calls = fu.result()
            except g.FatalAPIError as e:
                log(f"FATAL {e}"); continue
            if result is None:
                log(f"judge failed {k}"); continue
            g.append_jsonl(jp, dict(corpus="podcast", qtype=k[0], question_id=k[1], adaptive="K0_size_norm",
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
    b = pd.read_csv(OUT / "budgets.csv", dtype={"question_id": str})
    aa, bb = amap(OUT / "answers_K0_size_norm.jsonl"), amap(OUT / "answers_surprise_top350.jsonl")
    jj = {(r["qtype"], str(r["question_id"])): r for r in g.read_jsonl(
        OUT / "judgments_K0_size_norm_vs_surprise_top350.jsonl") if r.get("overall")}
    rows = []
    for r in b.itertuples():
        k = (r.qtype, r.question_id); a, z, j = aa.get(k, {}), bb.get(k, {}), jj.get(k, {})
        rows.append(dict(qtype=r.qtype, question_id=r.question_id, question=r.question,
                         K_method=r.K0_size_norm, K_surprise=r.K_surprise,
                         tok_method=a.get("context_tokens"), tok_surprise=z.get("context_tokens"),
                         overall=j.get("overall"), score=g.SCORE.get(j.get("overall"), np.nan)))
    d = pd.DataFrame(rows); d.to_csv(OUT / "per_query.csv", index=False)
    groups = [("pooled", d)] + [(t, d[d.qtype == t]) for t in QTYPES]
    stats = []
    for name, x in groups:
        y = x[x.overall.notna()]
        w, l, ti = (int((y.overall == v).sum()) for v in ("adaptive", "baseline", "TIE"))
        m, lo, hi = g.boot_ci(y.score, rng)
        stats.append(dict(group=name, n=len(y), wins=w, losses=l, ties=ti, win_rate=m, ci_lo=lo, ci_hi=hi,
                          p_vs_half=g.boot_p(y.score, .5, rng), sign_p=g.sign_p(w, l),
                          mean_K_method=y.K_method.mean(), mean_K_surprise=y.K_surprise.mean(),
                          mean_tok_method=y.tok_method.mean(), mean_tok_surprise=y.tok_surprise.mean()))
    st = pd.DataFrame(stats); st.to_csv(OUT / "summary_stats.csv", index=False)
    gen = [r for m in METHODS for r in g.read_jsonl(OUT / f"answers_{m}.jsonl")]
    jud = g.read_jsonl(OUT / "judgments_K0_size_norm_vs_surprise_top350.jsonl")
    gcost = sum(float(r.get("usage_cost") or 0) for r in gen); jcost = sum(float(r.get("usage_cost") or 0) for r in jud)
    lines = ["# Podcast strict-local：size-normalized K0 vs Surprise", "",
             "查询：`autoq_full_filtered` 的 60 道严格 local；原始 Podcast 600/100 split 完全不变。", "",
             "| 组 | n | wr(K0-norm vs Surprise) [95% CI] | p vs .5 | W/L/T | K (方法/Surprise) | token (方法/Surprise) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in st.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {g.fp(r.p_vs_half)} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.mean_K_method:.1f}/{r.mean_K_surprise:.1f} | "
                     f"{r.mean_tok_method:,.0f}/{r.mean_tok_surprise:,.0f} |")
    lines += ["", f"新增 API 成本：生成 ${gcost:.3f}；评判 ${jcost:.3f}；合计 ${gcost+jcost:.3f}。", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    p = st.iloc[0]
    log(f"summary: wr={p.win_rate:.3f} [{p.ci_lo:.3f},{p.ci_hi:.3f}], p={g.fp(p.p_vs_half)}, cost=${gcost+jcost:.3f}")
    print(st.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["embed", "k", "rerank", "preflight", "gen", "judge", "summary", "offline", "all"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); g.OUT = OUT
    if a.stage in ("embed", "offline", "all"): stage_embed()
    if a.stage in ("k", "offline", "all"): stage_k()
    if a.stage in ("rerank", "offline", "all"): stage_rerank()
    if a.stage in ("preflight", "offline", "all"): stage_preflight()
    if a.stage in ("gen", "all"):
        g.base.setup_client("openrouter"); stage_gen(a.workers)
    if a.stage in ("judge", "all"):
        g.base.setup_client("openrouter"); stage_judge(a.workers)
    if a.stage in ("summary", "all"): stage_summary()


if __name__ == "__main__":
    main()
