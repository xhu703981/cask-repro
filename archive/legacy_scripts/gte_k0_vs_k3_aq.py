#!/usr/bin/env python3
"""gte mainline: K3 (residual-k3) vs K0 (no removal) answer-quality comparison.

AQ shell (identical to mainline run_aq_k0_vs_k3.py / run_aq_k_ablation.py, only the dense
retriever changes bge-large-en-v1.5 -> gte-large-en-v1.5):
  gte dense top-350 (full-corpus cosine) -> BAAI/bge-reranker-v2-m3 CrossEncoder (fp32,
  default max_length = 8192, batch 4) -> top-K, K from
  results/embedding_swap_gte-large-en-v1.5/per_query_residual_k3_k0.csv (columns K3 / K0).
  GEN_PROMPT / JUDGE_PROMPT (v2) / parse_judge / resolve_pair / MAX_CONTEXT_CHARS are imported
  unchanged from run_aq_k_ablation.py. OpenRouter google/gemini-2.5-flash, temperature 0.

Stages (each resume-safe; rerun = continue):
  sample   write <out>/sampled_queries.csv (stratified by corpus, fixed seed)
  rerank   fill caches/bge_m3_rerank_gte_top350.json (reuses identical-key pair scores from the
           old bge-era cache read-only; key = "{corpus}|{qtype}|{qid}|{chunk_row}")
  gen      answers -> <out>/answers_K3.jsonl, answers_K0.jsonl (append-only, with API usage)
  judge    bidirectional judge v2 -> <out>/judgments_judge_v2.jsonl (K3 = "adaptive" = answer A fwd)
  summary  per_query.csv, summary_stats.csv, SUMMARY.md (Chinese)
  all      everything above

Full run (2026-09-27): --scope all --n-per-corpus 0 --aq-set all360 \
    --reuse-from results/gte_mainline/pilot_local_k0_vs_k3 --out-dir results/gte_mainline/full_k0_vs_k3
  --aq-set all360   use all 360 K-table rows (the bge-era mainline had 359 because one Podcast query
                    lacked a bge-era rerank score; under gte every query is reranked here).
  --reuse-from DIR  copy answers/judgments of the same keys from DIR (same pipeline) into the out dir
                    (tagged reused_from=DIR name) instead of regenerating them.
(the rerank cache is shared and extendable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

ROOT = _REPO
WS = _REPO
sys.path.insert(0, str(WS / "archive" / "legacy_scripts"))
import run_aq_k_ablation as base  # noqa: E402  (GEN_PROMPT, JUDGE_PROMPT, parse_judge, resolve_pair, setup_client)

B = WS / "benchmarkqed"
DATA = WS / "data"
MODEL = "gte-large-en-v1.5"
EMB = WS / f"embeddings_{MODEL}"
K_CSV = WS / "results" / f"embedding_swap_{MODEL}" / "per_query_residual_k3_k0.csv"
CACHE = WS / "caches" / "bge_m3_rerank_gte_top350.json"
OLD_CACHE = ROOT / "analysis" / "ksup_rerank_ir_20260919" / "bge_m3_cache.json"  # read-only
OLD_DATA = ROOT / "data"  # data the old cache was scored on (hash-checked)
CORPORA = base.CORPORA
QTYPES = base.QTYPES
TOP_POOL = 350
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_BATCH = 4
SIDES = ("K3", "K0")
SCORE = {"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}
FATAL = ("key limit exceeded", "prepayment credits are depleted", "insufficient credits",
         "requires more credits")
MAX_402_RETRIES = 8  # ~ 30+45+..+135 s  => persistent after ~11 min

OUT: Path = WS / "results" / "gte_mainline" / "pilot_local_k0_vs_k3"
REUSE: Path | None = None
IS_PILOT = True
RUN_T0 = time.time()
_lock = threading.Lock()
STOP = threading.Event()


class FatalAPIError(RuntimeError):
    pass


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with _lock:
        with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def set_low_priority() -> None:
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception as e:  # pragma: no cover
        log(f"could not lower priority: {e}")


def norm(x):
    return base.norm(x)


def queries(corpus, qtype):
    return json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))


def read_jsonl(p: Path) -> list[dict]:
    rows = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # torn last line after a disconnect
                    pass
    return rows


def append_jsonl(p: Path, row: dict) -> None:
    with _lock:
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def atomic_write_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, p)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ sample
def stage_sample(scope: str, n: int, seed: int, aq_set: str = "mainline359") -> None:
    f = OUT / "sampled_queries.csv"
    if f.exists():
        log(f"sample: {f.name} exists, keep it")
        return
    k = pd.read_csv(K_CSV, dtype={"question_id": str})
    k = k[k.corpus.isin(CORPORA)]
    if scope != "all":
        k = k[k.scope == scope]
    if aq_set == "mainline359":
        ids = base.aq_ids()  # restrict to the bge-era mainline AQ set (359 ids)
        k = k[[q in ids.get((c, t), set()) for c, t, q in zip(k.corpus, k.qtype, k.question_id)]]
    rng = np.random.default_rng(seed)
    parts = []
    for c in CORPORA:
        d = k[k.corpus == c].sort_values(["qtype", "question_id"]).reset_index(drop=True)
        if n and n < len(d):
            d = d.iloc[np.sort(rng.choice(len(d), size=n, replace=False))]
        parts.append(d)
    s = pd.concat(parts)[["corpus", "qtype", "scope", "question_id", "K3", "K0"]].reset_index(drop=True)
    s["K3_minus_K0"] = s.K3 - s.K0
    s.to_csv(f, index=False)
    log(f"sample: {len(s)} queries (seed={seed}, scope={scope}, n/corpus={n or 'all'}, aq_set={aq_set}); "
        f"|K3-K0|<5: {(s.K3_minus_K0.abs() < 5).sum()}; K3==K0: {(s.K3_minus_K0 == 0).sum()}")


def load_sample() -> pd.DataFrame:
    return pd.read_csv(OUT / "sampled_queries.csv", dtype={"question_id": str})


def iter_pool(sample: pd.DataFrame):
    """Yield (corpus, qtype, qid, qtext, top350 row ids) in gte cosine order."""
    want = set(zip(sample.corpus, sample.qtype, sample.question_id))
    for c in CORPORA:
        if not (sample.corpus == c).any():
            continue
        D = norm(np.load(EMB / f"{c}_doc_emb.npy"))
        for t in QTYPES:
            Q = norm(np.load(EMB / f"{c}_{t}_q_emb.npy"))
            qs = queries(c, t)
            assert len(qs) == len(Q)
            for q, qe in zip(qs, Q):
                qid = str(q["id"])
                if (c, t, qid) in want:
                    yield c, t, qid, q["text"], np.argsort(-(D @ qe))[:TOP_POOL]


# ------------------------------------------------------------------ rerank
def stage_rerank() -> dict:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    stale = CACHE.with_name(CACHE.name + ".tmp")
    if stale.exists():
        stale.unlink()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    sample = load_sample()
    pools = list(iter_pool(sample))
    need = [(c, t, q, qt, [int(i) for i in top if f"{c}|{t}|{q}|{int(i)}" not in cache]) for c, t, q, qt, top in pools]
    need = [x for x in need if x[4]]
    log(f"rerank: cache={len(cache)} entries; queries needing scores={len(need)}/{len(pools)}")
    if not need:
        return cache
    # reuse identical (query, chunk) pairs from the old bge-era cache (same text_units, hash-checked)
    for c in CORPORA:
        assert sha(DATA / c / "text_units.parquet") == sha(OLD_DATA / c / "text_units.parquet"), c
    old = json.loads(OLD_CACHE.read_text(encoding="utf-8"))
    reused, reused_keys = 0, []
    for c, t, q, qt, miss in need:
        for i in miss:
            k = f"{c}|{t}|{q}|{i}"
            if k in old:
                cache[k] = float(old[k]); reused += 1; reused_keys.append(k)
    del old
    atomic_write_json(CACHE, cache)
    need = [(c, t, q, qt, [i for i in miss if f"{c}|{t}|{q}|{i}" not in cache]) for c, t, q, qt, miss in need]
    need = [x for x in need if x[4]]
    n_new = sum(len(x[4]) for x in need)
    log(f"rerank: reused {reused} pair scores from old cache; new pairs to score={n_new} over {len(need)} queries")
    if not need and not reused_keys:
        return cache

    import torch
    from sentence_transformers import CrossEncoder
    set_low_priority()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.7)
    model = CrossEncoder(RERANK_MODEL, device=dev)  # no max_length => 8192 (as mainline), fp32
    log(f"rerank: {RERANK_MODEL} on {dev}, max_length={model.max_length}, batch={RERANK_BATCH}")
    texts = {c: pd.read_parquet(DATA / c / "text_units.parquet")["text"].astype(str).tolist() for c in CORPORA}
    qtext = {(c, t, q): qt for c, t, q, qt, _ in pools}
    # consistency spot-check: re-score 8 reused pairs
    if reused_keys:
        chk = [reused_keys[j] for j in np.linspace(0, len(reused_keys) - 1, min(8, len(reused_keys))).astype(int)]
        pairs = [[qtext[tuple(k.split("|")[:3])], texts[k.split("|")[0]][int(k.split("|")[3])]] for k in chk]
        with torch.inference_mode():
            p = np.asarray(model.predict(pairs, batch_size=RERANK_BATCH, show_progress_bar=False), float).reshape(-1)
        diff = np.abs(p - np.array([cache[k] for k in chk]))
        log(f"rerank: spot-check reused vs recomputed max|diff|={diff.max():.2e}")
    t0 = time.time()
    for j, (c, t, q, qt, miss) in enumerate(need):
        pairs = [[qt, texts[c][i]] for i in miss]
        with torch.inference_mode():
            pred = np.asarray(model.predict(pairs, batch_size=RERANK_BATCH, show_progress_bar=False), float).reshape(-1)
        for i, sc in zip(miss, pred):
            cache[f"{c}|{t}|{q}|{i}"] = float(sc)
        atomic_write_json(CACHE, cache)  # every query => resume-safe
        log(f"rerank {j + 1}/{len(need)} ({len(miss)} pairs) cache={len(cache)} {(time.time() - t0) / 60:.1f} min")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return cache


# ------------------------------------------------------------------ API
def _chat(content: str, max_tokens: int = 8192) -> tuple[str, dict]:
    resp = base.client.chat.completions.create(
        model=base.GEN_MODEL, temperature=0.0, max_tokens=max_tokens,
        messages=[{"role": "user", "content": content}],
        extra_body={"usage": {"include": True}},
    )
    u = resp.usage
    extra = getattr(u, "model_extra", None) or {}
    usage = dict(prompt_tokens=getattr(u, "prompt_tokens", None), completion_tokens=getattr(u, "completion_tokens", None),
                 cost=extra.get("cost"))
    return (resp.choices[0].message.content or "").strip(), usage


def call_api(content: str, kind: str, validate, max_tokens: int = 8192) -> tuple[object, dict, int]:
    """Returns (validated output or None, summed usage, n_calls). Raises FatalAPIError."""
    tot = dict(prompt_tokens=0, completion_tokens=0, cost=0.0)
    n_calls, n402, attempt, last = 0, 0, 0, None
    while attempt < 40:
        if STOP.is_set():
            raise FatalAPIError("stopped (another worker hit a billing error)")
        attempt += 1
        try:
            n_calls += 1
            text, u = _chat(content, max_tokens)
            for k in tot:
                tot[k] += float(u.get(k) or 0)
            out = validate(text)
            if out:
                return out, tot, n_calls
            last = f"invalid/empty output: {text[:120]!r}"
            if kind == "judge" and attempt >= 7:
                break
            time.sleep(2 * attempt)
        except FatalAPIError:
            raise
        except Exception as e:
            msg = str(e)
            last = msg
            low = msg.lower()
            if any(f in low for f in FATAL):
                STOP.set()
                raise FatalAPIError(f"{kind}: billing/key error: {msg[:200]}") from e
            is_bill = "402" in msg or ("403" in msg and ("limit" in low or "credit" in low))
            if is_bill:
                n402 += 1
                if n402 > MAX_402_RETRIES:
                    STOP.set()
                    raise FatalAPIError(f"{kind}: persistent 402/403 after {n402} tries: {msg[:200]}") from e
                wait = min(30 + 15 * (n402 - 1), 180)
            else:
                wait = min(5 * attempt, 120)
            log(f"{kind} retry {attempt} wait={wait}s: {msg[:140]}")
            time.sleep(wait)
    log(f"{kind} failed: {str(last)[:200]}")
    return None, tot, n_calls


# ------------------------------------------------------------------ reuse
def import_reused(fname: str, key_ok) -> int:
    """Copy rows of REUSE/fname into OUT/fname for keys not yet present (idempotent)."""
    if REUSE is None or not (REUSE / fname).exists():
        return 0
    dst = OUT / fname
    have = {(r["corpus"], r["qtype"], r["question_id"]) for r in read_jsonl(dst)}
    n = 0
    for r in read_jsonl(REUSE / fname):
        k = (r["corpus"], r["qtype"], r["question_id"])
        if k in have or not key_ok(k, r):
            continue
        r = dict(r); r["reused_from"] = REUSE.name
        append_jsonl(dst, r); have.add(k); n += 1
    return n


# ------------------------------------------------------------------ gen
def build_records(cache: dict) -> list[dict]:
    sample = load_sample()
    kk = {(r.corpus, r.qtype, r.question_id): (int(r.K3), int(r.K0)) for r in sample.itertuples()}
    recs = []
    tu = {c: pd.read_parquet(DATA / c / "text_units.parquet") for c in CORPORA}
    for c, t, q, qt, top in iter_pool(sample):
        scores = np.asarray([cache[f"{c}|{t}|{q}|{int(i)}"] for i in top], float)  # KeyError => rerank incomplete
        rr = top[np.argsort(-scores)]
        texts, ntok = tu[c]["text"].astype(str), tu[c]["n_tokens"].astype(int)
        for side, k in zip(SIDES, kk[(c, t, q)]):
            k = max(1, min(int(k), TOP_POOL))
            sel = rr[:k]
            recs.append(dict(corpus=c, qtype=t, question_id=q, question=qt, side=side, k=k,
                             chunk_rows=[int(i) for i in sel], chunks=[texts.iloc[int(i)] for i in sel],
                             context_tokens=int(ntok.iloc[sel].sum())))
    return recs


def stage_gen(cache: dict, workers: int) -> None:
    recs = build_records(cache)
    if REUSE is not None:
        want = {(r["corpus"], r["qtype"], r["question_id"], r["side"]): r for r in recs}
        for s_ in SIDES:
            # reuse only if the reused answer used exactly the same K and chunk rows
            n = import_reused(f"answers_{s_}.jsonl", lambda k, r, s_=s_: r.get("answer") and (k + (s_,)) in want
                              and want[k + (s_,)]["chunk_rows"] == r.get("chunk_rows"))
            log(f"gen: reused {n} {s_} answers from {REUSE.name}")
    done = {s: {(r["corpus"], r["qtype"], r["question_id"]) for r in read_jsonl(OUT / f"answers_{s}.jsonl") if r.get("answer")}
            for s in SIDES}
    todo = [r for r in recs if (r["corpus"], r["qtype"], r["question_id"]) not in done[r["side"]]]
    log(f"gen: {len(recs)} contexts, {len(recs) - len(todo)} cached, {len(todo)} to generate (workers={workers})")

    def work(r):
        context = "\n\n---\n\n".join(r["chunks"])[: base.MAX_CONTEXT_CHARS]
        ans, u, n = call_api(base.GEN_PROMPT.format(context=context, question=r["question"]), "gen", lambda s: s or None)
        return r, ans, u, n

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for f in as_completed(futs):
            try:
                r, ans, u, n = f.result()
            except FatalAPIError as e:
                log(f"FATAL {e}"); continue
            if not ans:
                log(f"gen failed {r['corpus']}/{r['question_id']} {r['side']}"); continue
            append_jsonl(OUT / f"answers_{r['side']}.jsonl", dict(
                corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"], side=r["side"], k=r["k"],
                context_tokens=r["context_tokens"], chunk_rows=r["chunk_rows"], answer=ans, api_calls=n,
                usage_prompt_tokens=u["prompt_tokens"], usage_completion_tokens=u["completion_tokens"], usage_cost=u["cost"],
                model=base.GEN_MODEL))
            n_ok += 1
            if n_ok % 10 == 0 or n_ok == len(todo):
                log(f"gen {n_ok}/{len(todo)}")
    if STOP.is_set():
        raise SystemExit("stopped on billing error during gen")


# ------------------------------------------------------------------ judge
def answers(side: str) -> dict:
    return {(r["corpus"], r["qtype"], r["question_id"]): r for r in read_jsonl(OUT / f"answers_{side}.jsonl") if r.get("answer")}


def stage_judge(workers: int) -> None:
    sample = load_sample()
    a3, a0 = answers("K3"), answers("K0")
    jp = OUT / "judgments_judge_v2.jsonl"
    if REUSE is not None:
        # reuse only if both answers of the pair are the reused ones
        n = import_reused(jp.name, lambda k, r: r.get("overall") and k in a3 and k in a0
                          and a3[k].get("reused_from") == REUSE.name and a0[k].get("reused_from") == REUSE.name)
        log(f"judge: reused {n} judgments from {REUSE.name}")
    done = {(r["corpus"], r["qtype"], r["question_id"]) for r in read_jsonl(jp) if r.get("overall")}
    qtext = {}
    for c in CORPORA:
        for t in QTYPES:
            qtext.update({(c, t, str(q["id"])): q["text"] for q in queries(c, t)})
    keys = [k for k in zip(sample.corpus, sample.qtype, sample.question_id) if k in a3 and k in a0 and k not in done]
    log(f"judge: {len(done)} cached, {len(keys)} to judge (2 calls each, workers={workers})")

    def one(q, a, b):
        return call_api(base.JUDGE_PROMPT.format(question=q, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000]),
                        "judge", lambda s: (base.parse_judge(s), s) if base.parse_judge(s) else None)

    def work(k):
        q = qtext[k]
        f, uf, nf = one(q, a3[k]["answer"], a0[k]["answer"])  # fwd: A = K3
        if f is None:
            return k, None, None, nf
        r, ur, nr = one(q, a0[k]["answer"], a3[k]["answer"])  # rev: A = K0
        u = {x: uf[x] + ur[x] for x in uf}
        if r is None:
            return k, None, u, nf + nr
        res = base.resolve_pair(f[0], r[0])
        return k, dict(fwd=f[0], rev=r[0], raw_fwd=f[1], raw_rev=r[1], **res), u, nf + nr

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, k) for k in keys]
        for fu in as_completed(futs):
            try:
                k, res, u, n = fu.result()
            except FatalAPIError as e:
                log(f"FATAL {e}"); continue
            if res is None:
                log(f"judge failed {k}"); continue
            append_jsonl(jp, dict(corpus=k[0], qtype=k[1], question_id=k[2], adaptive="K3", baseline="K0",
                                  k_K3=a3[k]["k"], k_K0=a0[k]["k"], api_calls=n, usage_prompt_tokens=u["prompt_tokens"],
                                  usage_completion_tokens=u["completion_tokens"], usage_cost=u["cost"],
                                  model=base.JUDGE_MODEL, **res))
            n_ok += 1
            if n_ok % 10 == 0 or n_ok == len(keys):
                log(f"judged {n_ok}/{len(keys)}")
    if STOP.is_set():
        raise SystemExit("stopped on billing error during judge")


# ------------------------------------------------------------------ stats (as run_aq_k0_vs_k3.py)
N_BOOT = 10000


def boot_ci(x, rng):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan,) * 3
    m = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def boot_p(x, null, rng):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    obs = x.mean(); x0 = x - obs + null
    m = x0[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
    return float(min(1.0, ((np.abs(m - null) >= abs(obs - null)).sum() + 1) / (N_BOOT + 1)))


def sign_p(w, l):
    from scipy import stats as sst
    return float(sst.binomtest(w, n=w + l, p=0.5).pvalue) if w + l else np.nan


def fp(p):
    return "-" if not np.isfinite(p) else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")


def stage_summary(seed: int) -> None:
    sample = load_sample()
    a3, a0 = answers("K3"), answers("K0")
    jud = {(r["corpus"], r["qtype"], r["question_id"]): r for r in read_jsonl(OUT / "judgments_judge_v2.jsonl") if r.get("overall")}
    qtext = {}
    for c in CORPORA:
        for t in QTYPES:
            qtext.update({(c, t, str(q["id"])): q["text"] for q in queries(c, t)})
    rows = []
    for s in sample.itertuples():
        k = (s.corpus, s.qtype, s.question_id)
        x, y, j = a3.get(k, {}), a0.get(k, {}), jud.get(k, {})
        rows.append(dict(corpus=s.corpus, qtype=s.qtype, question_id=s.question_id, question=qtext[k],
                         K3=s.K3, K0=s.K0, K3_minus_K0=s.K3 - s.K0,
                         tok_K3=x.get("context_tokens"), tok_K0=y.get("context_tokens"),
                         ans_chars_K3=len(x.get("answer") or "") if x else np.nan,
                         ans_chars_K0=len(y.get("answer") or "") if y else np.nan,
                         overall=j.get("overall"), n_crit_K3=(j.get("counts") or {}).get("adaptive"),
                         n_crit_K0=(j.get("counts") or {}).get("baseline"), n_crit_TIE=(j.get("counts") or {}).get("TIE")))
    d = pd.DataFrame(rows)
    d["score_K3"] = d.overall.map(SCORE)
    try:
        d["gap_tercile"] = pd.qcut(d.K3_minus_K0.rank(method="first"), 3, labels=["T1(低)", "T2(中)", "T3(高)"])
    except ValueError:
        d["gap_tercile"] = "all"
    d.to_csv(OUT / "per_query.csv", index=False)

    # API usage
    ans_rows = read_jsonl(OUT / "answers_K3.jsonl") + read_jsonl(OUT / "answers_K0.jsonl")
    jrows = read_jsonl(OUT / "judgments_judge_v2.jsonl")
    def usum(rs, f):
        return float(np.nansum([float(r.get(f) or 0) for r in rs]))
    new_ans = [r for r in ans_rows if not r.get("reused_from")]
    new_j = [r for r in jrows if not r.get("reused_from")]
    usage_new = dict(gen_calls=usum(new_ans, "api_calls"), gen_cost=usum(new_ans, "usage_cost"),
                     judge_calls=usum(new_j, "api_calls"), judge_cost=usum(new_j, "usage_cost"))
    usage = dict(gen_calls=usum(ans_rows, "api_calls"), gen_prompt=usum(ans_rows, "usage_prompt_tokens"),
                 gen_completion=usum(ans_rows, "usage_completion_tokens"), gen_cost=usum(ans_rows, "usage_cost"),
                 judge_calls=usum(jrows, "api_calls"), judge_prompt=usum(jrows, "usage_prompt_tokens"),
                 judge_completion=usum(jrows, "usage_completion_tokens"), judge_cost=usum(jrows, "usage_cost"))

    rng = np.random.default_rng(seed)
    d["scope"] = np.where(d.qtype.str.contains("global"), "global", "local")
    groups = [("pooled", d)] + [(c, d[d.corpus == c]) for c in CORPORA] + \
             [(sc, d[d.scope == sc]) for sc in ("local", "global")] + \
             [(f"{c}/{sc}", d[(d.corpus == c) & (d.scope == sc)]) for c in CORPORA for sc in ("local", "global")] + \
             [(f"gap {g}", d[d.gap_tercile.astype(str) == g]) for g in sorted(d.gap_tercile.dropna().astype(str).unique().tolist())]
    groups = [(g, x) for g, x in groups if len(x)]
    st = []
    for g, x in groups:
        xj = x[x.overall.notna()]
        w, l, t = (int((xj.overall == v).sum()) for v in ("adaptive", "baseline", "TIE"))
        wr, lo, hi = boot_ci(xj.score_K3, rng)
        st.append(dict(group=g, n=len(x), n_judged=len(xj), wins_K3=w, wins_K0=l, ties=t, wr_K3=wr, ci_lo=lo, ci_hi=hi,
                       p_boot=boot_p(xj.score_K3, 0.5, rng), sign_p=sign_p(w, l),
                       mean_K3=x.K3.mean(), mean_K0=x.K0.mean(), gap_min=x.K3_minus_K0.min(), gap_max=x.K3_minus_K0.max(),
                       mean_tok_K3=x.tok_K3.mean(), mean_tok_K0=x.tok_K0.mean(),
                       n_absgap_lt5=int((x.K3_minus_K0.abs() < 5).sum())))
    st = pd.DataFrame(st)
    st.to_csv(OUT / "summary_stats.csv", index=False)

    def tab(sub):
        L = ["| 组 | n判定 | wr(K3) [95% CI] | p_boot | K3胜/K0胜/平 | sign p | K3−K0 范围 | 平均K (K3/K0) | 平均输入token (K3/K0) |",
             "|---|---|---|---|---|---|---|---|---|"]
        for r in sub.itertuples():
            L.append(f"| {r.group} | {r.n_judged} | {r.wr_K3:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {fp(r.p_boot)} | "
                     f"{r.wins_K3}/{r.wins_K0}/{r.ties} | {fp(r.sign_p)} | {r.gap_min:.0f}…{r.gap_max:.0f} | "
                     f"{r.mean_K3:.1f} / {r.mean_K0:.1f} | {r.mean_tok_K3:.0f} / {r.mean_tok_K0:.0f} |")
        return L

    def ex_line(r, jr):
        reason = ""
        try:
            o = json.loads(jr["raw_fwd"][jr["raw_fwd"].find("{"): jr["raw_fwd"].rfind("}") + 1])
            reason = o.get("comprehensiveness", {}).get("reason", "")
        except Exception:
            pass
        q = r.question if len(r.question) <= 160 else r.question[:157] + "…"
        return (f"- [{r.corpus}] {q}  \n  K3={r.K3} / K0={r.K0}；判定={r.overall}（准则计数 K3:{r.n_crit_K3} K0:{r.n_crit_K0} 平:{r.n_crit_TIE}）；"
                f"正向judge（A=K3）comprehensiveness理由：{reason}")

    dj = d[d.overall.notna()]
    lost = dj[(dj.overall == "adaptive")].sort_values(["n_crit_K3", "K3_minus_K0"], ascending=False).head(3)
    held = pd.concat([dj[dj.overall == "baseline"].sort_values("n_crit_K0", ascending=False),
                      dj[dj.overall == "TIE"].sort_values("K3_minus_K0", ascending=False)]).head(3)
    pooled = st[st.group == "pooled"].iloc[0]
    n_ans = min(len(a3), len(a0))
    L = [
        (f"# gte 主线 pilot：局部(local)查询上 K3 vs K0 的答案质量（{OUT.name}）" if IS_PILOT else
         f"# gte 主线：K3 vs K0 全量答案质量（{OUT.name}，n={len(d)}）"),
        "",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}（America/New_York）。脚本：`archive/legacy_scripts/{Path(__file__).name}`。",
        "",
        "## 设置",
        (f"- 样本：每个语料（AP News / Podcast / ECT-QA）随机抽 {int((d.corpus == CORPORA[0]).sum())} 条 local 查询（data_local+activity_local 混合，"
         f"均匀抽样，按语料分层，seed={seed}），共 {len(d)} 条；id 列表 `sampled_queries.csv`。" if IS_PILOT else
         f"- 查询：三个语料的全部 AutoQ 查询（4 类 × 30 × 3 语料），共 {len(d)} 条"
         f"（AP {int((d.corpus == 'ap_news').sum())} / Podcast {int((d.corpus == 'podcast').sum())} / ECT {int((d.corpus == 'ect_qa').sum())}）。"
         "bge 时代为 359 条（1 条 Podcast activity_global 缺 bge 重排分数）；gte 下全部 360 条都重排过，故 n=360。"),
        f"- 其中 |K3−K0|<5 的查询 {int((d.K3_minus_K0.abs() < 5).sum())} 条（K3==K0 {int((d.K3_minus_K0 == 0).sum())} 条）；"
        f"K3>K0 {int((d.K3_minus_K0 > 0).sum())} 条，K3<K0 {int((d.K3_minus_K0 < 0).sum())} 条。",
        "- 检索：gte-large-en-v1.5 全语料 cosine 取 top-350 → BAAI/bge-reranker-v2-m3 CrossEncoder（fp32，默认 max_length=8192，batch 4）→ 取前 K。"
        "K3/K0 来自 `results/embedding_swap_gte-large-en-v1.5/per_query_residual_k3_k0.csv`。",
        "- rerank 缓存：`caches/bge_m3_rerank_gte_top350.json`（与旧缓存相同 key 的 pair 分数直接复用，旧缓存未改动）。",
        f"- 生成/评审：OpenRouter `{base.GEN_MODEL}`，temperature 0，GEN_PROMPT / JUDGE_PROMPT(v2) / parse_judge / resolve_pair 均直接 import 自 "
        "`run_aq_k_ablation.py`（即 `run_aq_k0_vs_k3.py` 使用的同一套）。双向评审（A/B 互换），单准则两次不一致记 TIE，4 个准则多数(≥2)定 overall。",
        "- 胜率从 K3 视角：K3 胜=1，平=0.5，K0 胜=0；wr>0.5 表示 K3 更好（即把 K 从 K3 降到 K0 有损）。"
        f"Bootstrap B={N_BOOT}，seed={seed}；p_boot 为双侧、对 0.5；sign p 为决定性对的二项检验。",
        "- 输入 token = 检索上下文 chunk 的 n_tokens 之和（与主线一致）。",
        "",
        "## 胜率（合并 + 分语料）",
        "",
    ] + tab(st[st.group.isin(["pooled"] + CORPORA)]) + [
        "",
        "## local / global 拆分",
        "",
    ] + tab(st[st.group.isin(["local", "global"] + [f"{c}/{sc}" for c in CORPORA for sc in ("local", "global")])]) + [
        "",
        "## 按 K 差（K3−K0）三分位",
        "",
    ] + tab(st[st.group.str.startswith("gap ")]) + [
        "",
        "## 例子",
        "",
        "K0 明显输（K3 胜，按 K3 胜出准则数排序）：",
        "",
    ] + [ex_line(r, jud[(r.corpus, r.qtype, r.question_id)]) for r in lost.itertuples()] + [
        "",
        "K0 持平或胜出：",
        "",
    ] + [ex_line(r, jud[(r.corpus, r.qtype, r.question_id)]) for r in held.itertuples()] + [
        "",
        "## API 用量（本目录全部调用，含重试）",
        "",
        f"- 生成：{usage['gen_calls']:.0f} 次调用，prompt {usage['gen_prompt']:,.0f} / completion {usage['gen_completion']:,.0f} tokens，"
        f"费用 ${usage['gen_cost']:.3f}（OpenRouter usage 回报）",
        f"- 评审：{usage['judge_calls']:.0f} 次调用，prompt {usage['judge_prompt']:,.0f} / completion {usage['judge_completion']:,.0f} tokens，"
        f"费用 ${usage['judge_cost']:.3f}",
        f"- 其中本次新调用（不含从 pilot 复用的行）：生成 {usage_new['gen_calls']:.0f} 次 ${usage_new['gen_cost']:.3f}，"
        f"评审 {usage_new['judge_calls']:.0f} 次 ${usage_new['judge_cost']:.3f}；复用行数：答案 "
        f"{sum(1 for r in ans_rows if r.get('reused_from'))}，判定 {sum(1 for r in jrows if r.get('reused_from'))}"
        f"（来源 `{REUSE.name if REUSE else '-'}`，仅当 K 与 chunk 行号完全一致才复用）。",
        f"- 完成度：答案对 {n_ans}/{len(d)}，判定 {int(pooled.n_judged)}/{len(d)}。",
        "",
        "## 注意事项",
        ("- 样本仅 60 条（每语料 20），CI 很宽，仅作 pilot 参考。" if IS_PILOT else
         "- 与 bge 版 K3 vs K0（0.632 [0.596, 0.669]，n=359）的差异同时包含 dense 检索器变化带来的 K 与候选池变化；"
         "且 bge 版 AP/Podcast 的 K3 答案走 Gemini 直连、K0 走 OpenRouter，而本次两侧均走 OpenRouter。"),
        "- 评审 prompt 为 `run_aq_k_ablation.py` 中的 JUDGE_PROMPT（通用语料措辞，即 bge 版 K0-vs-K3 使用的那份）；"
        "`judge_v2.py` / `run_aq_ect_residual_k3_judge_v2.py` 中另有一份提到 “company earnings-call transcripts” 的 ECT 版本，本次未使用。",
        "- 本次 K3 与 K0 两侧答案都在 gte 检索下重新生成（均走 OpenRouter），不复用 bge 时代的 residual_k3_rr 答案。",
        "",
        "## 文件",
        "- `sampled_queries.csv` 抽样 id 与 K；`answers_K3.jsonl` / `answers_K0.jsonl` 答案（含 chunk 行号、上下文 token、API usage）；",
        "- `judgments_judge_v2.jsonl` 双向评审原文与结果；`per_query.csv` 逐查询汇总；`summary_stats.csv` 统计表；`run_log.txt` 运行日志。",
        "",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary written; new-call usage={usage_new}; pooled wr_K3={pooled.wr_K3:.3f} [{pooled.ci_lo:.3f},{pooled.ci_hi:.3f}] "
        f"W/L/T={pooled.wins_K3}/{pooled.wins_K0}/{pooled.ties}; usage={usage}")
    print(st.round(3).to_string(index=False))


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "rerank", "gen", "judge", "summary", "all"])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--scope", default="local", choices=["local", "global", "all"])
    ap.add_argument("--n-per-corpus", type=int, default=20, help="0 = all queries in scope")
    ap.add_argument("--seed", type=int, default=20260927)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--aq-set", default="mainline359", choices=["mainline359", "all360"])
    ap.add_argument("--reuse-from", default=None, help="dir with answers/judgments of the same pipeline to reuse")
    a = ap.parse_args()
    global REUSE, IS_PILOT
    REUSE = Path(a.reuse_from) if a.reuse_from else None
    IS_PILOT = a.n_per_corpus != 0
    OUT = Path(a.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    base.LOG_PATH = OUT / "run_log.txt"
    log(f"=== {Path(__file__).name} stage={a.stage} scope={a.scope} n/corpus={a.n_per_corpus} seed={a.seed} workers={a.workers} aq_set={a.aq_set} reuse_from={a.reuse_from} ===")
    if a.stage in ("sample", "all"):
        stage_sample(a.scope, a.n_per_corpus, a.seed, a.aq_set)
    cache = None
    if a.stage in ("rerank", "gen", "all"):
        cache = stage_rerank()
    if a.stage in ("gen", "judge", "all"):
        base.setup_client("openrouter")
    if a.stage in ("gen", "all"):
        stage_gen(cache, a.workers)
    if a.stage in ("judge", "all"):
        stage_judge(a.workers)
    if a.stage in ("summary", "all"):
        stage_summary(a.seed)


if __name__ == "__main__":
    main()
