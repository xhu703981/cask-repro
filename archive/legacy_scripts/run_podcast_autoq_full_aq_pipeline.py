#!/usr/bin/env python3
"""Podcast autoq_full_filtered AQ pipeline: K3 -> rerank -> gen -> judge v2 -> SUMMARY.

Isolated under results/podcast_autoq_full_filtered/. Does NOT touch mainline
benchmarkqed/podcast/queries or results/answers/{method}/podcast.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import CrossEncoder

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

ROOT = _REPO
WS = _REPO
B = WS / "benchmarkqed"
PACK = B / "podcast" / "autoq_full_filtered"
QDIR = PACK / "queries"
EMB_DOC = B / "embeddings" / "podcast_doc_emb.npy"
DATA = WS / "data" / "podcast"
OUT = WS / "results" / "podcast_autoq_full_filtered"
ANS = OUT / "answers"
JUD = OUT / "judgments"
KDIR = OUT / "k_budgets"
CACHE_PATH = OUT / "bge_m3_cache.json"
LOG_PATH = OUT / "pipeline.log"

for d in (OUT, ANS, JUD, KDIR):
    d.mkdir(parents=True, exist_ok=True)

load_dotenv(B / ".env")
load_dotenv(B / "podcast" / ".env", override=False)

CORPUS_TAG = "podcast_autoq_full_filtered"  # cache key prefix (isolate from mainline podcast)
CORPUS_LABEL = "podcast_autoq_full_filtered"
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
GEN_MODEL = "google/gemini-2.5-flash"
JUDGE_MODEL = "google/gemini-2.5-flash"
METHOD = "residual_k3_rr"
BASELINES = ["fixed_10_rr", "fixed_100_rr", "fixed_300_rr"]
ALL_METHODS = [METHOD] + BASELINES
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]
MAX_CONTEXT_CHARS = 3_800_000
GEN_WORKERS = 8
JUDGE_WORKERS = 8
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_BATCH = 4
TOP_POOL = 350
KSTAR = 3

_api_key = os.environ.get("OPENROUTER_API_KEY")
if not _api_key:
    raise RuntimeError("missing OPENROUTER_API_KEY")
client = OpenAI(
    api_key=_api_key,
    base_url="https://openrouter.ai/api/v1",
    timeout=180.0,
    default_headers={
        "HTTP-Referer": "https://adaptive-k.local",
        "X-Title": "adaptive-k podcast autoq_full_filtered aq",
    },
)
_lock = threading.Lock()
_errors: list[str] = []

GEN_PROMPT = (
    "Based on the following context, answer the question. Be comprehensive and "
    "specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
)

JUDGE_PROMPT = """\
You are an expert evaluator comparing two answers (A and B) to the same question about a document corpus. You do NOT have the source documents, so judge what can be judged from the question and the two answers themselves.

Evaluate each criterion independently:
- comprehensiveness: How fully does the answer cover what the question actually asks (all requested entities, periods, metrics, aspects)?
- diversity: How many distinct, relevant perspectives, factors, or pieces of evidence does it bring (not repetition or rephrasing)?
- empowerment: How well does it help a reader understand the topic and make informed judgments (clear, specific, well-supported, actionable)?
- relevance: How precisely does it address THIS question (the right entities, period, and metrics) without drifting?

Rules:
1. Specific, on-topic facts beat vague generalities. Extra length only counts if it adds relevant, specific substance; padding, repetition, or off-topic material is neutral or negative.
2. An answer that addresses a different entity or time period than asked, or says the information is unavailable and then substitutes other data as if it answered, is clearly worse on relevance and comprehensiveness than an answer that directly answers the asked entity/period.
3. Non-answers, heavy hedging, internal contradictions, or claims that do not match the question's scope count against an answer.
4. If both answers give a direct answer but state different values for the same fact and nothing in the answers lets you tell which is right, do not reward either for that fact; decide on the remaining content.
5. Choose TIE for a criterion only when the answers are genuinely equivalent on it. Do not default to TIE when one answer is noticeably better; a moderate but real difference should be decided.
6. Ignore answer order and style.

Question: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Return ONLY a JSON object, no markdown, in exactly this form (reason <= 25 words each):
{{"comprehensiveness":{{"reason":"...","winner":"A|B|TIE"}},"diversity":{{"reason":"...","winner":"A|B|TIE"}},"empowerment":{{"reason":"...","winner":"A|B|TIE"}},"relevance":{{"reason":"...","winner":"A|B|TIE"}}}}
"""


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def note_error(stage: str, exc: BaseException) -> None:
    tb = traceback.format_exc()
    msg = f"ERROR in {stage}: {type(exc).__name__}: {exc}"
    _errors.append(msg)
    log(msg)
    log(tb[-1500:])


def support(c: np.ndarray) -> float:
    s = float(np.std(c))
    return float(np.exp((c - c.max()) / s).sum()) if s > 1e-10 else 1.0


def budget(k: float) -> int:
    return int(min(300, max(1, math.ceil(k)))) if np.isfinite(k) else 1


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def residual_ksup(D: np.ndarray, q: np.ndarray, order: np.ndarray, k: int) -> tuple[float, float]:
    c0 = D @ q
    k0 = support(c0)
    kk = min(k, len(order), D.shape[0])
    if kk <= 0:
        return k0, k0
    basis = D[order[:kk]].T
    Qb, _ = np.linalg.qr(basis, mode="reduced")
    coef = D @ Qb
    Dp = norm(D - coef @ Qb.T)
    return k0, support(Dp @ q)


def q_emb_path(qtype: str) -> Path:
    return PACK / f"{qtype}_q_emb.npy"


def ans_path(method: str, qtype: str) -> Path:
    return ANS / method / f"{qtype}.json"


def load_answers(method: str, qtype: str) -> dict:
    p = ans_path(method, qtype)
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


def save_answers(method: str, qtype: str, cache: dict) -> None:
    p = ans_path(method, qtype)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(list(cache.values()), indent=2, ensure_ascii=False), encoding="utf-8")


def judge_path(baseline: str) -> Path:
    return JUD / f"{CORPUS_LABEL}__{METHOD}__vs__{baseline}__judge_v2.jsonl"


def load_judgments(baseline: str) -> dict:
    p = judge_path(baseline)
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["question_id"])] = row
    return out


def append_judgment(baseline: str, row: dict) -> None:
    p = judge_path(baseline)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cache_key(qtype: str, qid: str, cid: int) -> str:
    return f"{CORPUS_TAG}|{qtype}|{qid}|{int(cid)}"


# ---------------- Stage 1: K budgets ----------------
def stage_compute_k() -> pd.DataFrame:
    out_csv = KDIR / "per_query_k3.csv"
    if out_csv.exists():
        df = pd.read_csv(out_csv)
        if len(df) == 120:
            log(f"stage K: reuse existing {out_csv} n={len(df)}")
            return df
    t0 = time.time()
    D = norm(np.load(EMB_DOC))
    log(f"stage K: D={D.shape}")
    rows = []
    for qtype in QTYPES:
        qs = json.loads((QDIR / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(q_emb_path(qtype)))
        assert len(qs) == len(Q), (qtype, len(qs), len(Q))
        for qobj, qe in zip(qs, Q):
            c = D @ qe
            order = np.argsort(-c)
            ksup0, ksup3 = residual_ksup(D, qe, order, KSTAR)
            scope = "local" if "local" in qtype else "global"
            rows.append(
                dict(
                    corpus=CORPUS_LABEL,
                    qtype=qtype,
                    scope=scope,
                    question_id=str(qobj["id"]),
                    ksup0=ksup0,
                    K0=budget(ksup0),
                    ksup3=ksup3,
                    K3=budget(ksup3),
                    top1=float(c[order[0]]),
                    top1_top10_gap=float(c[order[0]] - c[order[9]]),
                )
            )
        log(f"  {qtype}: {len(qs)}")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    def summarize(g):
        k = g["K3"]
        return pd.Series(
            dict(
                n=len(k),
                mean=k.mean(),
                median=k.median(),
                p10=k.quantile(0.10),
                p90=k.quantile(0.90),
                min=k.min(),
                max=k.max(),
                mean_ksup0=g["ksup0"].mean(),
                mean_ksup3=g["ksup3"].mean(),
            )
        )

    by_qtype = df.groupby("qtype", sort=True).apply(summarize).reset_index()
    by_scope = df.groupby("scope", sort=True).apply(summarize).reset_index()
    by_qtype.to_csv(KDIR / "by_qtype_k3.csv", index=False)
    by_scope.to_csv(KDIR / "by_scope_k3.csv", index=False)
    log(f"stage K done n={len(df)} in {time.time()-t0:.1f}s")
    log("by_scope:\n" + by_scope.to_string(index=False))
    return df


# ---------------- Stage 2: rerank cache ----------------
def stage_rerank() -> dict:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    pq = pd.read_parquet(DATA / "text_units.parquet")
    texts = pq["text"].astype(str).tolist()
    D = norm(np.load(EMB_DOC))
    assert len(texts) == len(D)

    needed = []
    for qtype in QTYPES:
        qs = json.loads((QDIR / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(q_emb_path(qtype)))
        for q, qe in zip(qs, Q):
            qid = str(q["id"])
            order = np.argsort(-(D @ qe))[:TOP_POOL]
            miss = [int(cid) for cid in order if cache_key(qtype, qid, int(cid)) not in cache]
            if miss:
                needed.append((qtype, qid, q["text"], miss))

    log(f"stage rerank: cache={len(cache)} queries_missing={len(needed)}")
    if not needed:
        return cache

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = RERANK_BATCH
    log(f"loading {RERANK_MODEL} on {device}; batch={batch}")
    # Cap VRAM a bit for laptop GPU
    if device == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(0.85)
        except Exception:
            pass
    model = CrossEncoder(RERANK_MODEL, device=device)

    for i, (qtype, qid, qtext, miss) in enumerate(needed):
        pairs = [[qtext, texts[cid]] for cid in miss]
        try:
            pred = np.asarray(
                model.predict(pairs, batch_size=batch, show_progress_bar=False), float
            ).reshape(-1)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and batch > 1:
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                log(f"OOM -> reduce batch to {batch}")
                pred = np.asarray(
                    model.predict(pairs, batch_size=batch, show_progress_bar=False), float
                ).reshape(-1)
            else:
                raise
        for cid, sc in zip(miss, pred):
            cache[cache_key(qtype, qid, cid)] = float(sc)
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        if (i + 1) % 5 == 0 or i + 1 == len(needed):
            log(f"rerank {i+1}/{len(needed)} cache={len(cache)}")
    log(f"stage rerank done entries={len(cache)}")
    return cache


# ---------------- Stage 3: build records + generate ----------------
def build_records(ce: dict, kdf: pd.DataFrame) -> list[dict]:
    kdf = kdf.copy()
    kdf["question_id"] = kdf["question_id"].astype(str)
    kmap = {(r.qtype, str(r.question_id)): int(r.K3) for r in kdf.itertuples()}
    kmeta = {
        (r.qtype, str(r.question_id)): dict(K0=int(r.K0), K3=int(r.K3))
        for r in kdf.itertuples()
    }

    pq = pd.read_parquet(DATA / "text_units.parquet")
    texts = pq["text"].astype(str).tolist()
    ntok = (
        pq["n_tokens"].astype(int).tolist()
        if "n_tokens" in pq.columns
        else [max(1, len(t) // 4) for t in texts]
    )
    D = norm(np.load(EMB_DOC))

    records = []
    for qtype in QTYPES:
        qs = json.loads((QDIR / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(q_emb_path(qtype)))
        for q, qe in zip(qs, Q):
            qid = str(q["id"])
            order = np.argsort(-(D @ qe))
            top350 = order[:TOP_POOL]
            scores = []
            for cid in top350:
                key = cache_key(qtype, qid, int(cid))
                if key not in ce:
                    raise KeyError(f"missing rerank score {key}")
                scores.append(ce[key])
            rr = top350[np.argsort(-np.asarray(scores, float))]
            k_res = kmap[(qtype, qid)]

            def take(k, rr=rr):
                ids = rr[: int(k)]
                chunks = [texts[int(i)] for i in ids]
                toks = int(sum(ntok[int(i)] for i in ids))
                return chunks, toks, [int(i) for i in ids]

            contexts = {METHOD: (*take(k_res), k_res)}
            for m, kf in [("fixed_10_rr", 10), ("fixed_100_rr", 100), ("fixed_300_rr", 300)]:
                contexts[m] = (*take(kf), kf)
            meta = kmeta[(qtype, qid)]
            records.append(
                dict(
                    corpus=CORPUS_LABEL,
                    qtype=qtype,
                    scope="local" if "local" in qtype else "global",
                    question_id=qid,
                    question=q["text"],
                    k_residual=k_res,
                    K0=meta["K0"],
                    K3=meta["K3"],
                    contexts=contexts,
                )
            )
    log(f"records={len(records)} mean_K3={np.mean([r['k_residual'] for r in records]):.1f}")
    return records


def call_gen(question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(chunks)[:MAX_CONTEXT_CHARS]
    last = None
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=GEN_MODEL,
                temperature=0.0,
                max_tokens=8192,
                messages=[{"role": "user", "content": GEN_PROMPT.format(context=context, question=question)}],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last = e
            msg = str(e)
            if "402" in msg or "prepayment credits are depleted" in msg.lower():
                raise RuntimeError(f"Billing/quota error, stop generation: {msg[:300]}") from e
            m = re.search(r"retry in ([\d.]+)s", msg, flags=re.I) or re.search(
                r"try again in ([\d.]+)s", msg, flags=re.I
            )
            wait = float(m.group(1)) + 2 if m else 5 * (attempt + 1)
            wait = min(max(wait, 5), 120)
            log(f"gen retry {attempt+1}/6 wait={wait:.0f}s: {msg[:160]}")
            time.sleep(wait)
    raise RuntimeError(f"generation failed after retries: {last}")


def stage_generate(records: list[dict]) -> None:
    caches = {}
    for method in ALL_METHODS:
        for qtype in QTYPES:
            caches[(method, qtype)] = load_answers(method, qtype)

    meta_rows = []
    tasks = []
    for r in records:
        for method in ALL_METHODS:
            ch, toks, ids, k = r["contexts"][method]
            row = dict(
                corpus=r["corpus"],
                qtype=r["qtype"],
                question_id=r["question_id"],
                method=method,
                k=k,
                context_tokens=toks,
                scope=r["scope"],
            )
            if method == METHOD:
                row.update(K0=r.get("K0"), K3=r.get("K3"))
            meta_rows.append(row)
            cache = caches[(method, r["qtype"])]
            if r["question_id"] in cache and cache[r["question_id"]].get("answer"):
                continue
            tasks.append((method, r["qtype"], r["question_id"], r["question"], k, toks, ch))

    pd.DataFrame(meta_rows).drop_duplicates(
        subset=["corpus", "qtype", "question_id", "method"]
    ).to_csv(OUT / "budget_tokens.csv", index=False)

    log(f"stage gen: tasks={len(tasks)} (methods={len(ALL_METHODS)} x up to 120)")
    if not tasks:
        log("stage gen: nothing to do")
        return

    def work(t):
        method, qtype, qid, question, k, toks, chunks = t
        ans = call_gen(question, chunks)
        return method, qtype, qid, k, toks, ans

    done = 0
    fails = 0
    with ThreadPoolExecutor(max_workers=GEN_WORKERS) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                method, qtype, qid, k, toks, ans = fut.result()
                if not ans:
                    raise RuntimeError(f"empty answer {method}/{qtype}/{qid}")
                with _lock:
                    caches[(method, qtype)][qid] = {
                        "question_id": qid,
                        "method": method,
                        "k": k,
                        "context_tokens": toks,
                        "answer": ans,
                    }
                    save_answers(method, qtype, caches[(method, qtype)])
                    done += 1
                    if done % 10 == 0:
                        log(f"gen {done}/{len(tasks)}")
            except Exception as e:
                fails += 1
                note_error(f"gen {t[0]}/{t[1]}/{t[2][:8]}", e)
                if "Billing/quota" in str(e):
                    raise
    log(f"stage gen done wrote={done} fails={fails}")


# ---------------- Stage 4: judge v2 ----------------
def parse_judge(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.M).strip()
    out = {}
    for c in CRITERIA:
        m = re.search(
            rf'["\']?{c}["\']?\s*:\s*(?:\{{[^}}]*?["\']winner["\']\s*:\s*)?["\'](A|B|TIE)["\']',
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m:
            out[c] = m.group(1).upper()
    if len(out) == len(CRITERIA):
        return out
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    out = {}
    for c in CRITERIA:
        val = obj.get(c, "TIE")
        if isinstance(val, dict):
            w = str(val.get("winner", "TIE")).upper()
        else:
            w = str(val).upper()
        if w not in {"A", "B", "TIE"}:
            w = "TIE"
        out[c] = w
    return out


def call_judge(question: str, a: str, b: str) -> dict | None:
    a = (a or "")[:12000]
    b = (b or "")[:12000]
    last = None
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0.0,
                max_tokens=8192,
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer_a=a, answer_b=b)}],
            )
            parsed = parse_judge(resp.choices[0].message.content or "")
            if parsed:
                return parsed
            last = RuntimeError("parse_judge failed: " + (resp.choices[0].message.content or "")[:300])
        except Exception as e:
            last = e
            m = re.search(r"try again in ([\d.]+)s", str(e))
            time.sleep(min(float(m.group(1)), 45) if m else 5 * (attempt + 1))
            continue
        time.sleep(2 * (attempt + 1))
    if last is not None:
        log(f"judge call failed: {type(last).__name__}: {str(last)[:240]}")
    return None


def resolve_pair(fwd: dict, rev: dict) -> dict:
    resolved = {}
    for c in CRITERIA:
        f, r = fwd[c], rev[c]
        if f == "TIE" or r == "TIE":
            resolved[c] = "TIE"
        elif f == "A" and r == "B":
            resolved[c] = "adaptive"
        elif f == "B" and r == "A":
            resolved[c] = "baseline"
        else:
            resolved[c] = "TIE"
    counts = {"adaptive": 0, "baseline": 0, "TIE": 0}
    for c in CRITERIA:
        counts[resolved[c]] += 1
    if counts["adaptive"] > counts["baseline"] and counts["adaptive"] >= 2:
        overall = "adaptive"
    elif counts["baseline"] > counts["adaptive"] and counts["baseline"] >= 2:
        overall = "baseline"
    else:
        overall = "TIE"
    return {"per_criterion": resolved, "overall": overall, "counts": counts}


def stage_judge(records: list[dict]) -> None:
    for baseline in BASELINES:
        existing = load_judgments(baseline)
        tasks = []
        for r in records:
            qid = r["question_id"]
            if qid in existing and existing[qid].get("overall"):
                continue
            a_res = load_answers(METHOD, r["qtype"]).get(qid, {})
            a_base = load_answers(baseline, r["qtype"]).get(qid, {})
            if not a_res.get("answer") or not a_base.get("answer"):
                log(
                    f"missing answers skip {qid[:8]} res={bool(a_res.get('answer'))} "
                    f"base={baseline}={bool(a_base.get('answer'))}"
                )
                continue
            tasks.append((r, a_res["answer"], a_base["answer"]))
        log(f"stage judge vs {baseline}: {len(tasks)} to run (have {len(existing)})")
        if not tasks:
            continue

        def work(item, baseline=baseline):
            r, a, b = item
            fwd = call_judge(r["question"], a, b)
            rev = call_judge(r["question"], b, a)
            if not fwd or not rev:
                return None
            resolved = resolve_pair(fwd, rev)
            return dict(
                question_id=r["question_id"],
                corpus=r["corpus"],
                qtype=r["qtype"],
                scope=r["scope"],
                baseline=baseline,
                overall=resolved["overall"],
                per_criterion=resolved["per_criterion"],
                counts=resolved["counts"],
                k_residual=r["k_residual"],
            )

        done = 0
        with ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as ex:
            futs = [ex.submit(work, t) for t in tasks]
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as e:
                    note_error(f"judge {baseline}", e)
                    continue
                if row is None:
                    continue
                with _lock:
                    append_judgment(baseline, row)
                    done += 1
                    if done % 10 == 0:
                        log(f"judge {baseline} {done}/{len(tasks)}")
        log(f"judge {baseline} finished wrote={done}")


# ---------------- Stage 5: summarize + optional bootstrap ----------------
def wr(sub: pd.DataFrame) -> float:
    n = len(sub)
    if n == 0:
        return float("nan")
    return ((sub["overall"] == "adaptive").sum() + 0.5 * (sub["overall"] == "TIE").sum()) / n


def stage_summarize(kdf: pd.DataFrame) -> None:
    rows = []
    for baseline in BASELINES:
        p = judge_path(baseline)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if len(df):
        df.to_csv(OUT / "judgments_flat.csv", index=False)

    tok_path = OUT / "budget_tokens.csv"
    if tok_path.exists():
        tok = pd.read_csv(tok_path)
    else:
        tok = pd.DataFrame()

    # answer counts
    ans_counts = {}
    for method in ALL_METHODS:
        n = 0
        for qtype in QTYPES:
            n += sum(1 for a in load_answers(method, qtype).values() if a.get("answer"))
        ans_counts[method] = n

    lines = [
        "# Podcast autoq_full_filtered: residual-k3 vs fixed-10/100/300 (judge v2)",
        "",
        "Pack: `benchmarkqed/podcast/autoq_full_filtered/queries/` (120 queries, 30×4).",
        "Budget: residual-k3 soft-support after QR top-3; clip ceil to [1,300].",
        "Passages: bge-reranker-v2-m3 reorder of dense top-350 truncated to K.",
        "Gen/Judge model: OpenRouter `google/gemini-2.5-flash`. Judge: v2 (no Prefer-TIE).",
        "Outputs isolated under `results/podcast_autoq_full_filtered/`. Mainline podcast untouched.",
        "",
        "## Counts",
        "",
        f"- K3 rows: {len(kdf)}",
        f"- Answers: " + ", ".join(f"{m}={ans_counts[m]}" for m in ALL_METHODS),
        f"- Judgments loaded: {len(df)}",
        "",
        "## Mean K3 (NEW pack)",
        "",
    ]
    if len(kdf):
        lines.append(
            kdf.groupby("scope")["K3"]
            .agg(n="size", mean="mean", median="median")
            .to_string()
        )
        lines.append("")
        lines.append(
            kdf.groupby("qtype")["K3"]
            .agg(n="size", mean="mean", median="median")
            .to_string()
        )
        lines.append("")

    lines.append("## Tokens / K")
    lines.append("")
    if len(tok):
        lines.append(
            tok.groupby("method")
            .agg(n=("question_id", "size"), mean_k=("k", "mean"), mean_tokens=("context_tokens", "mean"))
            .to_string()
        )
        lines.append("")
        if "scope" in tok.columns:
            lines.append(
                tok.groupby(["method", "scope"])
                .agg(mean_k=("k", "mean"), mean_tokens=("context_tokens", "mean"))
                .to_string()
            )
            lines.append("")

    lines.append("## Winrates (TIE=0.5)")
    lines.append("")
    if len(df):
        for baseline, sub in df.groupby("baseline"):
            n = len(sub)
            w = int((sub["overall"] == "adaptive").sum())
            b = int((sub["overall"] == "baseline").sum())
            t = int((sub["overall"] == "TIE").sum())
            lines.append(f"### vs {baseline} (n={n})")
            lines.append(f"- residual wins={w}, baseline wins={b}, TIE={t}, winrate={wr(sub):.3f}")
            for scope, s2 in sub.groupby("scope"):
                lines.append(
                    f"  - {scope}: wr={wr(s2):.3f} n={len(s2)} mean_k={s2['k_residual'].mean():.1f}"
                )
            lines.append("")
        lines.append("## By qtype")
        lines.append("")
        for (baseline, qtype), sub in df.groupby(["baseline", "qtype"]):
            lines.append(
                f"- {qtype} vs {baseline}: wr={wr(sub):.3f} n={len(sub)} mean_k_res={sub['k_residual'].mean():.1f}"
            )
        lines.append("")
    else:
        lines.append("(no judgments yet)")
        lines.append("")

    # lightweight bootstrap
    if len(df):
        try:
            sig_rows = []
            rng = np.random.default_rng(20260924)
            for baseline, sub in df.groupby("baseline"):
                scores = sub["overall"].map({"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}).to_numpy(float)
                n = len(scores)
                boots = []
                for _ in range(2000):
                    boots.append(float(scores[rng.integers(0, n, n)].mean()))
                boots = np.asarray(boots)
                lo, hi = np.quantile(boots, [0.025, 0.975])
                sig_rows.append(
                    dict(
                        baseline=baseline,
                        n=n,
                        wr=float(scores.mean()),
                        ci_lo=float(lo),
                        ci_hi=float(hi),
                        wr_gt_05=float((boots > 0.5).mean()),
                    )
                )
                for scope, s2 in sub.groupby("scope"):
                    sc = s2["overall"].map({"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}).to_numpy(float)
                    nn = len(sc)
                    bb = np.array([float(sc[rng.integers(0, nn, nn)].mean()) for _ in range(2000)])
                    lo2, hi2 = np.quantile(bb, [0.025, 0.975])
                    sig_rows.append(
                        dict(
                            baseline=baseline,
                            scope=scope,
                            n=nn,
                            wr=float(sc.mean()),
                            ci_lo=float(lo2),
                            ci_hi=float(hi2),
                            wr_gt_05=float((bb > 0.5).mean()),
                        )
                    )
            sig = pd.DataFrame(sig_rows)
            sig.to_csv(OUT / "significance.csv", index=False)
            lines.append("## Bootstrap (2000x) winrate CI")
            lines.append("")
            lines.append(sig.to_string(index=False))
            lines.append("")
        except Exception as e:
            note_error("bootstrap", e)

    if _errors:
        lines.append("## Failures / blockers")
        lines.append("")
        for e in _errors[-30:]:
            lines.append(f"- {e}")
        lines.append("")

    text = "\n".join(lines)
    (OUT / "SUMMARY.md").write_text(text, encoding="utf-8")
    log(text)


def set_below_normal_priority() -> None:
    try:
        import ctypes

        # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000
        )
        log("process priority set to BelowNormal")
    except Exception as e:
        log(f"priority set skipped: {e}")


def run_with_retry(name: str, fn, *args, **kwargs):
    for attempt in range(2):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            note_error(f"{name} attempt={attempt+1}", e)
            if attempt == 0:
                log(f"retrying {name} once...")
                time.sleep(3)
            else:
                log(f"{name} failed after retry; continuing pipeline")
                return None


def main():
    if not LOG_PATH.exists():
        LOG_PATH.write_text("", encoding="utf-8")
    set_below_normal_priority()
    t_all = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    log(f"=== START mode={mode} pack={PACK} out={OUT} ===")

    kdf = None
    if mode in ("all", "k"):
        kdf = run_with_retry("compute_k", stage_compute_k)
    if kdf is None:
        kdf = pd.read_csv(KDIR / "per_query_k3.csv")

    ce = {}
    if mode in ("all", "rerank", "gen"):
        ce = run_with_retry("rerank", stage_rerank) or {}
    if not ce and CACHE_PATH.exists():
        ce = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    records = None
    if mode in ("all", "gen", "judge", "summarize"):
        if not ce and CACHE_PATH.exists():
            ce = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        try:
            records = build_records(ce, kdf)
            pd.DataFrame(
                [
                    {
                        "corpus": r["corpus"],
                        "qtype": r["qtype"],
                        "scope": r["scope"],
                        "question_id": r["question_id"],
                        "k_residual": r["k_residual"],
                        "K0": r.get("K0"),
                        "K3": r.get("K3"),
                        "question": r["question"][:200],
                    }
                    for r in records
                ]
            ).to_csv(OUT / "roster.csv", index=False)
        except Exception as e:
            note_error("build_records", e)
            records = None

    if mode in ("all", "gen") and records is not None:
        run_with_retry("generate", stage_generate, records)

    if mode in ("all", "judge") and records is not None:
        run_with_retry("judge", stage_judge, records)

    if mode in ("all", "judge", "summarize"):
        run_with_retry("summarize", stage_summarize, kdf)

    log(f"=== DONE in {(time.time()-t_all)/60:.1f} min errors={len(_errors)} ===")


if __name__ == "__main__":
    main()
