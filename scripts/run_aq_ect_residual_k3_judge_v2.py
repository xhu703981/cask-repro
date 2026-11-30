#!/usr/bin/env python3
"""ECT-QA AQ: residual-k3 (ungated) vs fixed-10/100/300 with judge v2.

Reuses existing residual_k3_rr and fixed_*_rr answers; judge-only by default.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import CrossEncoder

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k")
WS = ROOT / "residual_k3_workspace"
B = WS / "benchmarkqed"
OUT = WS / "results"
OLD_ANS = OUT / "answers"  # residual + fixed baselines colocated
RES_CSV = WS / "k_budgets" / "per_query_k3.csv"
CACHE_PATH = WS / "bge_m3_cache.json"
EMB = B / "embeddings"
DATA = WS / "data"

OUT.mkdir(parents=True, exist_ok=True)
ANS_NEW = OUT / "answers"
ANS_NEW.mkdir(exist_ok=True)
JUD = OUT / "judgments"
JUD.mkdir(exist_ok=True)
OLD_ANS.mkdir(parents=True, exist_ok=True)

load_dotenv(B / ".env")

CORPUS = "ect_qa"
CORPORA = [CORPUS]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
GEN_MODEL = "google/gemini-2.5-flash"
JUDGE_MODEL = "google/gemini-2.5-flash"
LLM_BASE_URL = "https://openrouter.ai/api/v1"
LLM_API_KEY_ENV = "OPENROUTER_API_KEY"
METHOD = "residual_k3_rr"
BASELINES = ["fixed_10_rr", "fixed_100_rr", "fixed_300_rr"]
ALL_METHODS = [METHOD]  # baselines already on disk; judge still compares to BASELINES
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]
MAX_CONTEXT_CHARS = 3_800_000
GEN_WORKERS = 8
JUDGE_WORKERS = 8
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_BATCH = 4
TOP_POOL = 350

_api_key = os.environ.get(LLM_API_KEY_ENV) or os.environ.get("OPENROUTER_API_KEY")
if not _api_key:
    raise RuntimeError(f"missing {LLM_API_KEY_ENV} in env / .env")
client = OpenAI(
    api_key=_api_key,
    base_url=LLM_BASE_URL,
    timeout=180.0,
    default_headers={
        "HTTP-Referer": "https://adaptive-k.local",
        "X-Title": "adaptive-k ect aq",
    },
)
_lock = threading.Lock()

GEN_PROMPT = (
    "Based on the following context, answer the question. Be comprehensive and "
    "specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
)

JUDGE_PROMPT = """\
You are an expert evaluator comparing two answers (A and B) to the same question about a corpus of company earnings-call transcripts / documents. You do NOT have the source documents, so judge what can be judged from the question and the two answers themselves.

Evaluate each criterion independently:
- comprehensiveness: How fully does the answer cover what the question actually asks (all requested entities, periods, metrics, aspects)?
- diversity: How many distinct, relevant perspectives, factors, or pieces of evidence does it bring (not repetition or rephrasing)?
- empowerment: How well does it help a reader understand the topic and make informed judgments (clear, specific, well-supported, actionable)?
- relevance: How precisely does it address THIS question (the right company, the right period, the right metric) without drifting?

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
    print(msg, flush=True)
    with (OUT / "run_log_ect_residual_k3_v2.txt").open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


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


def residual_ksup3(D: np.ndarray, q: np.ndarray, order: np.ndarray) -> float:
    kk = min(3, len(order), D.shape[0])
    basis = D[order[:kk]].T
    Qb, _ = np.linalg.qr(basis, mode="reduced")
    coef = D @ Qb
    Dp = norm(D - coef @ Qb.T)
    return support(Dp @ q)


def ans_path(method: str, corpus: str, qtype: str) -> Path:
    if method == METHOD:
        return ANS_NEW / METHOD / corpus / f"{qtype}.json"
    return OLD_ANS / method / corpus / f"{qtype}.json"


def load_answers(method: str, corpus: str, qtype: str) -> dict:
    p = ans_path(method, corpus, qtype)
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


def save_answers(method: str, corpus: str, qtype: str, cache: dict) -> None:
    p = ans_path(method, corpus, qtype)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(list(cache.values()), indent=2, ensure_ascii=False), encoding="utf-8")


def judge_path(corpus: str, baseline: str) -> Path:
    return JUD / f"{corpus}__{METHOD}__vs__{baseline}__judge_v2.jsonl"


def load_judgments(corpus: str, baseline: str) -> dict:
    p = judge_path(corpus, baseline)
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["question_id"])] = row
    return out


def append_judgment(corpus: str, baseline: str, row: dict) -> None:
    p = judge_path(corpus, baseline)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
            # True billing stop only; 429 RESOURCE_EXHAUSTED is often per-minute rate limit.
            if "402" in msg or "prepayment credits are depleted" in msg.lower():
                raise RuntimeError(f"Billing/quota error, stop generation: {msg[:300]}") from e
            m = re.search(r"retry in ([\d.]+)s", msg, flags=re.I) or re.search(r"try again in ([\d.]+)s", msg, flags=re.I)
            wait = float(m.group(1)) + 2 if m else 5 * (attempt + 1)
            wait = min(max(wait, 5), 120)
            log(f"gen retry {attempt+1}/6 wait={wait:.0f}s: {msg[:160]}")
            time.sleep(wait)
    raise RuntimeError(f"generation failed after retries: {last}")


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


def fill_rerank_cache() -> dict:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    pq = pd.read_parquet(DATA / CORPUS / "text_units.parquet")
    texts = pq["text"].astype(str).tolist()
    D = norm(np.load(EMB / f"{CORPUS}_doc_emb.npy"))
    assert len(texts) == len(D)

    needed = []
    for qtype in QTYPES:
        qs = json.loads((B / CORPUS / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(EMB / f"{CORPUS}_{qtype}_q_emb.npy"))
        for q, qe in zip(qs, Q):
            qid = str(q["id"])
            order = np.argsort(-(D @ qe))[:TOP_POOL]
            miss = []
            for cid in order:
                key = f"{CORPUS}|{qtype}|{qid}|{int(cid)}"
                if key not in cache:
                    miss.append(int(cid))
            if miss:
                needed.append((qtype, qid, q["text"], miss, order))

    log(f"rerank cache size={len(cache)}; queries with missing scores={len(needed)}")
    if not needed:
        return cache

    # Prefer CUDA with small batch (8GB VRAM crashed at batch=64).
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"loading {RERANK_MODEL} on {device}; batch={RERANK_BATCH}")
    model = CrossEncoder(RERANK_MODEL, device=device)

    for i, (qtype, qid, qtext, miss, _order) in enumerate(needed):
        pairs = [[qtext, texts[cid]] for cid in miss]
        pred = np.asarray(model.predict(pairs, batch_size=RERANK_BATCH, show_progress_bar=False), float).reshape(-1)
        for cid, sc in zip(miss, pred):
            cache[f"{CORPUS}|{qtype}|{qid}|{int(cid)}"] = float(sc)
        if True:  # save/log every query (safer resume after crashes)
            CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
            log(f"rerank {i+1}/{len(needed)} cache={len(cache)}")
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    log(f"rerank cache done entries={len(cache)}")
    return cache


def build_records(ce: dict):
    # Ungated residual-k3: budget is K3 from the residual CSV (same as answer gen).
    kmap = {}
    kmeta = {}
    if RES_CSV.exists():
        res = pd.read_csv(RES_CSV)
        res = res[res.corpus == CORPUS]
        res["question_id"] = res["question_id"].astype(str)
        for r in res.itertuples():
            K0, K3 = int(r.K0), int(r.K3)
            kmap[(r.qtype, r.question_id)] = K3
            kmeta[(r.qtype, r.question_id)] = dict(K0=K0, K3=K3, K_gate=K3)

    pq = pd.read_parquet(DATA / CORPUS / "text_units.parquet")
    texts = pq["text"].astype(str).tolist()
    ntok = (
        pq["n_tokens"].astype(int).tolist()
        if "n_tokens" in pq.columns
        else [max(1, len(t) // 4) for t in texts]
    )
    D = norm(np.load(EMB / f"{CORPUS}_doc_emb.npy"))

    records = []
    for qtype in QTYPES:
        qs = json.loads((B / CORPUS / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(EMB / f"{CORPUS}_{qtype}_q_emb.npy"))
        for q, qe in zip(qs, Q):
            qid = str(q["id"])
            c = D @ qe
            order = np.argsort(-c)
            top350 = order[:TOP_POOL]
            scores = []
            for cid in top350:
                key = f"{CORPUS}|{qtype}|{qid}|{int(cid)}"
                if key not in ce:
                    raise KeyError(f"missing rerank score {key}")
                scores.append(ce[key])
            scores = np.asarray(scores, float)
            rr = top350[np.argsort(-scores)]

            if (qtype, qid) in kmap:
                k_res = kmap[(qtype, qid)]
            else:
                k_res = budget(residual_ksup3(D, qe, order))

            def take(k, rr=rr):
                ids = rr[: int(k)]
                chunks = [texts[int(i)] for i in ids]
                toks = int(sum(ntok[int(i)] for i in ids))
                return chunks, toks, [int(i) for i in ids]

            ch_r, tok_r, ids_r = take(k_res)
            contexts = {METHOD: (ch_r, tok_r, ids_r, k_res)}
            for m, kfix in [("fixed_10_rr", 10), ("fixed_100_rr", 100), ("fixed_300_rr", 300)]:
                contexts[m] = (*take(kfix), kfix)

            meta = kmeta.get((qtype, qid), {})
            records.append(
                dict(
                    corpus=CORPUS,
                    qtype=qtype,
                    question_id=qid,
                    question=q["text"],
                    k_residual=k_res,
                    K0=meta.get("K0"),
                    K3=meta.get("K3"),
                    K_gate=k_res,
                    scope="local" if "local" in qtype else "global",
                    contexts=contexts,
                )
            )
    log(f"usable queries={len(records)} mean_K3_used={np.mean([r['k_residual'] for r in records]):.1f} mean_K0={np.nanmean([r.get('K0') for r in records]):.1f} mean_K3={np.nanmean([r.get('K3') for r in records]):.1f}")
    return records


def run_generation(records):
    caches = {}
    for method in [METHOD] + BASELINES:
        for qtype in QTYPES:
            caches[(method, qtype)] = load_answers(method, CORPUS, qtype)

    meta_rows = []
    tasks = []
    budget_methods = [METHOD] + BASELINES
    for r in records:
        for method in budget_methods:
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
                row.update(K0=r.get("K0"), K3=r.get("K3"), K_gate=r.get("K_gate"))
            meta_rows.append(row)
            if method != METHOD:
                continue  # reuse existing fixed answers
            cache = caches[(method, r["qtype"])]
            if r["question_id"] in cache and cache[r["question_id"]].get("answer"):
                continue
            tasks.append((method, r["qtype"], r["question_id"], r["question"], k, toks, ch))

    pd.DataFrame(meta_rows).drop_duplicates(
        subset=["corpus", "qtype", "question_id", "method"]
    ).to_csv(OUT / "budget_tokens_ect_residual_k3_v2.csv", index=False)

    log(f"generation tasks={len(tasks)} (4 methods x up to 120)")
    if not tasks:
        return

    def work(t):
        method, qtype, qid, question, k, toks, chunks = t
        ans = call_gen(question, chunks)
        return method, qtype, qid, k, toks, ans

    done = 0
    with ThreadPoolExecutor(max_workers=GEN_WORKERS) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for fut in as_completed(futs):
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
                save_answers(method, CORPUS, qtype, caches[(method, qtype)])
                done += 1
                if done % 10 == 0:
                    log(f"gen {done}/{len(tasks)}")
    log(f"generation done {done}")


def run_judging(records):
    if "--resume" not in sys.argv:
        for baseline in BASELINES:
            p = judge_path(CORPUS, baseline)
            if p.exists():
                p.unlink()
                log(f"cleared {p.name}")
    for baseline in BASELINES:
        existing = load_judgments(CORPUS, baseline)
        tasks = []
        for r in records:
            qid = r["question_id"]
            if qid in existing and existing[qid].get("overall"):
                continue
            a_res = load_answers(METHOD, CORPUS, r["qtype"]).get(qid, {})
            a_base = load_answers(baseline, CORPUS, r["qtype"]).get(qid, {})
            if not a_res.get("answer") or not a_base.get("answer"):
                log(
                    f"missing answers skip {qid[:8]} res={bool(a_res.get('answer'))} base={bool(a_base.get('answer'))}"
                )
                continue
            tasks.append((r, a_res["answer"], a_base["answer"]))
        log(f"judge vs {baseline}: {len(tasks)} to run (have {len(existing)})")
        if not tasks:
            continue

        def work(item):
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
                row = fut.result()
                if row is None:
                    continue
                with _lock:
                    append_judgment(CORPUS, baseline, row)
                    done += 1
                    if done % 10 == 0:
                        log(f"judge {baseline} {done}/{len(tasks)}")
        log(f"judge {baseline} finished wrote={done}")


def summarize():
    rows = []
    for baseline in BASELINES:
        p = judge_path(CORPUS, baseline)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        log("no judgments to summarize")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "judgments_flat_ect_residual_k3_v2.csv", index=False)
    tok_path = OUT / "budget_tokens_ect_residual_k3_v2.csv"
    if not tok_path.exists():
        alt = OUT / "budget_tokens_ect.csv"
        if alt.exists():
            tok_path.write_text(alt.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            raise FileNotFoundError(tok_path)
    tok = pd.read_csv(tok_path)

    def wr(sub):
        n = len(sub)
        return ((sub["overall"] == "adaptive").sum() + 0.5 * (sub["overall"] == "TIE").sum()) / n if n else float("nan")

    lines = [
        "# ECT-QA answer quality: residual-k3 (ungated) vs fixed-10/100/300 (judge v2)",
        "",
        "Budget: residual-k3 (ungated). Judge: v2 (no Prefer-TIE).",
        "Passages: bge-reranker-v2-m3 reorder of dense top-350.",
        "",
        "## Tokens / K",
        "",
        tok.groupby("method").agg(n=("question_id", "size"), mean_k=("k", "mean"), mean_tokens=("context_tokens", "mean")).to_string(),
        "",
        "## Tokens by scope",
        "",
        tok.groupby(["method", "scope"]).agg(mean_k=("k", "mean"), mean_tokens=("context_tokens", "mean")).to_string(),
        "",
        "## Winrates (TIE=0.5)",
        "",
    ]
    for baseline, sub in df.groupby("baseline"):
        n = len(sub)
        w = int((sub["overall"] == "adaptive").sum())
        b = int((sub["overall"] == "baseline").sum())
        t = int((sub["overall"] == "TIE").sum())
        lines.append(f"### vs {baseline} (n={n})")
        lines.append(f"- residual wins={w}, baseline wins={b}, TIE={t}, winrate={wr(sub):.3f}")
        for scope, s2 in sub.groupby("scope"):
            lines.append(f"  - {scope}: wr={wr(s2):.3f} n={len(s2)} mean_k={s2['k_residual'].mean():.1f}")
        lines.append("")

    lines.append("## By qtype")
    lines.append("")
    for (baseline, qtype), sub in df.groupby(["baseline", "qtype"]):
        lines.append(
            f"- {qtype} vs {baseline}: wr={wr(sub):.3f} n={len(sub)} mean_k_res={sub['k_residual'].mean():.1f}"
        )

    (OUT / "SUMMARY_ect_residual_k3_v2.md").write_text("\n".join(lines), encoding="utf-8")
    log("\n".join(lines))


def main():
    (OUT / "run_log_ect_residual_k3_v2.txt").write_text("", encoding="utf-8")
    mode = sys.argv[1] if len(sys.argv) > 1 else "judge"
    log(f"start mode={mode} corpus={CORPUS}")
    if mode in ("all", "cache", "gen"):
        ce = fill_rerank_cache()
    else:
        ce = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    if mode == "cache":
        log("cache-only done")
        return
    records = build_records(ce)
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
                "K_gate": r.get("K_gate"),
                "question": r["question"][:200],
            }
            for r in records
        ]
    ).to_csv(OUT / "roster_ect_residual_k3_v2.csv", index=False)

    if mode in ("all", "gen"):
        run_generation(records)
    if mode in ("all", "judge"):
        run_judging(records)
        summarize()
    log("done")


if __name__ == "__main__":
    main()
