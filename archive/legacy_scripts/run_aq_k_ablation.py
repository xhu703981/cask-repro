#!/usr/bin/env python3
"""AQ gen + judge v2 for residual-k* ablation (k*=1,5) vs mainline k*=3.

Methods:
  residual_k1 <- k_budgets/per_query_k1.csv (K1) -> answers/residual_k1_rr
  residual_k5 <- k_budgets/per_query_k5.csv (K5) -> answers/residual_k5_rr

Does NOT overwrite residual_k3_rr / per_query_k3.csv.
AQ shell: dense top-350 -> bge cache -> top-K.
AQ set = residual_k3_rr answer ids (359). Prefer OpenRouter google/gemini-2.5-flash.

Usage:
  python run_aq_k_ablation.py smoke [--method residual_k1]
  python run_aq_k_ablation.py gen|judge|all [--method all|residual_k1|residual_k5]
  python run_aq_k_ablation.py summarize|significance [--backend openrouter|gemini] [--workers 4]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = _REPO
WS = _REPO
B = WS / "benchmarkqed"
OUT = WS / "results"
ANS_ROOT = OUT / "answers"
BASE_ANS = ANS_ROOT  # residual_k1_rr / residual_k5_rr sit beside residual_k3_rr
JUD_ROOT = OUT / "judgments" / "k_ablation"
RES_METHOD = "residual_k3_rr"
RES_CSV = WS / "archive" / "residual_k3" / "k_budgets" / "per_query_k3.csv"
CACHE_PATH = WS / "bge_m3_cache.json"
EMB = B / "embeddings"
DATA = WS / "data"
LOG_PATH = OUT / "run_log_k_ablation.txt"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
TOP_POOL = 350
MAX_CONTEXT_CHARS = 3_800_000
# Prefer OpenRouter for ablation judge; Gemini-direct may 402.
GEN_MODEL = "google/gemini-2.5-flash"
JUDGE_MODEL = "google/gemini-2.5-flash"
LLM_BACKEND = "openrouter"  # openrouter | gemini
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]

METHODS = {
    "residual_k1": {
        "csv": WS / "archive" / "residual_k3" / "k_budgets" / "per_query_k1.csv",
        "k_col": "K1",
        "dir": "residual_k1_rr",
    },
    "residual_k5": {
        "csv": WS / "archive" / "residual_k3" / "k_budgets" / "per_query_k5.csv",
        "k_col": "K5",
        "dir": "residual_k5_rr",
    },
}

GEN_PROMPT = (
    "Based on the following context, answer the question. Be comprehensive and "
    "specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
)

# Same JUDGE_PROMPT_V2 used in matched-budget / ap_podcast_judge_v2 (general corpus wording).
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

_lock = threading.Lock()
client: OpenAI | None = None


def setup_client(backend: str | None = None) -> OpenAI:
    global client, GEN_MODEL, JUDGE_MODEL, LLM_BACKEND
    load_dotenv(B / ".env")
    backend = (backend or LLM_BACKEND or "gemini").lower()
    LLM_BACKEND = backend
    if backend == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("missing OPENROUTER_API_KEY")
        GEN_MODEL = "google/gemini-2.5-flash"
        JUDGE_MODEL = "google/gemini-2.5-flash"
        client = OpenAI(
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            timeout=180.0,
            default_headers={
                "HTTP-Referer": "https://adaptive-k.local",
                "X-Title": "adaptive-k residual-k ablation",
            },
        )
        log("LLM backend=openrouter model=google/gemini-2.5-flash")
    elif backend == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("missing GEMINI_API_KEY")
        GEN_MODEL = "gemini-2.5-flash"
        JUDGE_MODEL = "gemini-2.5-flash"
        client = OpenAI(
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=180.0,
        )
        log("LLM backend=gemini model=gemini-2.5-flash")
    else:
        raise RuntimeError(f"unknown backend {backend}")
    return client


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def aq_ids() -> dict[tuple[str, str], set[str]]:
    """(corpus, qtype) -> set of question_ids in residual answers."""
    out: dict[tuple[str, str], set[str]] = {}
    for corpus in CORPORA:
        for qtype in QTYPES:
            p = ANS_ROOT / RES_METHOD / corpus / f"{qtype}.json"
            if not p.exists():
                out[(corpus, qtype)] = set()
                continue
            out[(corpus, qtype)] = {
                str(a["question_id"]) for a in json.loads(p.read_text(encoding="utf-8"))
            }
    return out


def load_answers(method_dir: str, corpus: str, qtype: str, *, residual: bool = False) -> dict:
    root = ANS_ROOT / RES_METHOD if residual else BASE_ANS / method_dir
    p = root / corpus / f"{qtype}.json"
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


def save_answers(method_dir: str, corpus: str, qtype: str, cache: dict) -> None:
    p = BASE_ANS / method_dir / corpus / f"{qtype}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(list(cache.values()), indent=2, ensure_ascii=False), encoding="utf-8")


def judge_path(corpus: str, method_dir: str) -> Path:
    JUD_ROOT.mkdir(parents=True, exist_ok=True)
    return JUD_ROOT / f"{corpus}__{RES_METHOD}__vs__{method_dir}__judge_v2.jsonl"


def load_judgments(corpus: str, method_dir: str) -> dict:
    p = judge_path(corpus, method_dir)
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["question_id"])] = row
    return out


def append_judgment(corpus: str, method_dir: str, row: dict) -> None:
    with judge_path(corpus, method_dir).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def call_gen(question: str, chunks: list[str]) -> str:
    assert client is not None
    context = "\n\n---\n\n".join(chunks)[:MAX_CONTEXT_CHARS]
    last = None
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=GEN_MODEL,
                temperature=0.0,
                max_tokens=8192,
                messages=[
                    {
                        "role": "user",
                        "content": GEN_PROMPT.format(context=context, question=question),
                    }
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last = e
            msg = str(e)
            if (
                "402" in msg
                or "prepayment credits are depleted" in msg.lower()
                or "Key limit exceeded" in msg
                or ("403" in msg and "limit" in msg.lower())
                or "RESOURCE_EXHAUSTED" in msg
            ):
                raise RuntimeError(f"Billing/quota/key-limit error: {msg[:300]}") from e
            m = re.search(r"retry in ([\d.]+)s", msg, flags=re.I) or re.search(
                r"try again in ([\d.]+)s", msg, flags=re.I
            )
            wait = float(m.group(1)) + 2 if m else 5 * (attempt + 1)
            wait = min(max(wait, 5), 120)
            log(f"gen retry {attempt+1}/6 wait={wait:.0f}s: {msg[:160]}")
            time.sleep(wait)
    raise RuntimeError(f"generation failed: {last}")


def parse_judge(text: str) -> dict | None:
    text = text.strip()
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
    assert client is not None
    a = (a or "")[:12000]
    b = (b or "")[:12000]
    last = None
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0.0,
                max_tokens=8192,
                messages=[
                    {
                        "role": "user",
                        "content": JUDGE_PROMPT.format(
                            question=question, answer_a=a, answer_b=b
                        ),
                    }
                ],
            )
            parsed = parse_judge(resp.choices[0].message.content or "")
            if parsed:
                return parsed
            last = RuntimeError(
                "parse failed: " + (resp.choices[0].message.content or "")[:300]
            )
        except Exception as e:
            last = e
            msg = str(e)
            if (
                "402" in msg
                or "prepayment credits are depleted" in msg.lower()
                or "Key limit exceeded" in msg
                or ("403" in msg and "limit" in msg.lower())
                or "RESOURCE_EXHAUSTED" in msg
            ):
                raise RuntimeError(f"Billing/quota/key-limit error (judge): {msg[:300]}") from e
            m = re.search(r"try again in ([\d.]+)s", msg)
            time.sleep(min(float(m.group(1)), 45) if m else 5 * (attempt + 1))
            continue
        time.sleep(2 * (attempt + 1))
    if last is not None:
        log(f"judge failed: {type(last).__name__}: {str(last)[:240]}")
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


def load_kmap(method: str) -> dict[tuple[str, str, str], dict]:
    cfg = METHODS[method]
    df = pd.read_csv(cfg["csv"])
    df["question_id"] = df["question_id"].astype(str)
    k_col = cfg["k_col"]
    out = {}
    for _, d in df.iterrows():
        key = (str(d["corpus"]), str(d["qtype"]), str(d["question_id"]))
        k = int(d[k_col])
        k = max(1, min(k, TOP_POOL))
        meta = {"k": k}
        if method == "self_route":
            meta["escalated"] = int(d.get("escalated", 0) or 0)
            meta["route_decision"] = d.get("route_decision")
            meta["seed_k"] = int(d.get("seed_k", 10) or 10)
            meta["full_k"] = int(d.get("full_k", 300) or 300)
            meta["route_prompt_tokens"] = d.get("prompt_tokens")
            meta["route_completion_tokens"] = d.get("completion_tokens")
            meta["route_total_tokens"] = d.get("total_tokens")
        out[key] = meta
    return out


def build_contexts(
    method: str,
    ce: dict,
    ids: dict[tuple[str, str], set[str]],
    *,
    smoke: tuple[str, str, str] | None = None,
) -> list[dict]:
    """smoke = (corpus, qtype, question_id) to build a single record."""
    kmap = load_kmap(method)
    method_dir = METHODS[method]["dir"]
    records = []
    missing_scores = 0
    missing_k = 0

    corpora = [smoke[0]] if smoke else CORPORA
    for corpus in corpora:
        pq = pd.read_parquet(DATA / corpus / "text_units.parquet")
        texts = pq["text"].astype(str).tolist()
        ntok = (
            pq["n_tokens"].astype(int).tolist()
            if "n_tokens" in pq.columns
            else [max(1, len(t) // 4) for t in texts]
        )
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        qtypes = [smoke[1]] if smoke else QTYPES
        for qtype in qtypes:
            qs = json.loads(
                (B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8")
            )
            Q = norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            keep = ids.get((corpus, qtype), set())
            for q, qe in zip(qs, Q):
                qid = str(q["id"])
                if smoke and qid != smoke[2]:
                    continue
                if qid not in keep:
                    continue
                meta = kmap.get((corpus, qtype, qid))
                if meta is None:
                    missing_k += 1
                    continue
                k = int(meta["k"])
                order = np.argsort(-(D @ qe))
                top350 = order[:TOP_POOL]
                scores = []
                for cid in top350:
                    key = f"{corpus}|{qtype}|{qid}|{int(cid)}"
                    if key not in ce:
                        missing_scores += 1
                        scores.append(-1e9)
                    else:
                        scores.append(ce[key])
                scores = np.asarray(scores, float)
                rr = top350[np.argsort(-scores)]
                ids_sel = rr[:k]
                chunks = [texts[int(i)] for i in ids_sel]
                toks = int(sum(ntok[int(i)] for i in ids_sel))
                rec = dict(
                    corpus=corpus,
                    qtype=qtype,
                    question_id=qid,
                    question=q["text"],
                    scope="local" if "local" in qtype else "global",
                    method=method_dir,
                    k=k,
                    chunks=chunks,
                    context_tokens=toks,
                )
                if method == "self_route":
                    rec["escalated"] = meta.get("escalated")
                    rec["route_decision"] = meta.get("route_decision")
                    rec["seed_k"] = meta.get("seed_k")
                    rec["full_k"] = meta.get("full_k")
                    rec["route_prompt_tokens"] = meta.get("route_prompt_tokens")
                    rec["route_completion_tokens"] = meta.get("route_completion_tokens")
                    rec["route_total_tokens"] = meta.get("route_total_tokens")
                records.append(rec)
                if smoke:
                    break
            if smoke and records:
                break
        if smoke and records:
            break

    if missing_scores:
        log(f"WARN {method}: {missing_scores} missing rerank score keys")
    if missing_k:
        log(f"WARN {method}: {missing_k} AQ ids missing from K CSV")
    log(f"{method}: {len(records)} contexts ready")
    return records


def run_generation(method: str, records: list[dict], workers: int) -> None:
    method_dir = METHODS[method]["dir"]
    caches: dict[tuple[str, str], dict] = {}
    for r in records:
        key = (r["corpus"], r["qtype"])
        if key not in caches:
            caches[key] = load_answers(method_dir, r["corpus"], r["qtype"])

    tasks = []
    for r in records:
        cache = caches[(r["corpus"], r["qtype"])]
        if r["question_id"] in cache and cache[r["question_id"]].get("answer"):
            continue
        tasks.append(r)

    log(f"{method}: generation tasks={len(tasks)} (reuse={len(records)-len(tasks)})")
    if not tasks:
        return

    def work(r):
        ans = call_gen(r["question"], r["chunks"])
        return r, ans

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in tasks]
        for fut in as_completed(futs):
            r, ans = fut.result()
            if not ans:
                raise RuntimeError(
                    f"empty answer {r['corpus']}/{r['qtype']}/{r['question_id']}"
                )
            row = dict(
                question_id=r["question_id"],
                method=method_dir,
                k=r["k"],
                context_tokens=r["context_tokens"],
                answer=ans,
            )
            if method == "self_route":
                row["escalated"] = r.get("escalated")
                row["route_decision"] = r.get("route_decision")
                row["seed_k"] = r.get("seed_k")
                row["full_k"] = r.get("full_k")
                row["route_prompt_tokens"] = r.get("route_prompt_tokens")
                row["route_completion_tokens"] = r.get("route_completion_tokens")
                row["route_total_tokens"] = r.get("route_total_tokens")
            with _lock:
                caches[(r["corpus"], r["qtype"])][r["question_id"]] = row
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    for (c, qt), cache in caches.items():
                        save_answers(method_dir, c, qt, cache)
                    log(f"{method}: gen {done}/{len(tasks)}")
    for (c, qt), cache in caches.items():
        save_answers(method_dir, c, qt, cache)
    log(f"{method}: generation done wrote={done}")


def residual_kmap() -> dict[tuple[str, str, str], int]:
    if not RES_CSV.exists():
        return {}
    res = pd.read_csv(RES_CSV)
    res["question_id"] = res["question_id"].astype(str)
    out = {}
    for r in res.itertuples():
        out[(r.corpus, r.qtype, str(r.question_id))] = int(r.K3)
    return out


def run_judge(method: str, workers: int, *, smoke_qid: str | None = None) -> None:
    method_dir = METHODS[method]["dir"]
    kmap = residual_kmap()
    for corpus in CORPORA:
        existing = load_judgments(corpus, method_dir)
        tasks = []
        for qtype in QTYPES:
            adapt = load_answers(RES_METHOD, corpus, qtype, residual=True)
            base = load_answers(method_dir, corpus, qtype)
            qs = {
                str(q["id"]): q["text"]
                for q in json.loads(
                    (B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8")
                )
            }
            for qid, arow in adapt.items():
                if smoke_qid and qid != smoke_qid:
                    continue
                if qid in existing and existing[qid].get("overall"):
                    continue
                brow = base.get(qid)
                if not brow or not arow.get("answer") or not brow.get("answer"):
                    continue
                tasks.append(
                    dict(
                        qtype=qtype,
                        question_id=qid,
                        question=qs.get(qid, ""),
                        a=arow["answer"],
                        b=brow["answer"],
                        k_residual=kmap.get(
                            (corpus, qtype, qid), arow.get("k")
                        ),
                        k_baseline=brow.get("k"),
                        scope="local" if "local" in qtype else "global",
                    )
                )
        log(
            f"{method}/{corpus}: judge tasks={len(tasks)} existing={len(existing)}"
        )
        if not tasks:
            continue

        def work(t, corpus=corpus):
            fwd = call_judge(t["question"], t["a"], t["b"])
            rev = call_judge(t["question"], t["b"], t["a"])
            if not fwd or not rev:
                return None
            resolved = resolve_pair(fwd, rev)
            return dict(
                question_id=t["question_id"],
                corpus=corpus,
                qtype=t["qtype"],
                scope=t["scope"],
                baseline=method_dir,
                overall=resolved["overall"],
                per_criterion=resolved["per_criterion"],
                counts=resolved["counts"],
                k_residual=t["k_residual"],
                k_baseline=t["k_baseline"],
            )

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, t) for t in tasks]
            for fut in as_completed(futs):
                row = fut.result()
                if row is None:
                    log("judge returned None; skipping")
                    continue
                with _lock:
                    append_judgment(corpus, method_dir, row)
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    log(f"{method}/{corpus}: judged {done}/{len(tasks)}")


def collect_token_rows(methods: list[str]) -> pd.DataFrame:
    rows = []
    # residual
    for corpus in CORPORA:
        for qtype in QTYPES:
            for a in load_answers(RES_METHOD, corpus, qtype, residual=True).values():
                rows.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        question_id=str(a["question_id"]),
                        method=RES_METHOD,
                        k=a.get("k"),
                        context_tokens=a.get("context_tokens"),
                        scope="local" if "local" in qtype else "global",
                    )
                )
    for method in methods:
        method_dir = METHODS[method]["dir"]
        for corpus in CORPORA:
            for qtype in QTYPES:
                for a in load_answers(method_dir, corpus, qtype).values():
                    row = dict(
                        corpus=corpus,
                        qtype=qtype,
                        question_id=str(a["question_id"]),
                        method=method_dir,
                        k=a.get("k"),
                        context_tokens=a.get("context_tokens"),
                        scope="local" if "local" in qtype else "global",
                    )
                    if method == "self_route":
                        row["escalated"] = a.get("escalated")
                        row["route_total_tokens"] = a.get("route_total_tokens")
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize(methods: list[str]) -> None:
    rows = []
    for method in methods:
        method_dir = METHODS[method]["dir"]
        for corpus in CORPORA:
            p = judge_path(corpus, method_dir)
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    tok = collect_token_rows(methods)
    tok.to_csv(OUT / "budget_tokens_k_ablation.csv", index=False)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "judgments_flat_k_ablation_judge_v2.csv", index=False)
    else:
        df = pd.DataFrame()

    # summary table CSV
    summary_rows = []
    lines = [
        "# residual-k* ablation: k*=3 vs k*=1 / k*=5 (AQ judge v2)",
        "",
        "AQ shell: dense top-350 → bge-reranker-v2-m3 (cache) → top-K from method CSV.",
        "Gen/judge model: gemini-2.5-flash (Gemini API; same family as residual mainline AQ).",
        "Judge: JUDGE_PROMPT_V2 (no Prefer-TIE bias); overall TIE=0.5 in winrate.",
        "AQ set = residual_k3_rr answer ids (359; podcast missing 1 activity_global).",
        "Self-Route: single final answer at effective_K; escalate/route tokens from K CSV metadata (not re-billed).",
        "",
        "| Method | Corpus | n | mean_K | mean_tokens | wr_residual (TIE=0.5) | wr_baseline | W/L/T |",
        "|--------|--------|---|--------|-------------|------------------------|-------------|-------|",
    ]

    all_methods = [RES_METHOD] + [METHODS[m]["dir"] for m in methods]
    for method in methods:
        method_dir = METHODS[method]["dir"]
        for corpus in CORPORA + ["ALL"]:
            if corpus == "ALL":
                sub = df[df.baseline == method_dir] if len(df) else df
                tsub = tok[tok.method == method_dir] if len(tok) else tok
                tres = tok[tok.method == RES_METHOD] if len(tok) else tok
            else:
                sub = (
                    df[(df.baseline == method_dir) & (df.corpus == corpus)]
                    if len(df)
                    else df
                )
                tsub = (
                    tok[(tok.method == method_dir) & (tok.corpus == corpus)]
                    if len(tok)
                    else tok
                )
                tres = (
                    tok[(tok.method == RES_METHOD) & (tok.corpus == corpus)]
                    if len(tok)
                    else tok
                )
            n_ans = len(tsub)
            mean_k = float(tsub["k"].mean()) if n_ans else float("nan")
            mean_tok = (
                float(tsub["context_tokens"].mean()) if n_ans else float("nan")
            )
            if len(sub) == 0:
                wr_r = wr_b = float("nan")
                w = l = t = 0
                n_j = 0
            else:
                n_j = len(sub)
                w = int((sub.overall == "adaptive").sum())
                l = int((sub.overall == "baseline").sum())
                t = int((sub.overall == "TIE").sum())
                wr_r = (w + 0.5 * t) / n_j
                wr_b = (l + 0.5 * t) / n_j
            mean_k_res = float(tres["k"].mean()) if len(tres) else float("nan")
            mean_tok_res = (
                float(tres["context_tokens"].mean()) if len(tres) else float("nan")
            )
            lines.append(
                f"| {method_dir} | {corpus} | {n_j or n_ans} | {mean_k:.1f} | {mean_tok:.0f} | "
                f"{wr_r:.3f} | {wr_b:.3f} | {w}/{l}/{t} |"
            )
            summary_rows.append(
                dict(
                    method=method_dir,
                    corpus=corpus,
                    n_judged=n_j,
                    n_answers=n_ans,
                    mean_K=mean_k,
                    mean_tokens=mean_tok,
                    mean_K_residual=mean_k_res,
                    mean_tokens_residual=mean_tok_res,
                    wr_residual=wr_r,
                    wr_baseline=wr_b,
                    wins_residual=w,
                    wins_baseline=l,
                    ties=t,
                )
            )

    # residual overall token/K block
    lines += ["", "## Residual-k3 AQ budget (reference)", ""]
    for corpus in CORPORA + ["ALL"]:
        tres = (
            tok[tok.method == RES_METHOD]
            if corpus == "ALL"
            else tok[(tok.method == RES_METHOD) & (tok.corpus == corpus)]
        )
        if len(tres) == 0:
            continue
        lines.append(
            f"- {corpus}: n={len(tres)} mean_K={tres['k'].mean():.1f} "
            f"mean_tokens={tres['context_tokens'].mean():.0f}"
        )

    # self-route routing token note
    if "self_route" in methods:
        sr = tok[tok.method == "self_route"]
        lines += [
            "",
            "## Self-Route routing tokens (from K CSV; not answer-gen bill)",
            "",
        ]
        if "route_total_tokens" in sr.columns and sr["route_total_tokens"].notna().any():
            # reload from answers for route tokens
            rt = []
            for corpus in CORPORA:
                for qtype in QTYPES:
                    for a in load_answers("self_route", corpus, qtype).values():
                        if a.get("route_total_tokens") is not None:
                            rt.append(
                                dict(
                                    corpus=corpus,
                                    escalated=a.get("escalated"),
                                    route_total_tokens=a.get("route_total_tokens"),
                                )
                            )
            if rt:
                rdf = pd.DataFrame(rt)
                lines.append(
                    f"- mean route_total_tokens={rdf['route_total_tokens'].astype(float).mean():.0f} "
                    f"(n={len(rdf)}); escalate_rate="
                    f"{rdf['escalated'].astype(float).mean():.3f}"
                )
            else:
                # from CSV directly
                sdf = pd.read_csv(METHODS["self_route"]["csv"])
                ids = aq_ids()
                keep = []
                for r in sdf.itertuples():
                    if str(r.question_id) in ids.get((r.corpus, r.qtype), set()):
                        keep.append(r)
                if keep:
                    kd = pd.DataFrame(keep)
                    lines.append(
                        f"- from CSV: mean total_tokens={kd.total_tokens.mean():.0f} "
                        f"escalate_rate={kd.escalated.mean():.3f} (n={len(kd)})"
                    )

    lines += [
        "",
        "## Paths",
        f"- answers: `{BASE_ANS}`",
        f"- judgments: `{JUD_ROOT}`",
        f"- flat judgments CSV: `{OUT / 'judgments_flat_k_ablation_judge_v2.csv'}`",
        f"- tokens CSV: `{OUT / 'budget_tokens_k_ablation.csv'}`",
        "",
        "Numbers reported plainly; not paper-ready spin.",
    ]
    md = "\n".join(lines) + "\n"
    (OUT / "SUMMARY_k_ablation_aq.md").write_text(md, encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(
        OUT / "SUMMARY_k_ablation_aq.csv", index=False
    )
    log("wrote SUMMARY_k_ablation_aq.md / .csv")
    print(md, flush=True)



def run_significance(methods: list[str]) -> None:
    """Bootstrap B=10000 for wr and tokens: residual_k3 vs residual_k1/k5."""
    try:
        from scipy import stats as scipy_stats
    except ImportError:
        scipy_stats = None

    SEED = 20260925
    N_BOOT = 10000
    RNG = np.random.default_rng(SEED)

    flat_p = OUT / "judgments_flat_k_ablation_judge_v2.csv"
    tok_p = OUT / "budget_tokens_k_ablation.csv"
    if not flat_p.exists() or not tok_p.exists():
        summarize(methods)
    if not flat_p.exists():
        log("significance: no judgments yet; writing K-only results SUMMARY")
        ksrc = WS / "archive" / "residual_k3" / "k_budgets" / "SUMMARY_k_ablation.md"
        kcsv = WS / "archive" / "residual_k3" / "k_budgets" / "SUMMARY_k_ablation.csv"
        lines = [
            "# Residual-k* sensitivity / ablation (K-only; AQ pending)",
            "",
            "AQ gen/judge not completed. K budgets emitted; k*=3 verified against mainline CSV.",
            "",
        ]
        if ksrc.exists():
            lines.append(ksrc.read_text(encoding="utf-8"))
        (OUT / "SUMMARY_k_ablation.md").write_text("\n".join(lines), encoding="utf-8")
        if kcsv.exists():
            pd.read_csv(kcsv).to_csv(OUT / "SUMMARY_k_ablation.csv", index=False)
        return

    jud = pd.read_csv(flat_p)
    jud["question_id"] = jud["question_id"].astype(str)
    if "scope" not in jud.columns or jud["scope"].isna().any():
        jud["scope"] = jud["qtype"].map(lambda q: "local" if "local" in str(q) else "global")
    tok = pd.read_csv(tok_p)
    tok["question_id"] = tok["question_id"].astype(str)

    def wr_scores(overall: pd.Series) -> np.ndarray:
        m = {"adaptive": 1.0, "TIE": 0.5, "baseline": 0.0}
        return overall.map(m).astype(float).to_numpy()

    def bootstrap_mean_ci(x: np.ndarray):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return (float("nan"), float("nan"), float("nan"))
        n = len(x)
        means = np.empty(N_BOOT)
        for i in range(N_BOOT):
            means[i] = float(RNG.choice(x, size=n, replace=True).mean())
        lo, hi = np.quantile(means, [0.025, 0.975])
        return float(x.mean()), float(lo), float(hi)

    def bootstrap_p_vs_half(scores: np.ndarray) -> float:
        x = np.asarray(scores, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return float("nan")
        n = len(x)
        obs = float(x.mean())
        x0 = x - obs + 0.5
        means = np.empty(N_BOOT)
        for i in range(N_BOOT):
            means[i] = float(RNG.choice(x0, size=n, replace=True).mean())
        extreme = np.abs(means - 0.5) >= abs(obs - 0.5)
        return float(min(1.0, (extreme.sum() + 1) / (N_BOOT + 1)))

    def wilcoxon_p(diffs: np.ndarray) -> float:
        diffs = np.asarray(diffs, dtype=float)
        diffs = diffs[np.isfinite(diffs)]
        diffs = diffs[diffs != 0]
        if len(diffs) < 5 or scipy_stats is None:
            return float("nan")
        try:
            return float(scipy_stats.wilcoxon(diffs, alternative="two-sided").pvalue)
        except ValueError:
            return float("nan")

    residual = tok[tok.method == RES_METHOD][
        ["corpus", "question_id", "scope", "k", "context_tokens"]
    ].rename(columns={"k": "k_residual", "context_tokens": "tok_residual"})

    rows = []
    for method in methods:
        method_dir = METHODS[method]["dir"]
        j_base = jud[jud.baseline == method_dir].copy() if "baseline" in jud.columns else jud.copy()
        base = tok[tok.method == method_dir][
            ["corpus", "question_id", "k", "context_tokens"]
        ].rename(columns={"k": "k_baseline", "context_tokens": "tok_baseline"})
        pair_all = residual.merge(base, on=["corpus", "question_id"], how="inner") if len(residual) and len(base) else pd.DataFrame()

        for corpus in CORPORA + ["ALL"]:
            j = j_base if corpus == "ALL" else j_base[j_base.corpus == corpus]
            if len(j) == 0:
                continue
            scores = wr_scores(j["overall"])
            wr, wr_lo, wr_hi = bootstrap_mean_ci(scores)
            p_boot = bootstrap_p_vs_half(scores)
            wins = int((j.overall == "adaptive").sum())
            losses = int((j.overall == "baseline").sum())
            ties = int((j.overall == "TIE").sum())
            row = dict(
                corpus=corpus, vs=method_dir, n=len(j), wins=wins, losses=losses, ties=ties,
                mean_K=float("nan"), mean_K_abl=float("nan"),
                mean_tokens=float("nan"), mean_tokens_abl=float("nan"),
                wr_k3_vs_abl=wr, wr_ci_lo=wr_lo, wr_ci_hi=wr_hi, p_boot_vs_0_5=p_boot,
                delta_tok=float("nan"), delta_tok_ci_lo=float("nan"), delta_tok_ci_hi=float("nan"),
                wilcoxon_p_delta_tok=float("nan"),
            )
            if len(pair_all):
                pair = pair_all if corpus == "ALL" else pair_all[pair_all.corpus == corpus]
                ids = set(j.question_id.astype(str))
                t = pair[pair.question_id.astype(str).isin(ids)].drop_duplicates("question_id")
                if len(t):
                    d = (t["tok_residual"] - t["tok_baseline"]).to_numpy(dtype=float)
                    mean_d, d_lo, d_hi = bootstrap_mean_ci(d)
                    row.update(
                        mean_K=float(np.nanmean(t["k_residual"])),
                        mean_K_abl=float(np.nanmean(t["k_baseline"])),
                        mean_tokens=float(np.nanmean(t["tok_residual"])),
                        mean_tokens_abl=float(np.nanmean(t["tok_baseline"])),
                        delta_tok=mean_d, delta_tok_ci_lo=d_lo, delta_tok_ci_hi=d_hi,
                        wilcoxon_p_delta_tok=wilcoxon_p(d),
                    )
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "SUMMARY_k_ablation.csv", index=False)

    def fmt_p(p):
        if not np.isfinite(p):
            return "-"
        if p < 1e-3:
            return f"{p:.2e}"
        return f"{p:.4f}"

    lines = [
        "# Residual-k* sensitivity / ablation (k* in {1,3,5})",
        "",
        "Mainline: **k*=3** (`residual_k3_rr`). Ablation AQ: `residual_k1_rr`, `residual_k5_rr`.",
        "Ungated residual-k; AQ = dense top-350 -> bge -> top-K. Same GEN prompt/model family.",
        f"Judge v2 via `{LLM_BACKEND}` / `{JUDGE_MODEL}`.",
        f"Bootstrap B={N_BOOT}, seed={SEED}. Score: k3=1, TIE=0.5, ablation=0. wr>0.5 => k*=3 preferred.",
        "delta_tok = tok_k3 - tok_ablation (negative => k3 cheaper).",
        "",
        "## Primary: wr(k3 vs k1) and wr(k3 vs k5)",
        "",
        "| corpus | vs | n | mean_K | mean_K_abl | mean_tok | mean_tok_abl | wr(k3) [95% CI] | p_boot | W/L/T | delta_tok [95% CI] | Wilcoxon p |",
        "|--------|----|---|--------|------------|----------|--------------|-----------------|--------|-------|--------------------|------------|",
    ]
    for r in rows:
        lines.append(
            "| {corpus} | {vs} | {n} | {mk:.1f} | {mka:.1f} | {tk:.0f} | {ta:.0f} | "
            "{wr:.3f} [{lo:.3f},{hi:.3f}] | {p} | {w}/{l}/{t} | "
            "{dt:.0f} [{dlo:.0f},{dhi:.0f}] | {wp} |".format(
                corpus=r["corpus"], vs=r["vs"], n=r["n"],
                mk=r["mean_K"], mka=r["mean_K_abl"], tk=r["mean_tokens"], ta=r["mean_tokens_abl"],
                wr=r["wr_k3_vs_abl"], lo=r["wr_ci_lo"], hi=r["wr_ci_hi"],
                p=fmt_p(r["p_boot_vs_0_5"]), w=r["wins"], l=r["losses"], t=r["ties"],
                dt=r["delta_tok"], dlo=r["delta_tok_ci_lo"], dhi=r["delta_tok_ci_hi"],
                wp=fmt_p(r["wilcoxon_p_delta_tok"]),
            ).replace("nan", "-")
        )

    ksum = WS / "archive" / "residual_k3" / "k_budgets" / "SUMMARY_k_ablation.csv"
    if ksum.exists():
        lines += ["", "## K budget ablation (from k_budgets)", ""]
        kd = pd.read_csv(ksum)
        lines.append("| corpus | k* | n | mean_K | median_K | clip@300 |")
        lines.append("|--------|----|---|--------|----------|----------|")
        for _, x in kd.iterrows():
            lines.append(
                f"| {x['corpus']} | {int(x['kstar'])} | {int(x['n'])} | {x['mean_K']:.2f} | "
                f"{x['median_K']:.1f} | {x['clip300_rate']:.3f} |"
            )

    lines += [
        "",
        "## Paths",
        "",
        "- `k_budgets/per_query_k1.csv`, `per_query_k5.csv` (k3 unchanged)",
        "- `k_budgets/SUMMARY_k_ablation.md`",
        "- `results/answers/residual_k1_rr/`, `residual_k5_rr/`",
        "- `results/judgments/k_ablation/`",
        "- `results/SUMMARY_k_ablation.md` / `.csv`",
        "",
        f"Judge backend this run: `{LLM_BACKEND}` model=`{JUDGE_MODEL}`.",
        "",
    ]
    (OUT / "SUMMARY_k_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote {OUT / 'SUMMARY_k_ablation.md'} and SUMMARY_k_ablation.csv")



def resolve_methods(arg: str) -> list[str]:
    if arg == "all":
        return list(METHODS.keys())
    if arg not in METHODS:
        raise SystemExit(f"unknown method {arg}; choose from {list(METHODS)+['all']}")
    return [arg]


def pick_smoke_qid(ids: dict) -> tuple[str, str, str]:
    """Prefer ap_news/data_local first residual id."""
    corpus, qtype = "ap_news", "data_local"
    s = sorted(ids.get((corpus, qtype), []))
    if not s:
        for c in CORPORA:
            for qt in QTYPES:
                s2 = sorted(ids.get((c, qt), []))
                if s2:
                    return c, qt, s2[0]
        raise RuntimeError("no AQ ids")
    return corpus, qtype, s[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "mode",
        choices=["smoke", "gen", "judge", "all", "summarize", "significance"],
        help="pipeline mode",
    )
    ap.add_argument("--method", default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--corpus", default=None, help="optional corpus filter for gen/judge")
    ap.add_argument("--backend", default="openrouter", choices=["gemini", "openrouter"],
                    help="LLM API backend (default gemini after OpenRouter key-limit)")
    args = ap.parse_args()

    BASE_ANS.mkdir(parents=True, exist_ok=True)
    JUD_ROOT.mkdir(parents=True, exist_ok=True)

    methods = resolve_methods(args.method)
    log(f"=== k-ablation AQ mode={args.mode} methods={methods} workers={args.workers} ===")

    if args.mode == "summarize":
        summarize(methods)
        return

    if args.mode == "significance":
        summarize(methods)
        run_significance(methods)
        return

    setup_client(args.backend)
    ids = aq_ids()
    n_ids = sum(len(v) for v in ids.values())
    log(f"AQ ids={n_ids}")
    ce = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    log(f"rerank cache entries={len(ce)}")

    if args.mode == "smoke":
        methods = methods[:1]
        smoke = pick_smoke_qid(ids)
        log(f"SMOKE {methods[0]} {smoke}")
        records = build_contexts(methods[0], ce, ids, smoke=smoke)
        run_generation(methods[0], records, workers=1)
        run_judge(methods[0], workers=1, smoke_qid=smoke[2])
        summarize(methods)
        log("=== smoke done ===")
        return

    if args.mode in ("gen", "all"):
        for method in methods:
            records = build_contexts(method, ce, ids)
            if args.corpus:
                records = [r for r in records if r["corpus"] == args.corpus]
            run_generation(method, records, workers=args.workers)

    if args.mode in ("judge", "all"):
        for method in methods:
            run_judge(method, workers=args.workers)

    summarize(methods)
    if args.mode == "all":
        run_significance(methods)
    log("=== k-ablation AQ done ===")


if __name__ == "__main__":
    main()
