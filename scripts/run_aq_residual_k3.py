#!/usr/bin/env python3
"""Answer quality: residual-k3 budget vs fixed-10 / fixed-100 (reranker contexts).

Reuses existing fixed_10_rr / fixed_100_rr answers from answer_quality_rr/.
Only generates residual_k3_rr answers; judges residual vs each fixed baseline.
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
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k")
WS = ROOT / "residual_k3_workspace"
B = WS / "benchmarkqed"
OUT = WS / "results"
OLD_ANS = OUT / "answers"
RES_CSV = WS / "k_budgets" / "per_query_k3.csv"
CACHE_PATH = WS / "bge_m3_cache.json"

OUT.mkdir(parents=True, exist_ok=True)
ANS = OUT / "answers"
JUD = OUT / "judgments"
ANS.mkdir(exist_ok=True)
JUD.mkdir(exist_ok=True)

load_dotenv(B / ".env")
EMB = B / "embeddings"
DATA = WS / "data"
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
CORPORA = ["ap_news", "podcast"]
GEN_MODEL = "gemini-2.5-flash"
JUDGE_MODEL = "gemini-2.5-flash"
METHOD = "residual_k3_rr"
BASELINES = ["fixed_10_rr", "fixed_100_rr"]
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]
MAX_CONTEXT_CHARS = 3_800_000
GEN_WORKERS = 4
JUDGE_WORKERS = 4

client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=180.0,
)
_lock = threading.Lock()

GEN_PROMPT = (
    "Based on the following context, answer the question. Be comprehensive and "
    "specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
)

JUDGE_PROMPT = """\
You are comparing two answers to the same question.

Judge ONLY substantive content (facts, coverage of distinct aspects, correctness relative to the question).
Do NOT score length, style, repetition, or padding.

IMPORTANT CALIBRATION: Prefer TIE unless one answer is CLEARLY better in substance.
If the difference is minor, stylistic, or uncertain, choose TIE.
Only pick A or B when there is a clear meaningful gap a careful reader would notice.

Question: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Return ONLY a compact JSON object with exactly these keys and values A, B, or TIE (no reasons, no markdown):
{{"comprehensiveness":"TIE","diversity":"TIE","empowerment":"TIE","relevance":"TIE"}}
"""


def log(msg: str) -> None:
    print(msg, flush=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def ans_path_new(method: str, corpus: str, qtype: str) -> Path:
    return ANS / method / corpus / f"{qtype}.json"


def ans_path_old(method: str, corpus: str, qtype: str) -> Path:
    return OLD_ANS / method / corpus / f"{qtype}.json"


def load_answers(method: str, corpus: str, qtype: str) -> dict:
    # residual from new OUT; fixed from old cache
    p = ans_path_new(method, corpus, qtype) if method == METHOD else ans_path_old(method, corpus, qtype)
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


def save_answers(method: str, corpus: str, qtype: str, cache: dict) -> None:
    p = ans_path_new(method, corpus, qtype)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(list(cache.values()), indent=2, ensure_ascii=False), encoding="utf-8")


def judge_path(corpus: str, baseline: str) -> Path:
    return JUD / f"{corpus}__{METHOD}__vs__{baseline}.jsonl"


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
            if "402" in msg or "prepayment credits are depleted" in msg.lower() or "RESOURCE_EXHAUSTED" in msg:
                raise RuntimeError(f"Billing/quota error, stop generation: {msg[:300]}") from e
            m = re.search(r"try again in ([\d.]+)s", msg)
            time.sleep(min(float(m.group(1)), 45) if m else 5 * (attempt + 1))
    raise RuntimeError(f"generation failed after retries: {last}")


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


def build_records():
    res = pd.read_csv(RES_CSV)
    res["question_id"] = res["question_id"].astype(str)
    kmap = {(r.corpus, r.qtype, str(r.question_id)): int(r.K3) for r in res.itertuples()}
    ce = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    qids = set()
    for k in ce:
        corpus, qtype, qid, _ = k.split("|", 3)
        qids.add((corpus, qtype, qid))

    texts, ntok = {}, {}
    for corpus in CORPORA:
        pq = pd.read_parquet(DATA / ("ap_news" if corpus == "ap_news" else "podcast") / "text_units.parquet")
        texts[corpus] = pq["text"].astype(str).tolist()
        ntok[corpus] = (
            pq["n_tokens"].astype(int).tolist()
            if "n_tokens" in pq.columns
            else [max(1, len(t) // 4) for t in texts[corpus]]
        )

    records = []
    for corpus in CORPORA:
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        for qtype in QTYPES:
            qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            Q = norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            for q, qe in zip(qs, Q):
                qid = str(q["id"])
                if (corpus, qtype, qid) not in qids:
                    continue
                if (corpus, qtype, qid) not in kmap:
                    continue
                k_res = kmap[(corpus, qtype, qid)]
                c = D @ qe
                order = np.argsort(-c)
                top350 = order[:350]
                scores = np.array([ce[f"{corpus}|{qtype}|{qid}|{int(cid)}"] for cid in top350], float)
                rr = top350[np.argsort(-scores)]

                def take(k):
                    ids = rr[: int(k)]
                    chunks = [texts[corpus][int(i)] for i in ids]
                    toks = int(sum(ntok[corpus][int(i)] for i in ids))
                    return chunks, toks, [int(i) for i in ids]

                ch_r, tok_r, ids_r = take(k_res)
                ch_10, tok_10, ids_10 = take(10)
                ch_100, tok_100, ids_100 = take(100)
                records.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        question_id=qid,
                        question=q["text"],
                        k_residual=k_res,
                        contexts={
                            METHOD: (ch_r, tok_r, ids_r, k_res),
                            "fixed_10_rr": (ch_10, tok_10, ids_10, 10),
                            "fixed_100_rr": (ch_100, tok_100, ids_100, 100),
                        },
                    )
                )
    log(f"usable queries={len(records)} mean_k_residual={np.mean([r['k_residual'] for r in records]):.1f}")
    return records


def run_generation(records):
    # only generate METHOD; fixed reused from old cache
    caches = {}
    for r in records:
        key = (METHOD, r["corpus"], r["qtype"])
        if key not in caches:
            caches[key] = load_answers(METHOD, r["corpus"], r["qtype"])

    meta_rows = []
    tasks = []
    for r in records:
        ch, toks, ids, k = r["contexts"][METHOD]
        meta_rows.append(
            dict(
                corpus=r["corpus"],
                qtype=r["qtype"],
                question_id=r["question_id"],
                method=METHOD,
                k=k,
                context_tokens=toks,
            )
        )
        # also record fixed token meta from contexts (no gen)
        for m in BASELINES:
            ch2, toks2, ids2, k2 = r["contexts"][m]
            meta_rows.append(
                dict(
                    corpus=r["corpus"],
                    qtype=r["qtype"],
                    question_id=r["question_id"],
                    method=m,
                    k=k2,
                    context_tokens=toks2,
                )
            )
        cache = caches[(METHOD, r["corpus"], r["qtype"])]
        if r["question_id"] in cache and cache[r["question_id"]].get("answer"):
            continue
        tasks.append((r["corpus"], r["qtype"], r["question_id"], r["question"], k, toks, ch))

    pd.DataFrame(meta_rows).drop_duplicates(
        subset=["corpus", "qtype", "question_id", "method"]
    ).to_csv(OUT / "budget_tokens.csv", index=False)

    log(f"generation tasks={len(tasks)} (reuse fixed answers from {OLD_ANS})")
    if not tasks:
        return

    def work(t):
        corpus, qtype, qid, question, k, toks, chunks = t
        ans = call_gen(question, chunks)
        return corpus, qtype, qid, k, toks, ans

    done = 0
    with ThreadPoolExecutor(max_workers=GEN_WORKERS) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for fut in as_completed(futs):
            corpus, qtype, qid, k, toks, ans = fut.result()
            if not ans:
                raise RuntimeError(f"empty answer {corpus}/{qtype}/{qid}")
            with _lock:
                caches[(METHOD, corpus, qtype)][qid] = {
                    "question_id": qid,
                    "method": METHOD,
                    "k": k,
                    "context_tokens": toks,
                    "answer": ans,
                }
                save_answers(METHOD, corpus, qtype, caches[(METHOD, corpus, qtype)])
                done += 1
                if done % 10 == 0:
                    log(f"gen {done}/{len(tasks)}")
    log(f"generation done {done}")


def run_judging(records):
    for baseline in BASELINES:
        for corpus in CORPORA:
            existing = load_judgments(corpus, baseline)
            tasks = []
            for r in records:
                if r["corpus"] != corpus:
                    continue
                qid = r["question_id"]
                if qid in existing and existing[qid].get("overall"):
                    continue
                a_res = load_answers(METHOD, corpus, r["qtype"]).get(qid, {})
                a_base = load_answers(baseline, corpus, r["qtype"]).get(qid, {})
                if not a_res.get("answer") or not a_base.get("answer"):
                    log(f"missing answers skip {corpus}/{qid[:8]} res={bool(a_res.get('answer'))} base={bool(a_base.get('answer'))}")
                    continue
                tasks.append((r, a_res["answer"], a_base["answer"]))
            log(f"judge {corpus} vs {baseline}: {len(tasks)} to run (have {len(existing)})")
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
                        append_judgment(corpus, baseline, row)
                        done += 1
                        if done % 10 == 0:
                            log(f"judge {corpus}/{baseline} {done}/{len(tasks)}")
            log(f"judge {corpus}/{baseline} finished wrote={done}")


def summarize():
    rows = []
    for baseline in BASELINES:
        for corpus in CORPORA:
            p = judge_path(corpus, baseline)
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        log("no judgments to summarize")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "judgments_flat.csv", index=False)
    tok = pd.read_csv(OUT / "budget_tokens.csv")

    lines = [
        "# Answer quality: residual-k3 vs fixed-10/100",
        "",
        "Budget from residual-k3 (`ceil(K_sup)` after removing dense top-3 span).",
        "Passages: bge-reranker-v2-m3 reorder of dense top-350 (same as prior AQ).",
        "Fixed-10/100 answers reused from `answer_quality_rr`.",
        "",
    ]
    # tokens
    lines.append("## Tokens / K")
    lines.append("")
    g = tok.groupby("method").agg(n=("question_id", "size"), mean_k=("k", "mean"), mean_tokens=("context_tokens", "mean"))
    lines.append(g.to_string())
    lines.append("")

    lines.append("## Winrates (TIE=0.5)")
    lines.append("")
    for (corpus, baseline), sub in df.groupby(["corpus", "baseline"]):
        n = len(sub)
        w = (sub["overall"] == "adaptive").sum()
        b = (sub["overall"] == "baseline").sum()
        t = (sub["overall"] == "TIE").sum()
        wr = (w + 0.5 * t) / n if n else float("nan")
        lines.append(f"### {corpus} vs {baseline} (n={n})")
        lines.append(f"- residual wins={w}, baseline wins={b}, TIE={t}, winrate={wr:.3f}")
        lines.append("")

    # by qtype
    lines.append("## By qtype")
    lines.append("")
    for (corpus, baseline, qtype), sub in df.groupby(["corpus", "baseline", "qtype"]):
        n = len(sub)
        wr = ((sub["overall"] == "adaptive").sum() + 0.5 * (sub["overall"] == "TIE").sum()) / n
        mean_k = float(sub["k_residual"].mean()) if "k_residual" in sub else float("nan")
        lines.append(f"- {corpus}/{qtype} vs {baseline}: wr={wr:.3f} n={n} mean_k_res={mean_k:.1f}")

    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    log("\n".join(lines))


def main():
    (OUT / "run_log.txt").write_text("", encoding="utf-8")
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    log(f"start mode={mode}")
    records = build_records()
    pd.DataFrame(
        [
            {
                "corpus": r["corpus"],
                "qtype": r["qtype"],
                "question_id": r["question_id"],
                "k_residual": r["k_residual"],
                "question": r["question"][:200],
            }
            for r in records
        ]
    ).to_csv(OUT / "roster.csv", index=False)

    if mode in ("all", "gen"):
        run_generation(records)
    if mode in ("all", "judge"):
        run_judging(records)
        summarize()
    log("done")


if __name__ == "__main__":
    main()
