#!/usr/bin/env python3
"""Matched-budget fixed-K vs residual-k3 (judge v2).

Per corpus K_matched = round(mean residual K3 on AQ set):
  ap_news=100, podcast=69, ect_qa=141

AP reuses fixed_100_rr answers (identical K). Podcast/ECT generate matched_mean_rr
from the same bge-reranked top-350 lists. Then judge residual vs matched_mean_rr.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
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
ANS = OUT / "answers"
JUD = OUT / "judgments"
RES_CSV = WS / "k_budgets" / "per_query_k3.csv"
CACHE_PATH = WS / "bge_m3_cache.json"
EMB = B / "embeddings"
DATA = WS / "data"

ANS.mkdir(parents=True, exist_ok=True)
JUD.mkdir(parents=True, exist_ok=True)
load_dotenv(B / ".env")

MATCHED_K = {"ap_news": 100, "podcast": 69, "ect_qa": 141}
CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
METHOD = "residual_k3_rr"
BASELINE = "matched_mean_rr"
GEN_MODEL = "google/gemini-2.5-flash"
JUDGE_MODEL = "google/gemini-2.5-flash"
GEN_WORKERS = 8
JUDGE_WORKERS = 8
TOP_POOL = 350
MAX_CONTEXT_CHARS = 3_800_000
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]

_api_key = os.environ.get("OPENROUTER_API_KEY")
if not _api_key:
    raise RuntimeError("missing OPENROUTER_API_KEY")
client = OpenAI(
    api_key=_api_key,
    base_url="https://openrouter.ai/api/v1",
    timeout=180.0,
    default_headers={
        "HTTP-Referer": "https://adaptive-k.local",
        "X-Title": "adaptive-k matched-budget",
    },
)
_lock = threading.Lock()
LOG_PATH = OUT / "run_log_matched_budget.txt"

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
    print(msg, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def aq_ids(corpus: str) -> dict[str, set[str]]:
    """qtype -> set of question_ids present in residual answers."""
    out = {}
    for qtype in QTYPES:
        p = ANS / METHOD / corpus / f"{qtype}.json"
        if not p.exists():
            out[qtype] = set()
            continue
        out[qtype] = {str(a["question_id"]) for a in json.loads(p.read_text(encoding="utf-8"))}
    return out


def load_answers(method: str, corpus: str, qtype: str) -> dict:
    p = ANS / method / corpus / f"{qtype}.json"
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


def save_answers(method: str, corpus: str, qtype: str, cache: dict) -> None:
    p = ANS / method / corpus / f"{qtype}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(list(cache.values()), indent=2, ensure_ascii=False), encoding="utf-8")


def judge_path(corpus: str) -> Path:
    return JUD / f"{corpus}__{METHOD}__vs__{BASELINE}__judge_v2.jsonl"


def load_judgments(corpus: str) -> dict:
    p = judge_path(corpus)
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["question_id"])] = row
    return out


def append_judgment(corpus: str, row: dict) -> None:
    with judge_path(corpus).open("a", encoding="utf-8") as f:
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
            if "402" in msg or "prepayment credits are depleted" in msg.lower():
                raise RuntimeError(f"Billing/quota error: {msg[:300]}") from e
            m = re.search(r"retry in ([\d.]+)s", msg, flags=re.I) or re.search(r"try again in ([\d.]+)s", msg, flags=re.I)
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
            last = RuntimeError("parse failed: " + (resp.choices[0].message.content or "")[:300])
        except Exception as e:
            last = e
            m = re.search(r"try again in ([\d.]+)s", str(e))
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


def reuse_ap_as_matched():
    """AP matched K=100 == fixed_100_rr."""
    src_root = ANS / "fixed_100_rr" / "ap_news"
    dst_root = ANS / BASELINE / "ap_news"
    dst_root.mkdir(parents=True, exist_ok=True)
    for qtype in QTYPES:
        src = src_root / f"{qtype}.json"
        dst = dst_root / f"{qtype}.json"
        data = json.loads(src.read_text(encoding="utf-8"))
        for a in data:
            a["method"] = BASELINE
            a["k"] = 100
            a["matched_note"] = "identical to fixed_100_rr (round(mean K3)=100)"
        dst.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    log("AP: copied fixed_100_rr -> matched_mean_rr (K=100)")


def build_contexts(corpus: str, k_fixed: int, ce: dict, id_sets: dict[str, set[str]]):
    pq = pd.read_parquet(DATA / corpus / "text_units.parquet")
    texts = pq["text"].astype(str).tolist()
    ntok = (
        pq["n_tokens"].astype(int).tolist()
        if "n_tokens" in pq.columns
        else [max(1, len(t) // 4) for t in texts]
    )
    D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
    records = []
    missing_scores = 0
    for qtype in QTYPES:
        qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
        keep = id_sets.get(qtype, set())
        for q, qe in zip(qs, Q):
            qid = str(q["id"])
            if qid not in keep:
                continue
            order = np.argsort(-(D @ qe))
            top350 = order[:TOP_POOL]
            scores = []
            for cid in top350:
                key = f"{corpus}|{qtype}|{qid}|{int(cid)}"
                if key not in ce:
                    missing_scores += 1
                    scores.append(-1e9)  # will surface if many
                else:
                    scores.append(ce[key])
            scores = np.asarray(scores, float)
            rr = top350[np.argsort(-scores)]
            ids = rr[: int(k_fixed)]
            chunks = [texts[int(i)] for i in ids]
            toks = int(sum(ntok[int(i)] for i in ids))
            records.append(
                dict(
                    corpus=corpus,
                    qtype=qtype,
                    question_id=qid,
                    question=q["text"],
                    scope="local" if "local" in qtype else "global",
                    k=k_fixed,
                    chunks=chunks,
                    context_tokens=toks,
                )
            )
    if missing_scores:
        log(f"WARN {corpus}: {missing_scores} missing rerank score keys (used -1e9)")
    log(f"{corpus}: {len(records)} matched-K={k_fixed} contexts ready")
    return records


def run_generation(corpus: str, records):
    caches = {qt: load_answers(BASELINE, corpus, qt) for qt in QTYPES}
    tasks = []
    meta = []
    for r in records:
        meta.append(
            dict(
                corpus=r["corpus"],
                qtype=r["qtype"],
                question_id=r["question_id"],
                method=BASELINE,
                k=r["k"],
                context_tokens=r["context_tokens"],
                scope=r["scope"],
            )
        )
        cache = caches[r["qtype"]]
        if r["question_id"] in cache and cache[r["question_id"]].get("answer"):
            continue
        tasks.append(r)
    log(f"{corpus}: generation tasks={len(tasks)}")
    if not tasks:
        return meta

    def work(r):
        ans = call_gen(r["question"], r["chunks"])
        return r, ans

    done = 0
    with ThreadPoolExecutor(max_workers=GEN_WORKERS) as ex:
        futs = [ex.submit(work, r) for r in tasks]
        for fut in as_completed(futs):
            r, ans = fut.result()
            if not ans:
                raise RuntimeError(f"empty answer {corpus}/{r['qtype']}/{r['question_id']}")
            caches[r["qtype"]][r["question_id"]] = dict(
                question_id=r["question_id"],
                method=BASELINE,
                k=r["k"],
                context_tokens=r["context_tokens"],
                answer=ans,
            )
            done += 1
            if done % 10 == 0 or done == len(tasks):
                for qt in QTYPES:
                    save_answers(BASELINE, corpus, qt, caches[qt])
                log(f"{corpus}: gen {done}/{len(tasks)}")
    for qt in QTYPES:
        save_answers(BASELINE, corpus, qt, caches[qt])
    return meta


def run_judge(corpus: str):
    existing = load_judgments(corpus)
    # load residual k
    kmap = {}
    if RES_CSV.exists():
        res = pd.read_csv(RES_CSV)
        res = res[res.corpus == corpus]
        for r in res.itertuples():
            kmap[(r.qtype, str(r.question_id))] = int(r.K3)

    tasks = []
    for qtype in QTYPES:
        adapt = load_answers(METHOD, corpus, qtype)
        base = load_answers(BASELINE, corpus, qtype)
        qs = {str(q["id"]): q["text"] for q in json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))}
        for qid, arow in adapt.items():
            if qid in existing:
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
                    k_residual=kmap.get((qtype, qid), arow.get("k")),
                    k_matched=brow.get("k"),
                    scope="local" if "local" in qtype else "global",
                )
            )
    log(f"{corpus}: judge tasks={len(tasks)} existing={len(existing)}")
    if not tasks:
        return

    def work(t):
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
            baseline=BASELINE,
            overall=resolved["overall"],
            per_criterion=resolved["per_criterion"],
            counts=resolved["counts"],
            k_residual=t["k_residual"],
            k_matched=t["k_matched"],
        )

    done = 0
    with ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for fut in as_completed(futs):
            row = fut.result()
            if row is None:
                log("judge returned None; skipping")
                continue
            with _lock:
                append_judgment(corpus, row)
            done += 1
            if done % 10 == 0 or done == len(tasks):
                log(f"{corpus}: judged {done}/{len(tasks)}")


def summarize():
    rows = []
    for corpus in CORPORA:
        p = judge_path(corpus)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        log("no judgments to summarize")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "judgments_flat_matched_mean_v2.csv", index=False)

    # token table
    tok_rows = []
    for corpus in CORPORA:
        for method in [METHOD, BASELINE]:
            for qtype in QTYPES:
                for a in load_answers(method, corpus, qtype).values():
                    tok_rows.append(
                        dict(
                            corpus=corpus,
                            qtype=qtype,
                            question_id=str(a["question_id"]),
                            method=method,
                            k=a.get("k"),
                            context_tokens=a.get("context_tokens"),
                            scope="local" if "local" in qtype else "global",
                        )
                    )
    tok = pd.DataFrame(tok_rows)
    tok.to_csv(OUT / "budget_tokens_matched_mean.csv", index=False)

    lines = [
        "# residual-k3 vs matched-mean fixed-K (judge v2)",
        "",
        "Matched K = round(mean residual K3 on AQ set): AP=100, Podcast=69, ECT=141.",
        "Same bge-reranker top-350 ordering as residual; take top-K_matched.",
        "AP matched answers are identical to fixed_100_rr.",
        "",
        "| Corpus | K_matched | n | wr (TIE=0.5) | W/L/T | mean K_res | mean tok_res | mean tok_matched | rel tok (res/matched) |",
        "|--------|-----------|---|--------------|-------|------------|--------------|------------------|-----------------------|",
    ]
    for corpus in CORPORA:
        sub = df[df.corpus == corpus]
        if len(sub) == 0:
            continue
        w = (sub.overall == "adaptive").sum()
        l = (sub.overall == "baseline").sum()
        t = (sub.overall == "TIE").sum()
        wr = (w + 0.5 * t) / len(sub)
        ta = tok[(tok.corpus == corpus) & (tok.method == METHOD)]
        tb = tok[(tok.corpus == corpus) & (tok.method == BASELINE)]
        # align
        m = ta.merge(tb, on=["corpus", "question_id"], suffixes=("_a", "_b"))
        mean_kr = float(np.nanmean(sub["k_residual"])) if "k_residual" in sub else float("nan")
        mean_ta = float(m["context_tokens_a"].mean()) if len(m) else float("nan")
        mean_tb = float(m["context_tokens_b"].mean()) if len(m) else float("nan")
        rel = mean_ta / mean_tb if mean_tb else float("nan")
        lines.append(
            f"| {corpus} | {MATCHED_K[corpus]} | {len(sub)} | {wr:.3f} | {w}/{l}/{t} | "
            f"{mean_kr:.1f} | {mean_ta:.0f} | {mean_tb:.0f} | {rel:.3f} |"
        )
        for scope in ["local", "global"]:
            ss = sub[sub.scope == scope]
            if len(ss) == 0:
                continue
            w = (ss.overall == "adaptive").sum()
            l = (ss.overall == "baseline").sum()
            t = (ss.overall == "TIE").sum()
            wr = (w + 0.5 * t) / len(ss)
            lines.append(f"|  └ {scope} |  | {len(ss)} | {wr:.3f} | {w}/{l}/{t} |  |  |  |  |")

    lines += [
        "",
        "## Interpretation guide",
        "- wr ≈ 0.5 and tokens ≈ 1.0×: average depth explains quality; value is not knowing the mean a priori + variance reduction.",
        "- wr > 0.5 at similar tokens: adaptive allocation helps.",
        "- wr < 0.5: residual mis-allocates vs the corpus mean (e.g. systematic under-budget).",
    ]
    (OUT / "SUMMARY_matched_mean_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("wrote SUMMARY_matched_mean_v2.md")
    print("\n".join(lines), flush=True)


def main():
    LOG_PATH.write_text("", encoding="utf-8")
    log("=== matched-budget start ===")
    log(f"MATCHED_K={MATCHED_K}")
    ce = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    log(f"rerank cache entries={len(ce)}")

    reuse_ap_as_matched()

    all_meta = []
    for corpus in CORPORA:
        ids = aq_ids(corpus)
        n_ids = sum(len(v) for v in ids.values())
        log(f"{corpus}: AQ ids={n_ids}")
        if corpus == "ap_news":
            # already copied
            for qtype in QTYPES:
                for a in load_answers(BASELINE, corpus, qtype).values():
                    all_meta.append(
                        dict(
                            corpus=corpus,
                            qtype=qtype,
                            question_id=str(a["question_id"]),
                            method=BASELINE,
                            k=a.get("k"),
                            context_tokens=a.get("context_tokens"),
                            scope="local" if "local" in qtype else "global",
                        )
                    )
            continue
        records = build_contexts(corpus, MATCHED_K[corpus], ce, ids)
        meta = run_generation(corpus, records)
        all_meta.extend(meta)

    if all_meta:
        pd.DataFrame(all_meta).to_csv(OUT / "budget_tokens_matched_mean_gen.csv", index=False)

    for corpus in CORPORA:
        run_judge(corpus)

    summarize()
    log("=== matched-budget done ===")


if __name__ == "__main__":
    main()
