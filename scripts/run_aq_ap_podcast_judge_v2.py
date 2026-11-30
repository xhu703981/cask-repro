#!/usr/bin/env python3
"""Re-judge residual-k3 vs fixed-10/100/300 on AP News + Podcast with judge v2.

Judge-only: reuses existing answers. No generation / rerank.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k")
WS = ROOT / "residual_k3_workspace"
B = WS / "benchmarkqed"
OUT = WS / "results"
OLD_ANS = OUT / "answers"
ANS_NEW = OUT / "answers"
JUD = OUT / "judgments"
JUD.mkdir(parents=True, exist_ok=True)

load_dotenv(B / ".env")

CORPORA = ["ap_news", "podcast"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
METHOD = "residual_k3_rr"
BASELINES = ["fixed_10_rr", "fixed_100_rr", "fixed_300_rr"]
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]
JUDGE_MODEL = "google/gemini-2.5-flash"
JUDGE_WORKERS = 8

_api_key = os.environ.get("OPENROUTER_API_KEY")
if not _api_key:
    raise RuntimeError("missing OPENROUTER_API_KEY")
client = OpenAI(
    api_key=_api_key,
    base_url="https://openrouter.ai/api/v1",
    timeout=180.0,
    default_headers={
        "HTTP-Referer": "https://adaptive-k.local",
        "X-Title": "adaptive-k ap/podcast aq judge v2",
    },
)
_lock = threading.Lock()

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
    with (OUT / "run_log_ap_podcast_judge_v2.txt").open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def ans_path(method: str, corpus: str, qtype: str) -> Path:
    if method == METHOD:
        return ANS_NEW / METHOD / corpus / f"{qtype}.json"
    return OLD_ANS / method / corpus / f"{qtype}.json"


def load_answers(method: str, corpus: str, qtype: str) -> dict:
    p = ans_path(method, corpus, qtype)
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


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


def load_k_map(corpus: str) -> dict:
    """question_id -> k from residual answers (authoritative for what was generated)."""
    out = {}
    for qtype in QTYPES:
        for qid, row in load_answers(METHOD, corpus, qtype).items():
            if "k" in row:
                out[qid] = int(row["k"])
    return out


def build_records(corpus: str) -> list[dict]:
    kmap = load_k_map(corpus)
    records = []
    for qtype in QTYPES:
        qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
        scope = "local" if "local" in qtype else "global"
        ans_res = load_answers(METHOD, corpus, qtype)
        for q in qs:
            qid = str(q["id"])
            if qid not in ans_res or not ans_res[qid].get("answer"):
                continue
            records.append(
                dict(
                    corpus=corpus,
                    qtype=qtype,
                    scope=scope,
                    question_id=qid,
                    question=q["text"],
                    k_residual=kmap.get(qid, ans_res[qid].get("k")),
                )
            )
    return records


def run_judging(corpus: str, records: list[dict]) -> None:
    if "--resume" not in sys.argv:
        for baseline in BASELINES:
            p = judge_path(corpus, baseline)
            if p.exists():
                p.unlink()
                log(f"cleared {p.name}")
    for baseline in BASELINES:
        existing = load_judgments(corpus, baseline)
        tasks = []
        for r in records:
            qid = r["question_id"]
            if qid in existing and existing[qid].get("overall"):
                continue
            a_res = load_answers(METHOD, corpus, r["qtype"]).get(qid, {})
            a_base = load_answers(baseline, corpus, r["qtype"]).get(qid, {})
            if not a_res.get("answer") or not a_base.get("answer"):
                log(
                    f"missing answers skip {corpus} {qid[:8]} res={bool(a_res.get('answer'))} base={bool(a_base.get('answer'))}"
                )
                continue
            tasks.append((r, a_res["answer"], a_base["answer"]))
        log(f"judge {corpus} vs {baseline}: {len(tasks)} to run (have {len(existing)})")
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
                row = fut.result()
                if row is None:
                    continue
                with _lock:
                    append_judgment(corpus, baseline, row)
                    done += 1
                    if done % 10 == 0:
                        log(f"judge {corpus} {baseline} {done}/{len(tasks)}")
        log(f"judge {corpus} {baseline} finished wrote={done}")


def summarize(corpora: list[str]) -> None:
    rows = []
    for corpus in corpora:
        for baseline in BASELINES:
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
    df.to_csv(OUT / "judgments_flat_ap_podcast_v2.csv", index=False)

    # tokens: prefer main budget_tokens.csv filtered to these corpora
    tok = None
    for name in ["budget_tokens.csv", "budget_tokens_ect.csv"]:
        p = OUT / name
        if p.exists():
            t = pd.read_csv(p)
            if "corpus" in t.columns:
                t = t[t["corpus"].isin(corpora)]
                if len(t):
                    tok = t
                    break
    if tok is None:
        # synthesize from residual answers only
        syn = []
        for corpus in corpora:
            for qtype in QTYPES:
                for qid, row in load_answers(METHOD, corpus, qtype).items():
                    syn.append(
                        dict(
                            corpus=corpus,
                            qtype=qtype,
                            question_id=qid,
                            method=METHOD,
                            k=row.get("k"),
                            context_tokens=row.get("context_tokens"),
                            scope="local" if "local" in qtype else "global",
                        )
                    )
                for baseline in BASELINES:
                    for qid, row in load_answers(baseline, corpus, qtype).items():
                        syn.append(
                            dict(
                                corpus=corpus,
                                qtype=qtype,
                                question_id=qid,
                                method=baseline,
                                k=row.get("k"),
                                context_tokens=row.get("context_tokens"),
                                scope="local" if "local" in qtype else "global",
                            )
                        )
        tok = pd.DataFrame(syn)
    tok.to_csv(OUT / "budget_tokens_ap_podcast_v2.csv", index=False)

    def wr(sub):
        n = len(sub)
        return ((sub["overall"] == "adaptive").sum() + 0.5 * (sub["overall"] == "TIE").sum()) / n if n else float("nan")

    lines = [
        "# AP News + Podcast answer quality: residual-k3 vs fixed-10/100/300 (judge v2)",
        "",
        "Budget: residual-k3 (ungated). Judge: v2 (no Prefer-TIE). Answers reused from prior AQ run.",
        "Passages: bge-reranker-v2-m3 reorder of dense top-350.",
        "",
        "## Tokens / K",
        "",
        tok.groupby(["corpus", "method"]).agg(n=("question_id", "size"), mean_k=("k", "mean"), mean_tokens=("context_tokens", "mean")).to_string(),
        "",
        "## Winrates (TIE=0.5)",
        "",
    ]
    for corpus in corpora:
        lines.append(f"### Corpus: {corpus}")
        lines.append("")
        subc = df[df["corpus"] == corpus]
        for baseline, sub in subc.groupby("baseline"):
            n = len(sub)
            w = int((sub["overall"] == "adaptive").sum())
            b = int((sub["overall"] == "baseline").sum())
            t = int((sub["overall"] == "TIE").sum())
            lines.append(f"#### vs {baseline} (n={n})")
            lines.append(f"- residual wins={w}, baseline wins={b}, TIE={t}, winrate={wr(sub):.3f}")
            for scope, s2 in sub.groupby("scope"):
                lines.append(f"  - {scope}: wr={wr(s2):.3f} n={len(s2)} mean_k={s2['k_residual'].mean():.1f}")
            lines.append("")

    lines.append("## Tie rate vs Prefer-TIE (v1)")
    lines.append("")
    for corpus in corpora:
        for baseline in BASELINES:
            p1 = JUD / f"{corpus}__{METHOD}__vs__{baseline}.jsonl"
            p2 = judge_path(corpus, baseline)
            if not p1.exists() or not p2.exists():
                continue
            v1 = [json.loads(l) for l in p1.read_text(encoding="utf-8").splitlines() if l.strip()]
            v2 = [json.loads(l) for l in p2.read_text(encoding="utf-8").splitlines() if l.strip()]
            def stats(rows):
                w = sum(1 for r in rows if r.get("overall") == "adaptive")
                b = sum(1 for r in rows if r.get("overall") == "baseline")
                t = sum(1 for r in rows if r.get("overall") == "TIE")
                n = len(rows)
                wr_ = (w + 0.5 * t) / n if n else float("nan")
                return w, b, t, n, wr_
            w1, b1, t1, n1, wr1 = stats(v1)
            w2, b2, t2, n2, wr2 = stats(v2)
            lines.append(
                f"- {corpus} vs {baseline}: v1 TIE={t1}/{n1} wr={wr1:.3f} (W/B/T={w1}/{b1}/{t1}); "
                f"v2 TIE={t2}/{n2} wr={wr2:.3f} (W/B/T={w2}/{b2}/{t2})"
            )

    text = "\n".join(lines)
    (OUT / "SUMMARY_ap_podcast_v2.md").write_text(text, encoding="utf-8")
    log(text)


def main():
    (OUT / "run_log_ap_podcast_judge_v2.txt").write_text("", encoding="utf-8")
    args = [a for a in sys.argv[1:] if a != "--resume"]
    mode = args[0] if args else "judge"
    corpora = CORPORA
    if len(args) >= 2:
        corpora = args[1:]
    log(f"start mode={mode} corpora={corpora}")
    if mode not in ("judge", "summarize", "all"):
        raise SystemExit(f"unknown mode {mode}")
    all_records = {}
    for corpus in corpora:
        recs = build_records(corpus)
        all_records[corpus] = recs
        log(f"{corpus}: usable queries={len(recs)} mean_k={pd.Series([r['k_residual'] for r in recs]).mean():.1f}")
    if mode in ("judge", "all"):
        for corpus in corpora:
            run_judging(corpus, all_records[corpus])
    if mode in ("judge", "summarize", "all"):
        summarize(corpora)
    log("done")


if __name__ == "__main__":
    main()
