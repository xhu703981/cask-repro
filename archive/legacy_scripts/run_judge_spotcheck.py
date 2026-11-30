#!/usr/bin/env python3
"""LLM-as-judge reliability spot-check: re-judge stratified baseline pairs with gpt-4o.

Primary judge was OpenRouter/Gemini google/gemini-2.5-flash (judge v2).
This script uses OpenAI gpt-4o with the SAME JUDGE_PROMPT_V2 + bidirectional
fwd/rev resolution as run_aq_baselines.py. Does NOT overwrite primary judgments.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

from dotenv import load_dotenv
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = _REPO
WS = _REPO
B = WS / "benchmarkqed"
OUT = WS / "results"
ANS_ROOT = OUT / "answers"
BASE_ANS = ANS_ROOT / "baselines"
FLAT_PRIMARY = OUT / "judgments_flat_baselines_aq_judge_v2.csv"
RES_METHOD = "residual_k3_rr"

PRIMARY_MODEL = "google/gemini-2.5-flash (OpenRouter / Gemini direct mix)"
ALT_MODEL = "gpt-4o"
ALT_MODEL_SLUG = "gpt-4o"
BACKEND = "openai"

SPOT_DIR = OUT / "judgments" / f"judge_spotcheck_{ALT_MODEL_SLUG}"
SPOT_JSONL = SPOT_DIR / "judgments.jsonl"
SAMPLE_CSV = SPOT_DIR / "sample_pairs.csv"
FLAT_OUT = OUT / "judgments_flat_judge_spotcheck.csv"
SUMMARY_MD = OUT / "SUMMARY_judge_spotcheck.md"
SUMMARY_CSV = OUT / "SUMMARY_judge_spotcheck.csv"
LOG_PATH = SPOT_DIR / "run.log"

CORPORA = ["ap_news", "podcast", "ect_qa"]
BASELINES = ["taguchi", "taa_k_top350", "surprise_top350", "self_route"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "relevance"]
LABELS = ["adaptive", "baseline", "TIE"]

# Same prompt as run_aq_baselines.py JUDGE_PROMPT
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


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def setup_client() -> OpenAI:
    global client
    load_dotenv(B / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("missing OPENAI_API_KEY")
    client = OpenAI(api_key=key, timeout=180.0)
    log(f"LLM backend={BACKEND} model={ALT_MODEL}")
    return client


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
                model=ALT_MODEL,
                temperature=0.0,
                max_tokens=2048,
                messages=[
                    {
                        "role": "user",
                        "content": JUDGE_PROMPT.format(
                            question=question, answer_a=a, answer_b=b
                        ),
                    }
                ],
            )
            raw = resp.choices[0].message.content or ""
            parsed = parse_judge(raw)
            if parsed:
                return parsed
            last = RuntimeError("parse failed: " + raw[:300])
        except Exception as e:
            last = e
            msg = str(e)
            if any(
                x in msg
                for x in (
                    "402",
                    "insufficient_quota",
                    "prepayment credits are depleted",
                    "Key limit exceeded",
                    "RESOURCE_EXHAUSTED",
                )
            ):
                raise RuntimeError(f"Billing/quota error (judge): {msg[:300]}") from e
            m = re.search(r"try again in ([\d.]+)s", msg)
            time.sleep(min(float(m.group(1)), 45) if m else 5 * (attempt + 1))
            continue
        time.sleep(2 * (attempt + 1))
    if last is not None:
        log(f"judge failed: {type(last).__name__}: {str(last)[:240]}")
    return None


def resolve_pair(fwd: dict, rev: dict) -> dict:
    """Identical to run_aq_baselines.resolve_pair (A=adaptive, B=baseline in fwd)."""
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


def load_answers(method_dir: str, corpus: str, qtype: str, *, residual: bool = False) -> dict:
    root = ANS_ROOT / RES_METHOD if residual else BASE_ANS / method_dir
    p = root / corpus / f"{qtype}.json"
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}


def load_primary_flat() -> list[dict]:
    rows = []
    with FLAT_PRIMARY.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def stratified_sample(rows: list[dict], per_cell: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_cell[(r["corpus"], r["baseline"])].append(r)
    chosen = []
    for corpus in CORPORA:
        for baseline in BASELINES:
            cell = by_cell.get((corpus, baseline), [])
            if not cell:
                log(f"WARN empty cell {corpus}/{baseline}")
                continue
            take = min(per_cell, len(cell))
            chosen.extend(rng.sample(cell, take))
    rng.shuffle(chosen)
    return chosen


def pair_key(r: dict) -> str:
    return f"{r['corpus']}|{r['baseline']}|{r['question_id']}"


def load_done() -> dict[str, dict]:
    out = {}
    if not SPOT_JSONL.exists():
        return out
    for line in SPOT_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[pair_key(row)] = row
    return out


def append_spot(row: dict) -> None:
    SPOT_DIR.mkdir(parents=True, exist_ok=True)
    with SPOT_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_task(primary: dict) -> dict | None:
    corpus = primary["corpus"]
    baseline = primary["baseline"]
    qid = str(primary["question_id"])
    qtype = primary["qtype"]
    adapt = load_answers(RES_METHOD, corpus, qtype, residual=True).get(qid)
    base = load_answers(baseline, corpus, qtype).get(qid)
    if not adapt or not base or not adapt.get("answer") or not base.get("answer"):
        return None
    qs = {
        str(q["id"]): q["text"]
        for q in json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
    }
    return dict(
        question_id=qid,
        corpus=corpus,
        qtype=qtype,
        scope=primary.get("scope", "local" if "local" in qtype else "global"),
        baseline=baseline,
        question=qs.get(qid, ""),
        a=adapt["answer"],
        b=base["answer"],
        primary_overall=primary["overall"],
        primary_per_criterion=primary.get("per_criterion"),
        k_residual=primary.get("k_residual"),
        k_baseline=primary.get("k_baseline"),
    )


def cohens_kappa(y1: list[str], y2: list[str], labels: list[str]) -> float:
    n = len(y1)
    if n == 0:
        return float("nan")
    # confusion
    mat = {a: {b: 0 for b in labels} for a in labels}
    for a, b in zip(y1, y2):
        if a not in mat:
            continue
        if b not in mat[a]:
            continue
        mat[a][b] += 1
    po = sum(mat[l][l] for l in labels) / n
    pe = 0.0
    for l in labels:
        p1 = sum(mat[l][x] for x in labels) / n
        p2 = sum(mat[x][l] for x in labels) / n
        pe += p1 * p2
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(po - 1) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def confusion(y1: list[str], y2: list[str], labels: list[str]) -> list[list[int]]:
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for a, b in zip(y1, y2):
        if a in idx and b in idx:
            m[idx[a]][idx[b]] += 1
    return m


def summarize(rows: list[dict]) -> None:
    n = len(rows)
    prim = [r["primary_overall"] for r in rows]
    alt = [r["overall"] for r in rows]
    exact = sum(1 for a, b in zip(prim, alt) if a == b)
    agree = exact / n if n else float("nan")
    kappa = cohens_kappa(prim, alt, LABELS)

    # collapse TIE vs non-TIE
    prim_bin = ["TIE" if x == "TIE" else "nonTIE" for x in prim]
    alt_bin = ["TIE" if x == "TIE" else "nonTIE" for x in alt]
    tie_agree = sum(1 for a, b in zip(prim_bin, alt_bin) if a == b) / n if n else float("nan")
    kappa_tie = cohens_kappa(prim_bin, alt_bin, ["TIE", "nonTIE"])

    # non-TIE subset (both non-TIE): directional agreement
    both_non = [(a, b) for a, b in zip(prim, alt) if a != "TIE" and b != "TIE"]
    dir_agree = (
        sum(1 for a, b in both_non if a == b) / len(both_non) if both_non else float("nan")
    )

    cm = confusion(prim, alt, LABELS)

    by_corpus = {}
    for corpus in CORPORA:
        sub = [r for r in rows if r["corpus"] == corpus]
        if not sub:
            continue
        p = [r["primary_overall"] for r in sub]
        a = [r["overall"] for r in sub]
        by_corpus[corpus] = {
            "n": len(sub),
            "exact_agree": sum(1 for x, y in zip(p, a) if x == y) / len(sub),
            "kappa": cohens_kappa(p, a, LABELS),
        }

    by_baseline = {}
    for bl in BASELINES:
        sub = [r for r in rows if r["baseline"] == bl]
        if not sub:
            continue
        p = [r["primary_overall"] for r in sub]
        a = [r["overall"] for r in sub]
        by_baseline[bl] = {
            "n": len(sub),
            "exact_agree": sum(1 for x, y in zip(p, a) if x == y) / len(sub),
            "kappa": cohens_kappa(p, a, LABELS),
        }

    # flat CSV
    flat_rows = []
    for r in rows:
        flat_rows.append(
            {
                "question_id": r["question_id"],
                "corpus": r["corpus"],
                "qtype": r["qtype"],
                "scope": r.get("scope"),
                "baseline": r["baseline"],
                "primary_model": PRIMARY_MODEL,
                "alt_model": ALT_MODEL,
                "primary_overall": r["primary_overall"],
                "alt_overall": r["overall"],
                "agree": int(r["primary_overall"] == r["overall"]),
                "alt_per_criterion": json.dumps(r["per_criterion"], ensure_ascii=False),
                "alt_counts": json.dumps(r["counts"], ensure_ascii=False),
                "k_residual": r.get("k_residual"),
                "k_baseline": r.get("k_baseline"),
            }
        )
    with FLAT_OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)

    # summary CSV (breakdowns)
    sum_rows = [
        {
            "slice": "ALL",
            "n": n,
            "exact_agree": round(agree, 6),
            "kappa": round(kappa, 6),
            "tie_vs_nontie_agree": round(tie_agree, 6),
            "kappa_tie_vs_nontie": round(kappa_tie, 6),
            "directional_agree_both_nontie": (
                round(dir_agree, 6) if both_non else ""
            ),
            "n_both_nontie": len(both_non),
        }
    ]
    for corpus, d in by_corpus.items():
        sum_rows.append(
            {
                "slice": f"corpus:{corpus}",
                "n": d["n"],
                "exact_agree": round(d["exact_agree"], 6),
                "kappa": round(d["kappa"], 6),
                "tie_vs_nontie_agree": "",
                "kappa_tie_vs_nontie": "",
                "directional_agree_both_nontie": "",
                "n_both_nontie": "",
            }
        )
    for bl, d in by_baseline.items():
        sum_rows.append(
            {
                "slice": f"baseline:{bl}",
                "n": d["n"],
                "exact_agree": round(d["exact_agree"], 6),
                "kappa": round(d["kappa"], 6),
                "tie_vs_nontie_agree": "",
                "kappa_tie_vs_nontie": "",
                "directional_agree_both_nontie": "",
                "n_both_nontie": "",
            }
        )
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # primary label distribution vs alt
    prim_c = Counter(prim)
    alt_c = Counter(alt)

    cm_lines = [
        "| primary \\ alt | " + " | ".join(LABELS) + " |",
        "|---|" + "|".join(["---"] * len(LABELS)) + "|",
    ]
    for i, lab in enumerate(LABELS):
        cm_lines.append(
            f"| {lab} | " + " | ".join(str(cm[i][j]) for j in range(len(LABELS))) + " |"
        )

    md = []
    md.append("# Judge spot-check: primary (gemini-2.5-flash) vs alt (gpt-4o)")
    md.append("")
    md.append("## Setup")
    md.append("")
    md.append(f"- **Primary judge**: `{PRIMARY_MODEL}` (judge v2; see SUMMARY_baselines_aq_judge_v2.md)")
    md.append(f"- **Alternate judge**: `{ALT_MODEL}` via OpenAI API (`{BACKEND}`)")
    md.append("- **Prompt**: same JUDGE_PROMPT_V2 as `run_aq_baselines.py` (no rubric change)")
    md.append("- **Protocol**: bidirectional (fwd: A=residual_k3, B=baseline; rev: swapped); `resolve_pair` identical to primary")
    md.append("- **Pool**: main baseline AQ judge pairs (residual_k3 vs taguchi / taa_k_top350 / surprise_top350 / self_route)")
    md.append(f"- **Sampling**: stratified by corpus × baseline, {n} pairs, seed=42, ~equal per cell")
    md.append("- **Does not overwrite** primary judgments or residual/baseline answers")
    md.append("")
    md.append("## Headline agreement")
    md.append("")
    md.append(f"| Metric | Value |")
    md.append(f"|--------|-------|")
    md.append(f"| N pairs | {n} |")
    md.append(f"| Exact agreement (adaptive/baseline/TIE) | **{agree:.1%}** ({exact}/{n}) |")
    md.append(f"| Cohen's kappa (3-way) | **{kappa:.3f}** |")
    md.append(f"| TIE vs non-TIE agreement | {tie_agree:.1%} |")
    md.append(f"| Cohen's kappa (TIE vs non-TIE) | {kappa_tie:.3f} |")
    md.append(
        f"| Directional agreement (both non-TIE) | "
        f"{(f'{dir_agree:.1%} ({sum(1 for a,b in both_non if a==b)}/{len(both_non)})' if both_non else 'n/a')} |"
    )
    md.append("")
    md.append("## Label distributions")
    md.append("")
    md.append("| Label | Primary | Alt (gpt-4o) |")
    md.append("|-------|---------|--------------|")
    for lab in LABELS:
        md.append(f"| {lab} | {prim_c.get(lab, 0)} | {alt_c.get(lab, 0)} |")
    md.append("")
    md.append("## Confusion matrix (primary × alt)")
    md.append("")
    md.extend(cm_lines)
    md.append("")
    md.append("## By corpus")
    md.append("")
    md.append("| Corpus | n | Exact agree | Kappa |")
    md.append("|--------|---|-------------|-------|")
    for corpus in CORPORA:
        d = by_corpus.get(corpus)
        if d:
            md.append(
                f"| {corpus} | {d['n']} | {d['exact_agree']:.1%} | {d['kappa']:.3f} |"
            )
    md.append("")
    md.append("## By baseline comparison")
    md.append("")
    md.append("| Baseline | n | Exact agree | Kappa |")
    md.append("|----------|---|-------------|-------|")
    for bl in BASELINES:
        d = by_baseline.get(bl)
        if d:
            md.append(
                f"| {bl} | {d['n']} | {d['exact_agree']:.1%} | {d['kappa']:.3f} |"
            )
    md.append("")
    md.append("## Chinese-ready numeric takeaway")
    md.append("")
    md.append(
        f"- 主裁判 gemini-2.5-flash vs 备选裁判 gpt-4o，分层抽样 N={n}："
        f"精确一致率 {agree*100:.1f}%（{exact}/{n}），Cohen's κ={kappa:.3f}；"
        f"TIE/非TIE 一致率 {tie_agree*100:.1f}%（κ={kappa_tie:.3f}）。"
    )
    if both_non:
        md.append(
            f"- 双方均非 TIE 时方向一致率 {dir_agree*100:.1f}%（{sum(1 for a,b in both_non if a==b)}/{len(both_non)}）。"
        )
    md.append("")
    md.append("## Artifact paths")
    md.append("")
    md.append(f"- Sample list: `{SAMPLE_CSV}`")
    md.append(f"- Spot judgments jsonl: `{SPOT_JSONL}`")
    md.append(f"- Flat CSV: `{FLAT_OUT}`")
    md.append(f"- Summary MD: `{SUMMARY_MD}`")
    md.append(f"- Summary CSV: `{SUMMARY_CSV}`")
    md.append("")
    md.append("Numbers reported plainly; not paper-ready spin.")
    SUMMARY_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"wrote {SUMMARY_MD}")
    log(f"ALL n={n} exact={agree:.3f} kappa={kappa:.3f}")


def run_judge(tasks: list[dict], workers: int) -> list[dict]:
    done_map = load_done()
    pending = [t for t in tasks if pair_key(t) not in done_map]
    log(f"tasks={len(tasks)} already_done={len(done_map)} pending={len(pending)}")

    def work(t: dict) -> dict | None:
        fwd = call_judge(t["question"], t["a"], t["b"])
        rev = call_judge(t["question"], t["b"], t["a"])
        if not fwd or not rev:
            return None
        resolved = resolve_pair(fwd, rev)
        return dict(
            question_id=t["question_id"],
            corpus=t["corpus"],
            qtype=t["qtype"],
            scope=t["scope"],
            baseline=t["baseline"],
            overall=resolved["overall"],
            per_criterion=resolved["per_criterion"],
            counts=resolved["counts"],
            primary_overall=t["primary_overall"],
            primary_per_criterion=t["primary_per_criterion"],
            fwd=fwd,
            rev=rev,
            k_residual=t.get("k_residual"),
            k_baseline=t.get("k_baseline"),
            alt_model=ALT_MODEL,
        )

    completed = 0
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(work, t): t for t in pending}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    row = fut.result()
                except Exception as e:
                    log(f"FATAL on {pair_key(t)}: {e}")
                    raise
                if row is None:
                    log(f"judge returned None for {pair_key(t)}; will retry on resume")
                    continue
                with _lock:
                    append_spot(row)
                    done_map[pair_key(row)] = row
                completed += 1
                if completed % 5 == 0 or completed == len(pending):
                    log(f"judged {completed}/{len(pending)} (total done {len(done_map)})")

    # return in sample order
    out = []
    for t in tasks:
        k = pair_key(t)
        if k in done_map:
            out.append(done_map[k])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=8, help="pairs per corpus×baseline (default 8 -> N=96)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    SPOT_DIR.mkdir(parents=True, exist_ok=True)
    primary = load_primary_flat()
    sample = stratified_sample(primary, args.per_cell, args.seed)
    log(f"sampled N={len(sample)} (per_cell={args.per_cell} seed={args.seed})")

    # write sample list
    with SAMPLE_CSV.open("w", encoding="utf-8", newline="") as f:
        fields = ["question_id", "corpus", "qtype", "scope", "baseline", "primary_overall"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sample:
            w.writerow({k: r.get(k) for k in fields})

    if args.summarize_only:
        rows = list(load_done().values())
        if not rows:
            raise SystemExit("no spot judgments to summarize")
        summarize(rows)
        return

    setup_client()
    tasks = []
    for r in sample:
        t = build_task(r)
        if t is None:
            log(f"SKIP missing answers: {r['corpus']}/{r['baseline']}/{r['question_id']}")
            continue
        tasks.append(t)
    log(f"built tasks={len(tasks)}")
    rows = run_judge(tasks, workers=args.workers)
    if len(rows) < 50:
        log(f"WARN only {len(rows)} completed; need >=50. Re-run to resume.")
    summarize(rows)


if __name__ == "__main__":
    main()
