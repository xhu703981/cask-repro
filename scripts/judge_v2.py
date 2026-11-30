"""Judge prompt v2 + pilot on ECT residual vs fixed_10.

Changes vs v1:
- No "Prefer TIE" bias; TIE only when genuinely equivalent on that criterion.
- Explicit rules for failures detectable WITHOUT gold: answering a different entity/period,
  admitting the info is missing then substituting other data, hedging/non-answers,
  internal contradictions, unsupported claims.
- Length/verbosity alone never wins; extra detail counts only if it is on-topic and specific.
- Short per-criterion reason BEFORE the verdict (cheap chain-of-thought), still JSON.
- Same 4 criteria + same bidirectional resolution, so aggregation code is unchanged.
"""
import io, json, re, sys, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k")
WS = ROOT / "residual_k3_workspace"
spec = importlib.util.spec_from_file_location("aq", WS / "scripts" / "run_aq_ect_residual_vs_fixed.py")
aq = importlib.util.module_from_spec(spec); spec.loader.exec_module(aq)
OUT = aq.OUT; B = aq.B
CRITERIA = aq.CRITERIA

JUDGE_PROMPT_V2 = """\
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

def parse_v2(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            out = {}
            for c in CRITERIA:
                v = obj.get(c)
                w = (v.get("winner") if isinstance(v, dict) else v) or ""
                w = str(w).upper().strip()
                if w not in ("A", "B", "TIE"):
                    return None
                out[c] = w
            return out
        except Exception:
            pass
    out = {}
    for c in CRITERIA:
        mm = re.search(rf'"{c}"\s*:\s*\{{[^{{}}]*?"winner"\s*:\s*"(A|B|TIE)"', text, flags=re.I | re.S)
        if not mm:
            return None
        out[c] = mm.group(1).upper()
    return out

def call_v2(question, a, b):
    last = None
    for attempt in range(5):
        try:
            r = aq.client.chat.completions.create(
                model=aq.JUDGE_MODEL, temperature=0.0, max_tokens=2048,
                messages=[{"role": "user", "content": JUDGE_PROMPT_V2.format(question=question, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000])}])
            raw = r.choices[0].message.content or ""
            p = parse_v2(raw)
            if p:
                return p, raw
            last = raw[:200]
        except Exception as e:
            last = str(e)[:200]
    print("FAILED:", last)
    return None, last

def load(method, qt):
    p = (OUT / "answers" / method / "ect_qa" / f"{qt}.json") if method.startswith("residual") else (P / "answer_quality_rr" / "answers" / method / "ect_qa" / f"{qt}.json")
    return {str(x["question_id"]): x for x in json.loads(p.read_text(encoding="utf-8"))}

if __name__ == "__main__":
    qs = {}
    for qt in aq.QTYPES:
        for q in json.loads((B / "ect_qa" / "queries" / f"{qt}.json").read_text(encoding="utf-8")):
            qs[str(q["id"])] = (qt, q["text"])
    v1 = {str(r["question_id"]): r for r in (json.loads(l) for l in (OUT / "judgments" / "ect_qa__residual_k3_rr__vs__fixed_10_rr.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    keys = ["EPAM Systems for the fourth quarter", "Yum China for its operations", "projected capital expenditure for EOG", "Home Depot encountering", "Baidu"]
    chosen = []
    for kw in keys:
        for qid, (qt, t) in qs.items():
            if kw in t and qid not in chosen:
                chosen.append(qid); break
    random.seed(7)
    pool = [q for q in v1 if v1[q]["overall"] == "TIE" and q not in chosen]
    by_qt = {}
    for q in pool:
        by_qt.setdefault(v1[q]["qtype"], []).append(q)
    for qt in aq.QTYPES:
        chosen += random.sample(by_qt.get(qt, []), min(5, len(by_qt.get(qt, []))))
    print("pilot n =", len(chosen))

    def work(qid):
        qt, qtext = qs[qid]
        a = load("residual_k3_rr", qt)[qid]["answer"]
        b = load("fixed_10_rr", qt)[qid]["answer"]
        fwd, rf = call_v2(qtext, a, b)
        rev, rr = call_v2(qtext, b, a)
        res = aq.resolve_pair(fwd, rev) if fwd and rev else None
        return dict(qid=qid, qtype=qt, q=qtext, v1=v1[qid]["overall"], v2=(res or {}).get("overall"),
                    v2_per=(res or {}).get("per_criterion"), fwd=fwd, rev=rev, raw_fwd=rf, raw_rev=rr,
                    len_res=len(a or ""), len_f10=len(b or ""))
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(work, chosen))
    (OUT / "judge_v2_pilot_ect_vs10.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print("v1:", Counter(r["v1"] for r in rows))
    print("v2:", Counter(r["v2"] for r in rows))
    pos_consistent = sum(1 for r in rows if r["fwd"] and r["rev"] for c in CRITERIA if (r["fwd"][c], r["rev"][c]) in {("A","B"),("B","A"),("TIE","TIE")})
    total = sum(4 for r in rows if r["fwd"] and r["rev"])
    print(f"position-consistent criteria: {pos_consistent}/{total}")
    for r in rows:
        print(f"\n[{r['qtype']}] v1={r['v1']} -> v2={r['v2']} lens {r['len_res']}/{r['len_f10']}")
        print("Q:", r["q"][:130])
        print("fwd(A=res):", r["fwd"], "| rev(A=f10):", r["rev"])
        try:
            j = json.loads(re.search(r"\{[\s\S]*\}", r["raw_fwd"]).group(0))
            print("reasons(fwd):", {c: j[c]["reason"] for c in CRITERIA})
        except Exception:
            pass
