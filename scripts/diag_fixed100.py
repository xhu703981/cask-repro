"""Why is fixed-100 a strong baseline vs residual-k3 under judge v2?"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path(r"C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\results")
JUD = OUT / "judgments"
ANS = OUT / "answers" / "residual_k3_rr"
OLD = OUT / "answers"
B = Path(r"C:\Users\xhu70\Documents\adaptive-k\benchmarkqed")
METHOD = "residual_k3_rr"
BASE = "fixed_100_rr"
CORPORA = ["ap_news", "podcast", "ect_qa"]

rows = []
for corpus in CORPORA:
    p = JUD / f"{corpus}__{METHOD}__vs__{BASE}__judge_v2.jsonl"
    if not p.exists():
        print("missing", p)
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
df = pd.DataFrame(rows)
print("n judgments", len(df), "corpora", df.corpus.value_counts().to_dict())

def wr(sub):
    n=len(sub)
    return ( (sub.overall=="adaptive").sum() + 0.5*(sub.overall=="TIE").sum() ) / n if n else np.nan

# enrich with answer lengths / tokens if available
def load_ans(method, corpus, qtype):
    if method == METHOD:
        p = ANS / corpus / f"{qtype}.json"
    else:
        p = OLD / method / corpus / f"{qtype}.json"
    if not p.exists():
        return {}
    return {str(a["question_id"]): a for a in json.loads(p.read_text(encoding="utf-8"))}

extra = []
for r in df.itertuples():
    ar = load_ans(METHOD, r.corpus, r.qtype).get(r.question_id, {})
    ab = load_ans(BASE, r.corpus, r.qtype).get(r.question_id, {})
    extra.append(dict(
        question_id=r.question_id,
        corpus=r.corpus,
        qtype=r.qtype,
        k_res=ar.get("k", r.k_residual),
        tok_res=ar.get("context_tokens"),
        tok_base=ab.get("context_tokens"),
        len_res=len(ar.get("answer") or ""),
        len_base=len(ab.get("answer") or ""),
        k_base=ab.get("k", 100),
    ))
ex = pd.DataFrame(extra)
df = df.merge(ex, on=["question_id","corpus","qtype"], how="left")
df["k"] = df["k_res"].fillna(df["k_residual"]).astype(float)
df["deeper"] = df["k"] > 100
df["shallower"] = df["k"] < 100
df["near"] = (df["k"] >= 80) & (df["k"] <= 120)
df["delta_k"] = df["k"] - 100

print("\n========== 1) OVERALL by corpus ==========")
for corpus, sub in df.groupby("corpus"):
    w=(sub.overall=="adaptive").sum(); b=(sub.overall=="baseline").sum(); t=(sub.overall=="TIE").sum()
    print(f"{corpus}: W/B/T={w}/{b}/{t} wr={wr(sub):.3f} mean_K_res={sub.k.mean():.1f} "
          f"frac_K<100={(sub.k<100).mean():.2f} frac_K>100={(sub.k>100).mean():.2f} frac_near80-120={sub.near.mean():.2f}")

print("\n========== 2) wr by K relative to 100 ==========")
for corpus, sub in df.groupby("corpus"):
    print(f"\n-- {corpus} --")
    for label, mask in [
        ("K<80", sub.k<80),
        ("80<=K<100", (sub.k>=80)&(sub.k<100)),
        ("K==100-ish 95-105", (sub.k>=95)&(sub.k<=105)),
        ("100<K<=150", (sub.k>100)&(sub.k<=150)),
        ("K>150", sub.k>150),
        ("shallower K<100", sub.k<100),
        ("deeper K>100", sub.k>100),
    ]:
        s2=sub[mask]
        if len(s2)==0: continue
        w=(s2.overall=="adaptive").sum(); b=(s2.overall=="baseline").sum(); t=(s2.overall=="TIE").sum()
        print(f"  {label:22s} n={len(s2):3d} W/B/T={w:2d}/{b:2d}/{t:2d} wr={wr(s2):.3f} mean_K={s2.k.mean():5.1f}")

print("\n========== 3) outcome mean K / tokens / answer len ==========")
for corpus, sub in df.groupby("corpus"):
    print(f"\n-- {corpus} --")
    for outcome in ["adaptive","baseline","TIE"]:
        s2=sub[sub.overall==outcome]
        if len(s2)==0: continue
        print(f"  {outcome:9s} n={len(s2):3d} mean_K={s2.k.mean():5.1f} mean_tok_res={s2.tok_res.mean():.0f} "
              f"mean_tok_100={s2.tok_base.mean():.0f} mean_len_res={s2.len_res.mean():.0f} mean_len_100={s2.len_base.mean():.0f}")

print("\n========== 4) scope x corpus ==========")
for (corpus, scope), sub in df.groupby(["corpus","scope"]):
    w=(sub.overall=="adaptive").sum(); b=(sub.overall=="baseline").sum(); t=(sub.overall=="TIE").sum()
    print(f"{corpus:8s} {scope:6s}: wr={wr(sub):.3f} W/B/T={w}/{b}/{t} mean_K={sub.k.mean():.1f} frac<100={(sub.k<100).mean():.2f}")

print("\n========== 5) qtype ==========")
for (corpus, qt), sub in df.groupby(["corpus","qtype"]):
    w=(sub.overall=="adaptive").sum(); b=(sub.overall=="baseline").sum(); t=(sub.overall=="TIE").sum()
    print(f"{corpus:8s} {qt:16s}: wr={wr(sub):.3f} W/B/T={w:2d}/{b:2d}/{t:2d} mean_K={sub.k.mean():5.1f}")

# Compare same queries: residual vs100 outcome vs vs300 outcome
print("\n========== 6) same query: vs100 loser but vs300? ==========")
for corpus in CORPORA:
    p300 = JUD / f"{corpus}__{METHOD}__vs__fixed_300_rr__judge_v2.jsonl"
    if not p300.exists():
        continue
    j300 = {json.loads(l)["question_id"]: json.loads(l) for l in p300.read_text(encoding="utf-8").splitlines() if l.strip()}
    sub = df[df.corpus==corpus]
    # when fixed100 wins, what happens vs300?
    lose100 = sub[sub.overall=="baseline"]
    tab = {"adaptive":0,"baseline":0,"TIE":0,"missing":0}
    for qid in lose100.question_id:
        o = (j300.get(qid) or {}).get("overall")
        if o is None: tab["missing"]+=1
        else: tab[o]+=1
    print(f"{corpus}: among {len(lose100)} fixed100-wins, vs300 outcomes: {tab}")
    # when residual wins vs300, does it also beat/tie 100?
    win300 = [qid for qid,r in j300.items() if r.get("overall")=="adaptive"]
    subw = sub[sub.question_id.isin(win300)]
    if len(subw):
        print(f"  among residual-wins-vs300 n={len(subw)}: vs100 W/B/T="
              f"{(subw.overall=='adaptive').sum()}/{(subw.overall=='baseline').sum()}/{(subw.overall=='TIE').sum()} wr={wr(subw):.3f}")

print("\n========== 7) criterion breakdown when baseline wins ==========")
# per_criterion may be dict in csv or already dict
for corpus, sub in df.groupby("corpus"):
    loss = sub[sub.overall=="baseline"]
    crit_counts = {c: {"adaptive":0,"baseline":0,"TIE":0} for c in ["comprehensiveness","diversity","empowerment","relevance"]}
    for _, row in loss.iterrows():
        pc = row.get("per_criterion")
        if isinstance(pc, str):
            pc = json.loads(pc.replace("'", '"')) if pc.startswith("{") else None
        if not isinstance(pc, dict):
            continue
        for c,v in pc.items():
            if c in crit_counts and v in crit_counts[c]:
                crit_counts[c][v]+=1
    print(f"{corpus} (n_loss={len(loss)}):")
    for c,d in crit_counts.items():
        print(f"  {c}: {d}")

# Load question texts for samples
print("\n========== 8) sample fixed100 wins (prefer shallow residual) ==========")
for corpus in CORPORA:
    sub = df[(df.corpus==corpus)&(df.overall=="baseline")].sort_values("k")
    print(f"\n## {corpus} lowest-K losses (up to 4)")
    for _, row in sub.head(4).iterrows():
        qpath = B / corpus / "queries" / f"{row.qtype}.json"
        qtext = ""
        if qpath.exists():
            qs = {str(q["id"]): q["text"] for q in json.loads(qpath.read_text(encoding="utf-8"))}
            qtext = qs.get(row.question_id, "")[:180]
        ar = load_ans(METHOD, corpus, row.qtype).get(row.question_id, {})
        ab = load_ans(BASE, corpus, row.qtype).get(row.question_id, {})
        print(f"  K={row.k:.0f} {row.qtype} tok={ar.get('context_tokens')}/{ab.get('context_tokens')} "
              f"lenA={len(ar.get('answer') or '')} lenB={len(ab.get('answer') or '')}")
        print(f"  Q: {qtext}")
        print(f"  res[:220]: {(ar.get('answer') or '')[:220].replace(chr(10),' ')}")
        print(f"  f100[:220]: {(ab.get('answer') or '')[:220].replace(chr(10),' ')}")
        pc = row.per_criterion
        if isinstance(pc, str):
            try: pc=json.loads(pc)
            except Exception: pass
        print(f"  criteria: {pc}")

print("\n========== 9) sample fixed100 wins where residual DEEPER than 100 ==========")
for corpus in CORPORA:
    sub = df[(df.corpus==corpus)&(df.overall=="baseline")&(df.k>100)].sort_values("k", ascending=False)
    print(f"\n## {corpus} deep-residual losses n={len(sub)}")
    for _, row in sub.head(3).iterrows():
        qpath = B / corpus / "queries" / f"{row.qtype}.json"
        qs = {str(q["id"]): q["text"] for q in json.loads(qpath.read_text(encoding="utf-8"))} if qpath.exists() else {}
        qtext = qs.get(row.question_id, "")[:160]
        ar = load_ans(METHOD, corpus, row.qtype).get(row.question_id, {})
        ab = load_ans(BASE, corpus, row.qtype).get(row.question_id, {})
        print(f"  K={row.k:.0f} {row.qtype} Q: {qtext}")
        print(f"  res[:200]: {(ar.get('answer') or '')[:200].replace(chr(10),' ')}")
        print(f"  f100[:200]: {(ab.get('answer') or '')[:200].replace(chr(10),' ')}")

# How often is residual essentially ~100?
print("\n========== 10) K distribution summary ==========")
for corpus, sub in df.groupby("corpus"):
    print(f"{corpus}: mean={sub.k.mean():.1f} median={sub.k.median():.1f} "
          f"p25={sub.k.quantile(.25):.0f} p75={sub.k.quantile(.75):.0f} "
          f"|K-100| mean={ (sub.k-100).abs().mean():.1f}")

print("\nDONE")
