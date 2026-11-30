import json
from pathlib import Path
ROOT = Path(r"C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace")
OUT = ROOT / "results"
OLD = OUT / "answers"
methods_new = ["residual_k3_rr"]
methods_old = ["fixed_10_rr", "fixed_100_rr", "fixed_300_rr"]
corpora = ["ap_news", "podcast"]
qtypes = ["data_local", "activity_local", "data_global", "activity_global"]
for corpus in corpora:
    print("===", corpus)
    for m in methods_new:
        base = OUT / "answers" / m / corpus
        total = 0
        for qt in qtypes:
            p = base / f"{qt}.json"
            if not p.exists():
                print(f"  MISSING {m}/{qt}")
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            ok = sum(1 for a in d if a.get("answer"))
            print(f"  {m}/{qt}: {ok}/{len(d)}")
            total += ok
        print(f"  {m} total answered {total}")
    for m in methods_old:
        base = OLD / m / corpus
        total = 0
        missing = 0
        for qt in qtypes:
            p = base / f"{qt}.json"
            if not p.exists():
                missing += 1
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            total += sum(1 for a in d if a.get("answer"))
        print(f"  {m} total answered {total} missing_files={missing}")
    for b in methods_old:
        p = OUT / "judgments" / f"{corpus}__residual_k3_rr__vs__{b}.jsonl"
        n = sum(1 for l in p.open(encoding="utf-8") if l.strip()) if p.exists() else 0
        print(f"  v1 judgments vs {b}: {n}")
print("budget:", sorted(p.name for p in OUT.glob("budget_tokens*.csv")))
