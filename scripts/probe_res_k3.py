import pathlib, json
p = pathlib.Path(r"C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\results\answers\residual_k3_rr\ect_qa")
for f in sorted(p.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    print(f.name, len(d), "answered", sum(1 for a in d if a.get("answer")))
