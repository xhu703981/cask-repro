import pathlib, json
_REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
p = _REPO / "results" / "answers" / "residual_k3_rr" / "ect_qa"
for f in sorted(p.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    print(f.name, len(d), "answered", sum(1 for a in d if a.get("answer")))
