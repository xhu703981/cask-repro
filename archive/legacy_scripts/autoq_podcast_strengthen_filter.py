#!/usr/bin/env python3
"""Post-filter AutoQ podcast pilot: LLM rewrite + K0 footprint selection.

Loads AutoQ raw candidates (or selected), optionally merges prior filtered
pools (e.g. pilot), optionally rewrites for stronger local/global
discriminability, scores soft-support K0 with bge-large against
podcast_doc_emb.npy (same residual pipeline), keeps extremes (~30/type for
full), writes filtered query JSONs + REPORT.md. Does NOT overwrite mainline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from dotenv import load_dotenv

WS = _REPO
POD = WS / "benchmarkqed" / "podcast"
EMB_DIR = WS / "benchmarkqed" / "embeddings"
MAIN_QUERIES = POD / "queries"
RAW_DIR = POD / "autoq_pilot_raw"
OUT_DIR = POD / "autoq_pilot_filtered"
OUT_Q = OUT_DIR / "queries"
REPORT = OUT_DIR / "REPORT.md"
K_BUDGETS = WS / "archive" / "residual_k3" / "k_budgets" / "per_query_k3.csv"

MODEL_NAME_CANDIDATES = [
    os.getenv("BGE_MODEL_PATH"),
    str(_REPO / "models" / "bge-large-en-v1.5"),
    "BAAI/bge-large-en-v1.5",
]
QUERY_INSTRUCTION = "Represent this question for searching relevant passages: "

LOCAL_REWRITE = """You rewrite podcast QA questions to be STRICTLY LOCAL.
Rules:
- Focus on a SINGLE episode, guest, or concrete fact from one conversation.
- Forbidden: multi-guest lists, cross-episode comparisons, "across the dataset",
  themes spanning many episodes, synthesis over the corpus.
- Keep it answerable from a small number of passages in one episode.
- Output ONLY the rewritten question text, no quotes or preamble.
Original question:
{q}
"""

GLOBAL_REWRITE = """You rewrite podcast QA questions to be STRICTLY GLOBAL.
Rules:
- Must require multi-episode synthesis across the Behind the Tech corpus.
- Prefer or keep an "Across the dataset, ..." framing.
- Forbidden: questions answerable from one guest/episode alone.
- Output ONLY the rewritten question text, no quotes or preamble.
Original question:
{q}
"""

MULTI_GUEST_RE = re.compile(
    r"\b(and|,&|/)\b.+\b(and|,)\b|\b(compare|versus|vs\.?|across episodes|"
    r"multiple guests|several guests|various guests)\b",
    re.I,
)
ACROSS_RE = re.compile(r"\bacross (the )?(dataset|corpus|podcast|episodes)\b", re.I)


def support(c: np.ndarray) -> float:
    s = float(np.std(c))
    return float(np.exp((c - c.max()) / s).sum()) if s > 1e-10 else 1.0


def budget(k: float) -> int:
    return int(min(300, max(1, math.ceil(k)))) if np.isfinite(k) else 1


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        n = max(float(np.linalg.norm(x)), 1e-12)
        return x / n
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_questions_flexible(raw_root: Path, qtype: str) -> list[dict]:
    """Prefer candidate_questions (larger pool), else selected, else mainline-style."""
    sub = {
        "data_local": "data_local_questions",
        "data_global": "data_global_questions",
        "activity_local": "activity_local_questions",
        "activity_global": "activity_global_questions",
    }[qtype]
    candidates = [
        raw_root / sub / "candidate_questions.json",
        raw_root / sub / "selected_questions.json",
        raw_root / sub / "selected_questions_text.json",
        raw_root / "queries" / f"{qtype}.json",
    ]
    for p in candidates:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "questions" in data:
                data = data["questions"]
            out = []
            for item in data:
                if isinstance(item, str):
                    out.append({"id": str(uuid.uuid4()), "text": item, "question_type": qtype})
                elif isinstance(item, dict):
                    text = item.get("text") or item.get("question") or ""
                    if not text:
                        continue
                    out.append(
                        {
                            "id": str(item.get("id") or uuid.uuid4()),
                            "text": text,
                            "question_type": qtype,
                            "references": item.get("references"),
                        }
                    )
            print(f"  loaded {len(out)} from {p}")
            return out
    print(f"  WARNING: no raw questions for {qtype}")
    return []



def load_extra_pool(extra_dirs: list[Path], qtype: str) -> list[dict]:
    """Load previously filtered queries for qtype; used to enlarge candidate pool."""
    out = []
    for d in extra_dirs:
        for rel in (Path("queries") / f"{qtype}.json", Path(f"{qtype}_scored.json")):
            fp = d / rel
            if not fp.exists():
                continue
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "questions" in data:
                data = data["questions"]
            n_before = len(out)
            for item in data:
                if isinstance(item, str):
                    out.append({"id": str(uuid.uuid4()), "text": item, "question_type": qtype, "from_extra": True})
                elif isinstance(item, dict):
                    t = item.get("text") or item.get("question") or ""
                    if not t:
                        continue
                    out.append(
                        {
                            "id": str(item.get("id") or uuid.uuid4()),
                            "text": t,
                            "question_type": qtype,
                            "references": item.get("references"),
                            "from_extra": True,
                        }
                    )
            print(f"  extra pool +{len(out) - n_before} from {fp}")
            break
    return out


def dedupe_by_text(qs: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for q in qs:
        key = " ".join(q["text"].lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out

def heuristic_ok(text: str, scope: str) -> bool:
    t = text.strip()
    if len(t) < 20:
        return False
    if scope == "local":
        if ACROSS_RE.search(t):
            return False
        # soft: allow but rewrite later if multi-guest heavy
        return True
    # global
    return True


def resolve_bge_model() -> str:
    for c in MODEL_NAME_CANDIDATES:
        if not c:
            continue
        p = Path(c)
        if p.exists() and (p / "model.safetensors").exists():
            return str(p)
        if c.startswith("BAAI/") or c.startswith("sentence-transformers/"):
            return c
    return "BAAI/bge-large-en-v1.5"


def embed_queries(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model_name = resolve_bge_model()
    print(f"  loading embedder: {model_name}")
    model = SentenceTransformer(model_name)
    payloads = [QUERY_INSTRUCTION + t for t in texts]
    embs = model.encode(
        payloads, batch_size=32, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    return embs


def score_k0(D: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    D = norm(D)
    Q = norm(Q)
    ksup = np.zeros(len(Q), dtype=np.float64)
    K0 = np.zeros(len(Q), dtype=np.int32)
    for i, q in enumerate(Q):
        c = D @ q
        ks = support(c)
        ksup[i] = ks
        K0[i] = budget(ks)
    return ksup, K0


def llm_rewrite(questions: list[dict], scope: str, api_key: str, model: str = "gpt-4o-mini") -> list[dict]:
    if not api_key:
        print("  no OPENAI_API_KEY; skip rewrite")
        return questions
    try:
        from openai import OpenAI
    except ImportError:
        print("  openai package missing; skip rewrite")
        return questions

    client = OpenAI(api_key=api_key)
    tmpl = LOCAL_REWRITE if scope == "local" else GLOBAL_REWRITE
    out = []
    for i, q in enumerate(questions):
        prompt = tmpl.format(q=q["text"])
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            new_text = (resp.choices[0].message.content or "").strip().strip('"')
            if scope == "global" and not ACROSS_RE.search(new_text):
                if not new_text.lower().startswith("across"):
                    new_text = "Across the dataset, " + new_text[0].lower() + new_text[1:]
            if len(new_text) >= 20:
                nq = dict(q)
                nq["text_original"] = q["text"]
                nq["text"] = new_text
                nq["id"] = str(uuid.uuid4())
                out.append(nq)
            else:
                out.append(q)
        except Exception as e:
            print(f"  rewrite fail [{i}]: {e}")
            out.append(q)
        if (i + 1) % 5 == 0:
            print(f"  rewritten {i+1}/{len(questions)}")
    return out


def select_extremes(rows: list[dict], scope: str, keep: int) -> list[dict]:
    if not rows:
        return []
    if scope == "local":
        ranked = sorted(rows, key=lambda r: (r["ksup0"], r["K0"]))
    else:
        ranked = sorted(rows, key=lambda r: (-r["ksup0"], -r["K0"]))
    return ranked[:keep]


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((b.mean() - a.mean()) / pooled)


def auc_score(local_vals: np.ndarray, global_vals: np.ndarray) -> float:
    """AUC treating higher K0 as global. Mann-Whitney style."""
    x = np.asarray(local_vals, dtype=float)
    y = np.asarray(global_vals, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    wins = 0.0
    for yi in y:
        wins += float((x < yi).sum() + 0.5 * (x == yi).sum())
    return wins / (len(x) * len(y))


def load_mainline_k0() -> pd.DataFrame:
    if not K_BUDGETS.exists():
        return pd.DataFrame()
    df = pd.read_csv(K_BUDGETS)
    return df[df.corpus == "podcast"].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--keep", type=int, default=10)
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument(
        "--extra-pool",
        type=Path,
        nargs="*",
        default=[],
        help="Prior filtered dirs (e.g. autoq_pilot_filtered) merged before select; dedupe by text",
    )
    ap.add_argument(
        "--label",
        type=str,
        default="",
        help="Report label (default: derived from out-dir name)",
    )
    ap.add_argument(
        "--types",
        nargs="+",
        default=["data_local", "data_global", "activity_local", "activity_global"],
    )
    args = ap.parse_args()

    out_q = args.out_dir / "queries"
    out_q.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "REPORT.md"

    env_path = POD / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    api_key = os.getenv("OPENAI_API_KEY", "")

    D = np.load(EMB_DIR / "podcast_doc_emb.npy").astype(np.float32)
    print(f"doc emb {D.shape}")

    main_k = load_mainline_k0()
    all_scored = []
    kept_by_type = {}

    for qtype in args.types:
        scope = "local" if "local" in qtype else "global"
        print(f"\n=== {qtype} ({scope}) ===")
        qs = load_questions_flexible(args.raw_dir, qtype)
        if args.extra_pool:
            qs = qs + load_extra_pool(list(args.extra_pool), qtype)
            qs = dedupe_by_text(qs)
            print(f"  after extra-pool dedupe: {len(qs)}")
        if not qs:
            continue
        qs = [q for q in qs if heuristic_ok(q["text"], scope)]
        if not args.no_rewrite:
            print("  LLM rewrite...")
            qs = llm_rewrite(qs, scope, api_key)
        texts = [q["text"] for q in qs]
        print(f"  embedding {len(texts)} queries...")
        Q = embed_queries(texts)
        ksup, K0 = score_k0(D, Q)
        rows = []
        for q, ks, k0 in zip(qs, ksup, K0):
            rows.append(
                {
                    **q,
                    "ksup0": float(ks),
                    "K0": int(k0),
                    "scope": scope,
                    "qtype": qtype,
                }
            )
        kept = select_extremes(rows, scope, args.keep)
        # strip helper fields for exported query JSON
        export = [
            {
                "id": r["id"],
                "text": r["text"],
                "question_type": qtype,
                "references": r.get("references"),
            }
            for r in kept
        ]
        (out_q / f"{qtype}.json").write_text(
            json.dumps(export, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # also save scored detail
        detail_path = args.out_dir / f"{qtype}_scored.json"
        detail_path.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
        np.save(args.out_dir / f"{qtype}_q_emb.npy", Q[[rows.index(r) for r in kept]])
        # fix embedding save: re-embed kept only is safer
        kept_idx = [rows.index(r) for r in kept]
        np.save(args.out_dir / f"{qtype}_q_emb.npy", Q[kept_idx])

        kept_by_type[qtype] = kept
        all_scored.extend(rows)
        print(
            f"  pool n={len(rows)} mean_K0={np.mean([r['K0'] for r in rows]):.1f} "
            f"kept n={len(kept)} mean_K0={np.mean([r['K0'] for r in kept]):.1f}"
        )

    # REPORT
    lines = []
    label = args.label or args.out_dir.name.replace("autoq_", "").replace("_filtered", "") or "filtered"
    lines.append(f"# Podcast AutoQ {label.title()} — K0 Footprint Filter Report")
    lines.append("")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Raw AutoQ: `{args.raw_dir}`")
    if args.extra_pool:
        lines.append(f"- Extra pools merged (dedupe by text): {', '.join(str(p) for p in args.extra_pool)}")
    lines.append("- Filter: LLM rewrite (local=single episode/guest; global=multi-episode + Across-the-dataset)")
    lines.append("- K0: soft-support on bge-large-en-v1.5 cosines vs `podcast_doc_emb.npy` (same as residual_k3)")
    lines.append(f"- Selection: lowest-K0 locals, highest-K0 globals (keep={args.keep} per type)")
    lines.append("- Mainline queries NOT overwritten")
    lines.append("")

    lines.append("## Counts kept")
    lines.append("")
    shortfalls = []
    for qt, kept in kept_by_type.items():
        note = ""
        if len(kept) < args.keep:
            note = f" ⚠️ SHORTFALL (wanted {args.keep})"
            shortfalls.append((qt, len(kept), args.keep))
        lines.append(f"- `{qt}`: {len(kept)}{note}")
    total_kept = sum(len(v) for v in kept_by_type.values())
    lines.append(f"- **TOTAL**: {total_kept}")
    if shortfalls:
        lines.append("")
        lines.append("### Shortfalls")
        lines.append("")
        for qt, got, want in shortfalls:
            lines.append(f"- `{qt}`: kept {got}/{want} (best available extremes)")
    lines.append("")

    def mean_k(rows, key="K0"):
        return float(np.mean([r[key] for r in rows])) if rows else float("nan")

    lines.append("## Mean K0: OLD mainline vs NEW filtered")
    lines.append("")
    lines.append("| Set | Local mean K0 | Global mean K0 | Gap (G−L) |")
    lines.append("|-----|---------------|----------------|-----------|")

    old_loc = main_k[main_k.scope == "local"]["K0"].to_numpy() if len(main_k) else np.array([])
    old_glo = main_k[main_k.scope == "global"]["K0"].to_numpy() if len(main_k) else np.array([])
    if len(old_loc) and len(old_glo):
        lines.append(
            f"| OLD mainline (n_loc={len(old_loc)}, n_glo={len(old_glo)}) | "
            f"{old_loc.mean():.1f} | {old_glo.mean():.1f} | {old_glo.mean()-old_loc.mean():.1f} |"
        )

    new_loc = [r for qt, ks in kept_by_type.items() if "local" in qt for r in ks]
    new_glo = [r for qt, ks in kept_by_type.items() if "global" in qt for r in ks]
    new_loc_k = np.array([r["K0"] for r in new_loc], dtype=float)
    new_glo_k = np.array([r["K0"] for r in new_glo], dtype=float)
    if len(new_loc_k) and len(new_glo_k):
        lines.append(
            f"| NEW filtered {label} (n_loc={len(new_loc_k)}, n_glo={len(new_glo_k)}) | "
            f"{new_loc_k.mean():.1f} | {new_glo_k.mean():.1f} | {new_glo_k.mean()-new_loc_k.mean():.1f} |"
        )
    lines.append("")

    # per-family
    lines.append("### Per question type")
    lines.append("")
    lines.append("| qtype | OLD mean K0 | NEW mean K0 | n_new |")
    lines.append("|-------|-------------|-------------|-------|")
    for qt in args.types:
        old = main_k[main_k.qtype == qt]["K0"] if len(main_k) else pd.Series(dtype=float)
        new = kept_by_type.get(qt, [])
        old_m = f"{old.mean():.1f}" if len(old) else "n/a"
        new_m = f"{mean_k(new):.1f}" if new else "n/a"
        lines.append(f"| {qt} | {old_m} | {new_m} | {len(new)} |")
    lines.append("")

    if len(new_loc_k) and len(new_glo_k):
        d_new = cohen_d(new_loc_k, new_glo_k)
        auc_new = auc_score(new_loc_k, new_glo_k)
        lines.append("## Separability (new filtered)")
        lines.append("")
        lines.append(f"- Cohen's d (global − local K0): **{d_new:.3f}**")
        lines.append(f"- AUC (higher K0 = global): **{auc_new:.3f}**")
        lines.append("")
        if len(old_loc) and len(old_glo):
            d_old = cohen_d(old_loc, old_glo)
            auc_old = auc_score(old_loc, old_glo)
            lines.append("## Separability (old mainline)")
            lines.append("")
            lines.append(f"- Cohen's d: **{d_old:.3f}**")
            lines.append(f"- AUC: **{auc_old:.3f}**")
            lines.append("")
            better = (abs(d_new) > abs(d_old)) or (auc_new > auc_old)
            lines.append(
                f"**Verdict:** {'CLEARER K0 separation than mainline' if better else 'NOT clearer than mainline (honest)'}"
            )
            lines.append("")

    lines.append("## Example questions (filtered)")
    lines.append("")
    for qt in ["data_local", "activity_local"]:
        ks = kept_by_type.get(qt, [])
        for r in ks[:2]:
            lines.append(f"- **LOCAL** (`{qt}`, K0={r['K0']}): {r['text']}")
    for qt in ["data_global", "activity_global"]:
        ks = kept_by_type.get(qt, [])
        for r in ks[:2]:
            lines.append(f"- **GLOBAL** (`{qt}`, K0={r['K0']}): {r['text']}")
    # if only data_* present
    if not any(k.startswith("activity") for k in kept_by_type):
        for r in kept_by_type.get("data_local", [])[:2]:
            pass  # already covered
    lines.append("")
    lines.append("## Paths")
    lines.append("")
    lines.append(f"- Filtered queries: `{out_q}`")
    lines.append(f"- Report: `{report_path}`")
    lines.append(f"- Raw AutoQ: `{args.raw_dir}`")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    # full scored table
    if all_scored:
        pd.DataFrame(all_scored).to_csv(args.out_dir / "all_candidates_scored.csv", index=False)
    print(f"\nWrote report -> {report_path}")
    print("DONE")


if __name__ == "__main__":
    main()