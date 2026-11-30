#!/usr/bin/env python3
"""Budget-only DynamicRAG adapter STUB — predict K later; keep our dense order.

Upstream (cloned, do not re-download weights from this script):
  third_party/DynamicRAG/
  https://github.com/GasolSun36/DynamicRAG  (Apache-2.0)
  HF: gasolsun/DynamicRAG-7B | gasolsun/DynamicRAG-8B

Official inference (work/DynamicRAG/inference.py):
  - Loads vLLM LLM(model=..., tensor_parallel_size=8)  # multi-GPU A100-class
  - Truncates entry["ctxs"] to first 40 docs
  - get_prompt_docs(query, docs) -> chat; model emits "[1], [3]" or "None"
  - map_function parses bracket ids; K_eff = len(unique valid ids)
  - Then generates an answer (we SKIP answer for budget-only baseline)
  - For pools >40: top_inference.py with --topn and --max-context-window 40

Our budget-only plan:
  1. Candidates = our dense top-N (default 40; optional 350) from bge embeddings
     + text_units.parquet passages
  2. DynamicRAG selects ids -> K = clip(len(unique ids), 1, 300)
  3. DISCARD DynamicRAG order; later AQ uses our dense order for first K docs

THIS STUB:
  --dry-run (default): build + print one selection prompt; NO GPU / NO HF load
  --smoke: report blockers and refuse to load weights (GPU stability)
  --emit: reserved; raises (full 360 not implemented)

Do NOT download or load DynamicRAG-7B/8B from this script on the RTX 5070 laptop.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

ROOT = _REPO
WS = _REPO
DR = _REPO / "third_party" / "DynamicRAG"
B = WS / "benchmarkqed"
EMB = B / "embeddings"
DATA = WS / "data"
OUT = WS / "archive" / "residual_k3" / "k_budgets"
K3_CSV = OUT / "per_query_k3.csv"
DOCS = WS / "archive" / "residual_k3" / "docs" / "BASELINES_dynamicrag_k.md"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
K_MIN, K_MAX = 1, 300
DEFAULT_TOPN = 40
MODEL_7B = "gasolsun/DynamicRAG-7B"
MODEL_8B = "gasolsun/DynamicRAG-8B"

# Copied from work/DynamicRAG/inference.py::get_prompt_docs (system content)
SELECT_SYSTEM = (
    "You are an expert at dynamically generating document identifiers to answer a given query.\n"
    "I will provide you with a set of documents, each uniquely identified by a number within square brackets, e.g., [1], [2], etc.\n"
    "Your task is to identify and generate only the identifiers of the documents that contain sufficient information to answer the query.\n"
    "Stop generating identifiers as soon as the selected documents collectively provide enough information to answer the query.\n"
    'If no documents are required to answer the query, output "None".\n'
    'Output the identifiers as a comma-separated list, e.g., [1], [2] or "None" if no documents are needed.\n'
    "Focus solely on providing the identifiers. Do not include any explanations, descriptions, or additional text."
)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_text_units(corpus: str) -> pd.DataFrame:
    path = DATA / corpus / "text_units.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def row_to_ctx(row: pd.Series, idx: int) -> dict:
    text = str(row["text"]) if "text" in row.index and pd.notna(row["text"]) else ""
    # No reliable short title in text_units; use truncated lead + id
    title = f"unit_{idx}"
    if "human_readable_id" in row.index and pd.notna(row["human_readable_id"]):
        title = f"unit_{row['human_readable_id']}"
    if len(text) > 800:
        text = text[:800] + "..."
    return {"title": title, "text": text or title}


def build_prompt_docs(query: str, docs: list[dict]) -> list[dict]:
    """Match upstream get_prompt_docs formatting (Topic/Content numbering)."""
    retrieved = "Retrieved Content:\n" + "\n".join(
        f"{i+1}. Topic: {d['title']}\nContent: {d['text']}" for i, d in enumerate(docs)
    )
    return [
        {"role": "system", "content": SELECT_SYSTEM},
        {"role": "user", "content": f"Query: {query}\n{retrieved}"},
    ]


def parse_ids(raw: str) -> list[int]:
    if not raw or raw.strip().lower() == "none":
        return []
    return [int(x) for x in re.findall(r"\[(\d+)\]", raw)]


def k_from_ids(ids: list[int], pool_n: int) -> int:
    seen, uniq = set(), []
    for i in ids:
        if 1 <= i <= pool_n and i not in seen:
            seen.add(i)
            uniq.append(i)
    k = len(uniq) if uniq else 1
    return int(min(K_MAX, max(K_MIN, k)))


def dense_topn(corpus: str, qtype: str, qid: str, topn: int, tu: pd.DataFrame):
    qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
    Q = l2_normalize(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
    D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
    qi = next(i for i, q in enumerate(qs) if str(q["id"]) == str(qid))
    qtext = str(qs[qi].get("text") or "")
    order = np.argsort(-(D @ Q[qi]))[:topn]
    ctxs = []
    for di in order:
        di = int(di)
        if 0 <= di < len(tu):
            ctxs.append(row_to_ctx(tu.iloc[di], di))
        else:
            ctxs.append({"title": f"doc_{di}", "text": "(missing)"})
    return qtext, ctxs, [int(i) for i in order]


def list_blockers(model_id: str) -> list[str]:
    blockers = []
    try:
        import torch
        if not torch.cuda.is_available():
            blockers.append("CUDA unavailable")
        else:
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            name = torch.cuda.get_device_name(0)
            blockers.append(
                f"GPU {name} VRAM~{vram:.1f}GB — fp16 7B/8B needs ~14-16GB; "
                "official inference.py uses vLLM tensor_parallel_size=8"
            )
            if vram < 12:
                blockers.append(
                    "RTX 5070 laptop: DO NOT load DynamicRAG weights here "
                    "(GPU stability). Use a larger box or 4-bit later."
                )
    except Exception as e:
        blockers.append(f"torch probe failed: {e}")
    blockers.append(
        f"Weights {model_id} not loaded by design in this stub "
        "(no HF download / no vLLM / no transformers generate)."
    )
    blockers.append(
        "bitsandbytes is installed but still not used here per GPU-stability policy."
    )
    return blockers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Print one prompt (default)")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Report blockers; refuses to load HF/vLLM weights on this machine",
    )
    ap.add_argument("--emit", action="store_true", help="Full 360 CSV (not implemented)")
    ap.add_argument("--topn", type=int, default=DEFAULT_TOPN)
    ap.add_argument("--model", type=str, default=MODEL_7B)
    args = ap.parse_args()
    if not (args.dry_run or args.smoke or args.emit):
        args.dry_run = True

    if not DR.exists():
        raise SystemExit(f"DynamicRAG clone missing: {DR}")
    if not K3_CSV.exists():
        raise SystemExit(f"missing {K3_CSV}")

    k3 = pd.read_csv(K3_CSV)
    k3 = k3[k3.corpus.isin(CORPORA)].copy()
    k3["question_id"] = k3["question_id"].astype(str)
    # Prefer first ap_news row for a readable dry-run
    pref = k3[k3.corpus == "ap_news"]
    row = (pref if len(pref) else k3).iloc[0]
    corpus, qtype, qid = str(row.corpus), str(row.qtype), str(row.question_id)

    print(f"DynamicRAG clone: {DR}")
    print(f"Official infer: {DR / 'inference.py'} | top_inference.py")
    print(f"Templates: {DR / 'template'}")
    print(f"Model id (not loaded): {args.model}")
    print(f"Dry-run query: {corpus}/{qtype}/{qid} topn={args.topn}")

    tu = load_text_units(corpus)
    qtext, ctxs, dense_idx = dense_topn(corpus, qtype, qid, args.topn, tu)
    messages = build_prompt_docs(qtext, ctxs)

    print("--- system ---")
    print(messages[0]["content"][:400], "...")
    print("--- user (truncated) ---")
    user = messages[1]["content"]
    print(user[:1200])
    if len(user) > 1200:
        print(f"... [{len(user)} chars, {len(ctxs)} docs]")
    print(f"dense_indices[:5]={dense_idx[:5]}")
    print(f"parse demo: {parse_ids('[1], [3], [7]')} -> K={k_from_ids([1,3,7], args.topn)}")

    if args.smoke:
        print("--- SMOKE: weight load REFUSED (GPU stability) ---")
        for b in list_blockers(args.model):
            print(f"  blocker: {b}")
        print("Later: run on a multi-GPU host with official inference.py,")
        print("  then map id_list -> K; write k_budgets/per_query_dynamicrag_k.csv")
        print("  columns: corpus,qtype,scope,question_id,K,n_selected,topn,model,raw_response")

    if args.emit:
        raise SystemExit(
            "--emit not implemented (no full 360 / no weight load). "
            f"Target later: {OUT / 'per_query_dynamicrag_k.csv'}"
        )

    print(f"Docs: {DOCS}")
    print("Done stub. No HF download, no GPU model load, no AQ.")


if __name__ == "__main__":
    main()