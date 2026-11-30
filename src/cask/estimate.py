"""Resolve an estimate config and, when the arrays exist, write K-hat."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cask.config import load_corpora, load_estimate_config
from cask.method import (
    all_pairs_mean_cosine,
    between_document_mean_cosine,
    estimate_k,
    executed_k,
    l2_normalize,
    size_rescaled_k,
    soft_support,
    temperature_from_b,
)
from cask.paths import repo_root


def expand_inputs(cfg: dict, root: Path) -> list[Path]:
    corpora = load_corpora()
    paths: list[Path] = []
    seen: set[Path] = set()
    for template in cfg["inputs"]:
        for corpus in corpora["corpora"]:
            corpus_id = corpus["id"]
            qtypes = corpora["qtypes"] if "{qtype}" in template else [None]
            for qtype in qtypes:
                rel = template.format(corpus=corpus_id, qtype=qtype or "")
                path = root / rel
                if path not in seen:
                    seen.add(path)
                    paths.append(path)
    return paths


def describe(cfg: dict, root: Path | None = None) -> str:
    root = root or repo_root()
    lines = [
        f"id: {cfg.get('id', cfg.get('formula'))}",
        f"formula: {cfg['formula']}",
        f"b_definition: {cfg['b_definition']}",
        "estimator_cap: none",
        f"evaluation_pool: {cfg.get('evaluation_pool', 'not set')}",
        "l2_normalize: rows are normalized before cosine. A zero row raises.",
        "sigma: population standard deviation. A zero sigma raises.",
    ]
    if cfg["formula"] == "size_rescaled_nref":
        lines.append(f"n_ref: {cfg['n_ref']}")
        lines.append("note: size_rescaled_nref is the rule that matches the shipped 00 tables. It is not the paper formula.")
    else:
        lines.append("note: khat is K = max(1, ceil(T^2 * S_T)) from the paper.")
    lines.append("inputs:")
    missing = 0
    for path in expand_inputs(cfg, root):
        state = "present" if path.is_file() else "MISSING"
        if state == "MISSING":
            missing += 1
        lines.append(f"  {state}  {path.relative_to(root)}")
    lines.append(f"missing_inputs: {missing}")
    return "\n".join(lines)


def _b_for_corpus(cfg: dict, unit_rows: np.ndarray, corpus_id: str, root: Path) -> float:
    if cfg["b_definition"] == "all_pairs":
        return all_pairs_mean_cosine(unit_rows)
    parquet = root / "data" / corpus_id / "text_units.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(parquet)
    labels = pd.read_parquet(parquet, columns=["document_id"])["document_id"].astype(str).to_numpy()
    if len(labels) != len(unit_rows):
        raise RuntimeError(
            f"{corpus_id} document ids ({len(labels)}) do not match embedding rows ({len(unit_rows)})"
        )
    return between_document_mean_cosine(unit_rows, labels)


def run_estimate(config_path: Path, output: Path | None, dry_run: bool) -> int:
    cfg = load_estimate_config(config_path)
    root = repo_root()
    text = describe(cfg, root)
    print(text)
    if dry_run:
        print("dry_run: yes")
        print("network_calls: no")
        print("files_written: none")
        return 0
    if output is None:
        raise SystemExit("estimate requires --output. There is no default output path.")
    missing = [p for p in expand_inputs(cfg, root) if not p.is_file()]
    if missing:
        print("estimate refused because inputs are missing.")
        return 2
    shipped = root / "results" / "paper"
    resolved_out = output if output.is_absolute() else root / output
    if shipped in resolved_out.resolve().parents or resolved_out.resolve() == shipped:
        raise SystemExit("refusing to write inside results/paper. Pass an output path under results/runs.")
    corpora = load_corpora()
    rows: list[dict] = []
    pool = cfg.get("evaluation_pool")
    for corpus in corpora["corpora"]:
        corpus_id = corpus["id"]
        doc_template = next(item for item in cfg["inputs"] if item.endswith("_doc_emb.npy"))
        doc_path = root / doc_template.format(corpus=corpus_id, qtype="")
        documents = l2_normalize(np.load(doc_path))
        b = _b_for_corpus(cfg, documents, corpus_id, root)
        temperature = temperature_from_b(b)
        for qtype in corpora["qtypes"]:
            query_path = None
            question_path = None
            for template in cfg["inputs"]:
                rel = template.format(corpus=corpus_id, qtype=qtype)
                if "{qtype}" in template and rel.endswith("_q_emb.npy"):
                    query_path = root / rel
                if rel.endswith(f"{qtype}.json"):
                    question_path = root / rel
            if query_path is None or question_path is None:
                raise RuntimeError(f"config inputs do not name a query matrix and a question file for {qtype}")
            questions = json.loads(question_path.read_text(encoding="utf-8"))
            queries = l2_normalize(np.load(query_path))
            if len(queries) != len(questions):
                raise RuntimeError(f"{corpus_id}/{qtype} has {len(queries)} embeddings and {len(questions)} questions")
            for question, query in zip(questions, queries):
                scores = documents @ query
                support = soft_support(scores, temperature)
                if cfg["formula"] == "khat":
                    k_hat = estimate_k(scores, temperature)
                else:
                    k_hat = size_rescaled_k(support, len(documents), int(cfg["n_ref"]))
                record = {
                    "corpus": corpus_id,
                    "qtype": qtype,
                    "question_id": str(question["id"]),
                    "b": b,
                    "temperature": temperature,
                    "raw_support": support,
                    "K_hat": k_hat,
                }
                if pool is not None:
                    record["K_eval"] = executed_k(k_hat, int(pool))
                    record["evaluation_pool"] = int(pool)
                rows.append(record)
    frame = pd.DataFrame(rows)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(resolved_out, index=False)
    print(f"wrote {resolved_out.relative_to(root)} rows={len(frame)}")
    return 0
