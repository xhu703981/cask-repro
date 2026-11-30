"""Load the passage tables, query packs, and sentence maps the runners used.

Paper retrieval reads data/<corpus>/text_units.parquet. AP News and Podcast
rows are the GraphRAG / BenchmarkQED distribution. This stage does not
rechunk them. Earnings-call rows are the cl100k_base ingest. AutoQ's
o200k_base 600/100 cut is question generation and is not applied here.
"""

from __future__ import annotations

import json
from pathlib import Path

from cask.config import load_yaml
from cask.paths import repo_root


def need(cfg: dict, key: str):
    if key not in cfg:
        raise ValueError(f"corpus config is missing {key}")
    return cfg[key]


def load_corpus_config(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "corpora.yaml")
    cfg = load_yaml(path)
    for key in ("corpora", "qtypes", "units", "queries", "sentence_doc_map", "chunk_recipe"):
        if key not in cfg:
            raise ValueError(f"{path} is missing {key}")
    units = cfg["units"]
    for key in ("format", "columns"):
        if key not in units:
            raise ValueError(f"units is missing {key}")
    for column in ("text", "document_id", "n_tokens"):
        if column not in units["columns"]:
            raise ValueError(f"units.columns must name {column}")
    _check_recipes(cfg)
    return cfg


def _check_recipes(cfg: dict) -> None:
    recipes = cfg["chunk_recipe"]
    required = (
        "producer",
        "tokenizer",
        "window_tokens",
        "overlap_tokens",
        "rebuild_in_this_repo",
        "upstream",
        "evidence",
    )
    for corpus in cfg["corpora"]:
        recipe = recipes.get(corpus["id"])
        if recipe is None:
            raise ValueError(f"chunk_recipe is missing {corpus['id']}")
        missing = [key for key in required if key not in recipe]
        if missing:
            raise ValueError(f"chunk_recipe.{corpus['id']} is missing {missing}")
        producer = recipe["producer"]
        if producer == "graph_rag_distribution":
            if recipe["tokenizer"] is not None or recipe["rebuild_in_this_repo"]:
                raise ValueError(f"{corpus['id']} is an upstream parquet. This stage does not rechunk it.")
            if recipe["window_tokens"] != 600 or recipe["overlap_tokens"] != 100:
                raise ValueError(f"{corpus['id']} passage window must stay 600 with overlap 100")
        elif producer == "ingest_mhrag_ect":
            if recipe["tokenizer"] != "cl100k_base" or recipe["overlap_tokens"] != 0:
                raise ValueError("ect retrieval passages use cl100k_base with no overlap")
            if not recipe["rebuild_in_this_repo"]:
                raise ValueError("ect retrieval passages are built by the ingest recipe")
        elif producer != "fixture":
            raise ValueError(f"unknown chunk producer {producer}")
        autoq = recipe.get("autoq_internal")
        if autoq is not None:
            if autoq.get("applies_to") != "question_generation":
                raise ValueError(f"{corpus['id']} autoq_internal is not the retrieval cut")
            if autoq.get("tokenizer") == recipe["tokenizer"] and recipe["tokenizer"] is not None:
                raise ValueError(f"{corpus['id']} AutoQ encoding must stay separate from the passage tokenizer")


def token_windows(
    token_ids: list[int],
    *,
    window_tokens: int,
    overlap_tokens: int,
    short_tail_tokens: int | None,
    short_tail_policy: str | None,
) -> list[list[int]]:
    """Cut one document into windows.

    short_tail_policy merge_into_previous_or_drop is the ECT rule in the
    protocol: a tail shorter than short_tail_tokens is appended to the
    previous window, or dropped when it is the only window. overlap_tokens
    is the AP News and Podcast overlap. Both numbers come from the caller.
    """
    if window_tokens < 1:
        raise ValueError("window_tokens must be a positive integer")
    if overlap_tokens < 0 or overlap_tokens >= window_tokens:
        raise ValueError("overlap_tokens must be >= 0 and smaller than the window")
    if not token_ids:
        return []
    step = window_tokens - overlap_tokens
    windows = [token_ids[start : start + window_tokens] for start in range(0, len(token_ids), step)]
    if short_tail_policy is None:
        return windows
    if short_tail_policy != "merge_into_previous_or_drop":
        raise ValueError(f"unknown short_tail_policy {short_tail_policy}")
    if short_tail_tokens is None:
        raise ValueError("short_tail_policy requires short_tail_tokens")
    if len(windows) >= 2 and len(windows[-1]) < short_tail_tokens:
        windows[-2].extend(windows[-1])
        windows.pop()
    elif len(windows) == 1 and len(windows[0]) < short_tail_tokens:
        return []
    return windows


def chunk_text(
    text: str,
    *,
    encode,
    decode,
    window_tokens: int,
    min_keep: int,
) -> list[str]:
    """ECT-QA chunker from the parent script ingest_mhrag_ect.py lines 23-50.

    encode and decode are the tokenizer pair. The script uses tiktoken
    cl100k_base. A tail shorter than min_keep is merged into the previous
    chunk when the merge still fits in window_tokens, and dropped otherwise.
    A document that is itself shorter than min_keep is kept.
    """
    if window_tokens < 1 or min_keep < 1:
        raise ValueError("window_tokens and min_keep must be positive")
    text = (text or "").strip()
    if not text:
        return []
    ids = list(encode(text))
    if len(ids) <= window_tokens:
        return [text]
    chunks = [decode(ids[i : i + window_tokens]) for i in range(0, len(ids), window_tokens)]

    def n_tokens(value: str) -> int:
        return len(list(encode(value or "")))

    if len(chunks) >= 2 and n_tokens(chunks[-1]) < min_keep:
        merged = chunks[-2] + chunks[-1]
        if n_tokens(merged) <= window_tokens:
            chunks = chunks[:-2] + [merged]
        else:
            chunks = chunks[:-1]
    out: list[str] = []
    for piece in chunks:
        count = n_tokens(piece)
        if count >= min_keep:
            out.append(piece)
        elif out:
            candidate = out[-1] + piece
            if n_tokens(candidate) <= window_tokens:
                out[-1] = candidate
        elif count > 0:
            out.append(piece)
    return out


def load_queries(path: Path, id_field: str, text_field: str) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} is not a list of queries")
    out = []
    for row in rows:
        if id_field not in row or text_field not in row:
            raise ValueError(f"{path} rows need {id_field} and {text_field}")
        out.append({"id": str(row[id_field]), "text": str(row[text_field])})
    return out


def load_sentence_doc_map(path: Path) -> list[list]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} is not a list")
    for row in rows[:1]:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"{path} rows must be [sentence_index, document_id]")
    return rows


def load_units(path: Path, fmt: str, columns: dict) -> list[dict]:
    if fmt == "json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif fmt == "parquet":
        import pandas as pd

        frame = pd.read_parquet(path)
        rows = frame.to_dict(orient="records")
    else:
        raise ValueError(f"unknown units format {fmt}")
    out = []
    for index, row in enumerate(rows):
        missing = [name for name in columns.values() if name not in row]
        if missing:
            raise ValueError(f"{path} row {index} is missing {missing}")
        out.append(
            {
                "row": index,
                "text": str(row[columns["text"]]),
                "document_id": str(row[columns["document_id"]]),
                "n_tokens": int(row[columns["n_tokens"]]),
            }
        )
    return out


def describe(cfg: dict, root: Path) -> str:
    lines = ["stage: corpus", "network_calls: no"]
    units = cfg["units"]
    lines.append(f"units_format: {units['format']}")
    for corpus in cfg["corpora"]:
        rel = corpus["units"]
        path = root / rel
        lines.append(f"units {corpus['id']}: {'present' if path.is_file() else 'MISSING'} {rel}")
        recipe = cfg["chunk_recipe"][corpus["id"]]
        tokenizer = "null" if recipe["tokenizer"] is None else recipe["tokenizer"]
        rebuild = "yes" if recipe["rebuild_in_this_repo"] else "no"
        lines.append(
            f"recipe {corpus['id']}: producer={recipe['producer']} tokenizer={tokenizer} "
            f"window_tokens={recipe['window_tokens']} overlap_tokens={recipe['overlap_tokens']} rebuild={rebuild}"
        )
        lines.append(f"upstream {corpus['id']}: {recipe['upstream']}")
        autoq = recipe.get("autoq_internal")
        if autoq is not None:
            lines.append(
                f"autoq_not_passages {corpus['id']}: tokenizer={autoq['tokenizer']} "
                f"window_tokens={autoq['window_tokens']} overlap_tokens={autoq['overlap_tokens']} "
                f"applies_to={autoq['applies_to']} role={autoq['role']}"
            )
    q = cfg["queries"]
    lines.append(f"queries: {q['root']} id_field={q['id_field']} text_field={q['text_field']}")
    for corpus in cfg["corpora"]:
        for qtype in cfg["qtypes"]:
            rel = q["pattern"].format(root=q["root"], corpus=corpus["id"], qtype=qtype)
            path = root / rel
            lines.append(f"queries {corpus['id']} {qtype}: {'present' if path.is_file() else 'MISSING'} {rel}")
    for corpus_id, rel in cfg["sentence_doc_map"].items():
        if rel is None:
            lines.append(f"sentence_doc_map {corpus_id}: not in the snapshot")
            continue
        path = root / rel
        if path.is_file():
            count = len(load_sentence_doc_map(path))
            lines.append(f"sentence_doc_map {corpus_id}: present rows={count} {rel}")
        else:
            lines.append(f"sentence_doc_map {corpus_id}: MISSING {rel}")
    lines.append("files_written: none")
    return "\n".join(lines)
