"""Stratified GTE top-500 relevance-annotation pilot for the three main corpora.

This runner is deliberately workspace-local and resumable.  It selects five
queries at fixed, spread-out positions from each corpus/qtype (60 queries),
retrieves the current GTE dense top 500, and asks Gemini 2.5 Flash to assign
0--3 passage-relevance labels in batches of 25.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI


WS = Path(__file__).resolve().parents[1]
BQED = WS / "benchmarkqed"
DATA = WS / "data"
EMB = WS / "embeddings_gte-large-en-v1.5"
PILOT_OUT = WS / "results" / "gte_mainline" / "relevance_annotations" / "pilot_top500_stratified"
REMAINING_OUT = WS / "results" / "gte_mainline" / "relevance_annotations" / "full_top500_remaining"
OUT = PILOT_OUT
KEY_ENV = WS.parent / "benchmarkqed" / ".env"

CORPORA = ("ap_news", "podcast", "ect_qa")
QTYPES = ("activity_global", "activity_local", "data_global", "data_local")
SAMPLE_INDICES = (0, 7, 14, 22, 29)
MODEL = "gemini-2.5-flash"
OPENROUTER_MODEL = "google/gemini-2.5-flash"
BACKEND = "openrouter"
TOP_K = 500
BATCH_SIZE = 25
SHUFFLE_SEED = 1729

SYSTEM_PROMPT = """You are a relevance assessor for an information retrieval system. Judge whether each text chunk is relevant to the query.

Use this four-level scale:
3 = Essential: directly answers a core aspect; a strong answer would be incomplete without it.
2 = Supporting: useful background or supplementary evidence that improves a comprehensive answer.
1 = Topical but not useful: related subject matter, but it would not help answer this query.
0 = Irrelevant: no meaningful connection to the query.

Apply this decision process: identify the query intent; identify what information the chunk contributes; decide whether a good answer would actually use it; then assign the label. For broad queries, multiple chunks may be useful. For narrow queries, require specific evidence. Do not equate keyword overlap with relevance. When uncertain between adjacent labels, choose the lower label.

Return only a JSON array with one object per supplied chunk:
[{"chunk_id": 123, "label": 0, "reason": "One concise sentence."}]"""


@dataclass
class Task:
    corpus: str
    qtype: str
    query_index: int
    query_id: str
    query_text: str
    q_emb: np.ndarray
    texts: list[str]
    doc_embs: np.ndarray


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_tasks(scope: str) -> list[Task]:
    tasks: list[Task] = []
    for corpus in CORPORA:
        texts = pd.read_parquet(DATA / corpus / "text_units.parquet")["text"].astype(str).tolist()
        docs = np.load(EMB / f"{corpus}_doc_emb.npy", mmap_mode="r")
        if len(texts) != len(docs):
            raise ValueError(f"{corpus}: {len(texts)} texts != {len(docs)} embeddings")
        for qtype in QTYPES:
            questions = json.loads((BQED / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            qembs = np.load(EMB / f"{corpus}_{qtype}_q_emb.npy")
            if len(questions) != len(qembs):
                raise ValueError(f"{corpus}/{qtype}: query/embedding mismatch")
            indices = SAMPLE_INDICES if scope == "pilot" else tuple(i for i in range(len(questions)) if i not in SAMPLE_INDICES)
            for idx in indices:
                q = questions[idx]
                tasks.append(Task(corpus, qtype, idx, q["id"], q["text"], qembs[idx], texts, docs))
    return tasks


def prepare_batches(tasks: list[Task]) -> list[dict]:
    batches: list[dict] = []
    for task in tasks:
        scores = task.doc_embs @ task.q_emb
        top = np.argsort(scores)[::-1][:TOP_K]
        for start in range(0, TOP_K, BATCH_SIZE):
            batch_idx = start // BATCH_SIZE
            ids = [int(x) for x in top[start : start + BATCH_SIZE]]
            chunks = [
                {
                    "chunk_id": cid,
                    "original_chunk_index": cid,
                    "chunk_rank": start + offset + 1,
                    "chunk_text": task.texts[cid],
                    "cosine_score": float(scores[cid]),
                }
                for offset, cid in enumerate(ids)
            ]
            shuffled = chunks[:]
            random.Random(f"{SHUFFLE_SEED}:{task.query_id}:{batch_idx}").shuffle(shuffled)
            block = "".join(f"--- Chunk {c['chunk_id']} ---\n{c['chunk_text']}\n\n" for c in shuffled)
            batch_id = f"{task.corpus}__{task.qtype}__{task.query_id}__batch{batch_idx:02d}"
            batches.append(
                {
                    "batch_id": batch_id,
                    "corpus": task.corpus,
                    "qtype": task.qtype,
                    "query_index": task.query_index,
                    "query_id": task.query_id,
                    "query_text": task.query_text,
                    "batch_index": batch_idx,
                    "top_k": TOP_K,
                    "batch_size": BATCH_SIZE,
                    "chunk_count": len(shuffled),
                    "chunks": shuffled,
                    "user_prompt": f"## Query\n{task.query_text}\n\n## Chunks to assess\n{block}",
                }
            )
    return batches


def parse_response(raw: str, batch: dict) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    expected = {c["chunk_id"]: c for c in batch["chunks"]}
    try:
        clean = raw.strip()
        if clean.startswith("```"):
            clean = clean.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        items = json.loads(clean)
        if not isinstance(items, list):
            raise ValueError("response is not a JSON array")
    except Exception as exc:
        return [], [{"batch_id": batch["batch_id"], "error_type": "invalid_json", "message": str(exc)}]

    rows: list[dict] = []
    seen: set[int] = set()
    for item in items:
        try:
            cid = int(item["chunk_id"])
            label = int(item["label"])
            reason = str(item["reason"]).strip()
            if cid not in expected or cid in seen or label not in (0, 1, 2, 3) or not reason:
                raise ValueError(f"invalid item: {item!r}")
            seen.add(cid)
            c = expected[cid]
            rows.append(
                {
                    "corpus": batch["corpus"],
                    "qtype": batch["qtype"],
                    "query_id": batch["query_id"],
                    "query_text": batch["query_text"],
                    "batch_id": batch["batch_id"],
                    "chunk_id": cid,
                    "original_chunk_index": cid,
                    "chunk_rank": c["chunk_rank"],
                    "cosine_score": c["cosine_score"],
                    "chunk_text": c["chunk_text"],
                    "label": label,
                    "reason": reason,
                }
            )
        except Exception as exc:
            errors.append({"batch_id": batch["batch_id"], "error_type": "invalid_item", "message": str(exc)})
    for cid in sorted(set(expected) - seen):
        errors.append({"batch_id": batch["batch_id"], "error_type": "missing_chunk", "message": str(cid)})
    return rows, errors


def usage_dict(response) -> dict:
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        if hasattr(usage, "model_dump"):
            return usage.model_dump(exclude_none=True)
        return {k: getattr(usage, k) for k in dir(usage) if k.endswith("token_count") and not k.startswith("_")}
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or prompt + completion)
    return {"prompt_token_count": prompt, "candidates_token_count": completion, "total_token_count": total}


_local = threading.local()
_fatal_stop = threading.Event()


def get_client():
    if not hasattr(_local, "client"):
        if BACKEND == "openrouter":
            _local.client = OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url="https://openrouter.ai/api/v1",
                timeout=180.0,
                default_headers={"HTTP-Referer": "https://adaptive-k.local", "X-Title": "adaptive-k relevance annotation"},
            )
        else:
            _local.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _local.client


def model_response(batch: dict, max_tokens: int):
    client = get_client()
    if BACKEND == "openrouter":
        response = client.chat.completions.create(
            model=OPENROUTER_MODEL,
            temperature=0.0,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": batch["user_prompt"]},
            ],
            extra_body={"reasoning": {"effort": "none"}},
        )
        return response, (response.choices[0].message.content or "").strip()
    response = client.models.generate_content(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
        contents=batch["user_prompt"],
    )
    return response, (response.text or "").strip()


def run_batch(batch: dict, max_tokens: int) -> tuple[str, int, int]:
    if _fatal_stop.is_set():
        return "stopped", 0, 0
    raw_dir, parsed_dir, error_dir, usage_dir = (OUT / x for x in ("raw_responses", "parsed_batches", "error_batches", "usage"))
    parsed_path = parsed_dir / f"{batch['batch_id']}.jsonl"
    error_path = error_dir / f"{batch['batch_id']}.jsonl"
    if parsed_path.exists() and error_path.exists():
        rows, errors = read_jsonl(parsed_path), read_jsonl(error_path)
        if len(rows) == batch["chunk_count"] and not errors:
            return "resume", len(rows), 0

    last_exc: Exception | None = None
    for attempt in range(6):
        try:
            response, raw = model_response(batch, max_tokens)
            rows, errors = parse_response(raw, batch)
            raw_dir.mkdir(parents=True, exist_ok=True)
            parsed_dir.mkdir(parents=True, exist_ok=True)
            error_dir.mkdir(parents=True, exist_ok=True)
            usage_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{batch['batch_id']}.txt").write_text(raw, encoding="utf-8")
            write_jsonl(parsed_path, rows)
            write_jsonl(error_path, errors)
            (usage_dir / f"{batch['batch_id']}.json").write_text(
                json.dumps({"batch_id": batch["batch_id"], "backend": BACKEND,
                            "model": OPENROUTER_MODEL if BACKEND == "openrouter" else MODEL,
                            **usage_dict(response)}, indent=2),
                encoding="utf-8",
            )
            return "done", len(rows), len(errors)
        except Exception as exc:
            last_exc = exc
            message = str(exc).lower()
            # OpenRouter may return HTTP 402 for a temporary per-account
            # in-flight spending cap.  This is not an exhausted balance: the
            # response explicitly asks us to retry after active requests settle.
            if (
                "in_flight_budget_exhausted" in message
                or "retry after in-flight requests settle" in message
            ):
                if attempt < 5:
                    time.sleep(125)
                    continue
                raise RuntimeError(f"temporary in-flight budget persisted: {exc}") from exc
            if "402" in message or "prepayment credits are depleted" in message:
                _fatal_stop.set()
                raise RuntimeError(f"fatal billing stop: {exc}") from exc
            if attempt < 5:
                time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"{batch['batch_id']} failed after retries: {last_exc}")


def repair_batch(batch: dict, max_tokens: int) -> tuple[str, int, int]:
    """Ask only for missing chunk ids, then merge them into the saved batch."""
    parsed_path = OUT / "parsed_batches" / f"{batch['batch_id']}.jsonl"
    error_path = OUT / "error_batches" / f"{batch['batch_id']}.jsonl"
    existing = read_jsonl(parsed_path)
    have = {int(r["chunk_id"]) for r in existing}
    missing_chunks = [c for c in batch["chunks"] if int(c["chunk_id"]) not in have]
    if not missing_chunks:
        write_jsonl(error_path, [])
        return "already-complete", len(existing), 0
    block = "".join(f"--- Chunk {c['chunk_id']} ---\n{c['chunk_text']}\n\n" for c in missing_chunks)
    repair = dict(batch)
    repair["chunks"] = missing_chunks
    repair["chunk_count"] = len(missing_chunks)
    repair["user_prompt"] = (
        f"## Query\n{batch['query_text']}\n\n## Chunks to assess\n{block}\n"
        "Return one JSON object for every supplied chunk; do not omit any chunk."
    )
    response, raw = model_response(repair, max_tokens)
    new_rows, errors = parse_response(raw, repair)
    merged = {int(r["chunk_id"]): r for r in existing}
    merged.update({int(r["chunk_id"]): r for r in new_rows})
    merged_rows = sorted(merged.values(), key=lambda r: int(r["chunk_rank"]))
    still_missing = sorted({int(c["chunk_id"]) for c in batch["chunks"]} - set(merged))
    final_errors = errors + [
        {"batch_id": batch["batch_id"], "error_type": "missing_chunk", "message": str(cid)}
        for cid in still_missing
        if not any(e.get("error_type") == "missing_chunk" and e.get("message") == str(cid) for e in errors)
    ]
    write_jsonl(parsed_path, merged_rows)
    write_jsonl(error_path, final_errors)
    repair_dir = OUT / "repairs"
    repair_dir.mkdir(parents=True, exist_ok=True)
    (repair_dir / f"{batch['batch_id']}.txt").write_text(raw, encoding="utf-8")
    (OUT / "usage" / f"{batch['batch_id']}__repair.json").write_text(
        json.dumps({"batch_id": batch["batch_id"], "backend": BACKEND,
                    "model": OPENROUTER_MODEL if BACKEND == "openrouter" else MODEL,
                    **usage_dict(response)}, indent=2),
        encoding="utf-8",
    )
    return "repaired", len(merged_rows), len(final_errors)


def aggregate(batches: list[dict]) -> tuple[int, int, dict]:
    rows: list[dict] = []
    errors: list[dict] = []
    for p in sorted((OUT / "parsed_batches").glob("*.jsonl")):
        rows.extend(read_jsonl(p))
    for p in sorted((OUT / "error_batches").glob("*.jsonl")):
        errors.extend(read_jsonl(p))
    rows.sort(key=lambda x: (x["corpus"], x["qtype"], x["query_id"], x["chunk_rank"]))
    write_jsonl(OUT / "annotations.jsonl", rows)
    write_jsonl(OUT / "errors.jsonl", errors)
    if rows:
        with (OUT / "annotations.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    totals: dict[str, int] = {}
    for p in (OUT / "usage").glob("*.json"):
        u = json.loads(p.read_text(encoding="utf-8"))
        for key, value in u.items():
            if key.endswith("token_count") and isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + int(value)
    complete = sum(
        1
        for b in batches
        if len(read_jsonl(OUT / "parsed_batches" / f"{b['batch_id']}.jsonl")) == b["chunk_count"]
        and not read_jsonl(OUT / "error_batches" / f"{b['batch_id']}.jsonl")
    )
    return len(rows), complete, totals


def main() -> None:
    global OUT, BACKEND
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-new-batches", type=int, default=0, help="0 means all remaining batches")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repair-missing", action="store_true")
    ap.add_argument("--scope", choices=("pilot", "remaining"), default="pilot")
    ap.add_argument("--backend", choices=("openrouter", "gemini"), default="openrouter")
    args = ap.parse_args()

    if WS.name != "residual_k3_workspace":
        raise RuntimeError(f"workspace guard failed: {WS}")
    load_dotenv(KEY_ENV)
    BACKEND = args.backend
    required_key = "OPENROUTER_API_KEY" if BACKEND == "openrouter" else "GEMINI_API_KEY"
    if not os.environ.get(required_key, "").strip() and not args.dry_run:
        raise RuntimeError(f"{required_key} not found in {KEY_ENV}")

    OUT = PILOT_OUT if args.scope == "pilot" else REMAINING_OUT
    tasks = load_tasks(args.scope)
    batches = prepare_batches(tasks)
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "selected_queries.jsonl", [
        {"corpus": t.corpus, "qtype": t.qtype, "query_index": t.query_index,
         "query_id": t.query_id, "query_text": t.query_text} for t in tasks
    ])
    write_jsonl(OUT / "request_manifest.jsonl", batches)
    print(f"workspace={WS}")
    print(f"queries={len(tasks)} batches={len(batches)} judgments={len(tasks) * TOP_K}")
    if args.dry_run:
        return

    remaining = []
    for b in batches:
        pp = OUT / "parsed_batches" / f"{b['batch_id']}.jsonl"
        ep = OUT / "error_batches" / f"{b['batch_id']}.jsonl"
        if pp.exists() and ep.exists() and len(read_jsonl(pp)) == b["chunk_count"] and not read_jsonl(ep):
            continue
        remaining.append(b)
    if args.max_new_batches:
        remaining = remaining[: args.max_new_batches]
    print(f"remaining_to_run={len(remaining)} workers={args.workers} repair_missing={args.repair_missing} backend={BACKEND}")

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        worker_fn = repair_batch if args.repair_missing else run_batch
        futures = {pool.submit(worker_fn, b, args.max_tokens): b for b in remaining}
        for n, future in enumerate(as_completed(futures), start=1):
            b = futures[future]
            try:
                status, parsed, errs = future.result()
                print(f"[{n}/{len(remaining)}] {status} {b['batch_id']} parsed={parsed} errors={errs}", flush=True)
            except Exception as exc:
                failures += 1
                print(f"[{n}/{len(remaining)}] FAILED {b['batch_id']}: {exc}", flush=True)
                if "fatal billing stop" in str(exc).lower():
                    _fatal_stop.set()
                    for queued in futures:
                        queued.cancel()

    nrows, complete, usage = aggregate(batches)
    print(f"annotations={nrows} complete_batches={complete}/{len(batches)} failures={failures}")
    print("usage=" + json.dumps(usage, sort_keys=True))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
