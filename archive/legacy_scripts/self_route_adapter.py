#!/usr/bin/env python3
"""Self-Route effective-K emission (K-only; no full long-form AQ answers).

Upstream idea: work/taa-k/Self-Route.py (two-tier: seed passages -> LLM;
if answer is \"unanswerable\" escalate to larger context).

This adapter:
  - Fair shell (same as residual AQ): dense top-350 -> bge-reranker-v2-m3 -> top-K
  - Tiers: K_seed=10, K_full=300 (locked)
  - K-only: one seed-tier LLM route call per query; NO second-tier full generation
  - effective_K in {10, 300}; escalated flag from route decision

LLM: OpenRouter + google/gemini-2.5-flash (same as residual ect / matched-budget AQ).

Default: --smoke (1-2 queries per corpus). Pass --emit for full 360.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = _REPO
WS = _REPO
B = WS / "benchmarkqed"
EMB = B / "embeddings"
DATA = WS / "data"
OUT = WS / "archive" / "residual_k3" / "k_budgets"
CACHE_PATH = WS / "bge_m3_cache.json"
K3_CSV = OUT / "per_query_k3.csv"
CSV_PATH = OUT / "per_query_self_route.csv"
SUMMARY_PATH = OUT / "SUMMARY_self_route.md"
LOG_PATH = OUT / "self_route_emit.log"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
K_SEED = 10
K_FULL = 300
TOP_POOL = 350
GEN_MODEL = "google/gemini-2.5-flash"
LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_WORKERS = 4
MAX_CONTEXT_CHARS = 120_000
MAX_DRAFT_PREVIEW = 240
MAX_RETRY = 6

# Official Self-Route seed prompt (work/taa-k/Self-Route.py), adapted for route logging.
ROUTE_PROMPT = (
    "Answer the question based on the given passages. Only give me the answer "
    "and do not output any other words. "
    'If the question cannot be answered based on the information in the article, '
    'write "unanswerable". '
    "The following are given passages. "
    "Text: {context}\n"
    "Answer the question based on the given passages. Only give me the answer "
    "and do not output any other words. "
    'If the question cannot be answered based on the information in the article, '
    'write "unanswerable". '
    "Question: {question}\n"
    "Answer:"
)

CSV_FIELDS = [
    "corpus",
    "qtype",
    "question_id",
    "scope",
    "effective_K",
    "escalated",
    "route_decision",
    "seed_k",
    "full_k",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "draft_preview",
    "rerank_source",
    "model",
    "error",
]

_lock = threading.Lock()
_client: OpenAI | None = None


def log(msg: str) -> None:
    line = msg if msg.endswith("\n") else msg
    print(line, flush=True)
    with _lock:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + ("\n" if not line.endswith("\n") else ""))


def set_below_normal_priority() -> None:
    try:
        import ctypes

        # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000
        )
        log("process priority set to BelowNormal")
    except Exception as e:
        log(f"priority set skipped: {type(e).__name__}: {e}")


def get_client() -> OpenAI:
    global _client
    if _client is not None:
        return _client
    load_dotenv(B / ".env")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("missing OPENROUTER_API_KEY in env / benchmarkqed/.env")
    _client = OpenAI(
        api_key=key,
        base_url=LLM_BASE_URL,
        timeout=120.0,
        default_headers={
            "HTTP-Referer": "https://adaptive-k.local",
            "X-Title": "adaptive-k self-route k-only",
        },
    )
    return _client


def norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def scope_of(qtype: str) -> str:
    return "global" if "global" in qtype else "local"


def load_done_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    done: set[tuple[str, str, str]] = set()
    try:
        df = pd.read_csv(path)
    except Exception:
        return set()
    if df.empty:
        return set()
    for r in df.itertuples(index=False):
        if getattr(r, "error", None) and str(r.error).strip() not in ("", "nan", "None"):
            # allow retry of errored rows
            continue
        done.add((str(r.corpus), str(r.qtype), str(r.question_id)))
    return done


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with _lock:
        with path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if write_header:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def build_jobs(smoke: bool, smoke_n: int) -> list[dict]:
    k3 = pd.read_csv(K3_CSV)
    k3["question_id"] = k3["question_id"].astype(str)
    k3 = k3[k3["corpus"].isin(CORPORA)].copy()
    keyset = {(r.corpus, r.qtype, str(r.question_id)) for r in k3.itertuples()}

    ce = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    texts: dict[str, list[str]] = {}
    for corpus in CORPORA:
        pq = pd.read_parquet(DATA / corpus / "text_units.parquet")
        texts[corpus] = pq["text"].astype(str).tolist()

    emb_docs: dict[str, np.ndarray] = {}
    for corpus in CORPORA:
        emb_docs[corpus] = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))

    jobs: list[dict] = []
    per_corpus_count: dict[str, int] = {c: 0 for c in CORPORA}

    for corpus in CORPORA:
        D = emb_docs[corpus]
        for qtype in QTYPES:
            qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            Q = norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            for q, qe in zip(qs, Q):
                qid = str(q["id"])
                if (corpus, qtype, qid) not in keyset:
                    continue
                if smoke and per_corpus_count[corpus] >= smoke_n:
                    continue

                order = np.argsort(-(D @ qe))
                top350 = order[:TOP_POOL]
                scores = []
                missing = 0
                for cid in top350:
                    key = f"{corpus}|{qtype}|{qid}|{int(cid)}"
                    if key in ce:
                        scores.append(float(ce[key]))
                    else:
                        scores.append(float("nan"))
                        missing += 1
                scores_arr = np.asarray(scores, dtype=np.float64)
                if missing == 0:
                    rr = top350[np.argsort(-scores_arr)]
                    rerank_source = "bge_m3_cache"
                elif missing < len(top350):
                    # partial cache: rank known first by score, unknowns by dense order
                    known = ~np.isnan(scores_arr)
                    known_idx = np.where(known)[0]
                    unk_idx = np.where(~known)[0]
                    known_sorted = known_idx[np.argsort(-scores_arr[known_idx])]
                    rr = np.concatenate([top350[known_sorted], top350[unk_idx]])
                    rerank_source = "bge_partial_dense"
                else:
                    rr = top350  # already dense-sorted
                    rerank_source = "dense_fallback"

                seed_ids = [int(i) for i in rr[:K_SEED]]
                seed_chunks = [texts[corpus][i] for i in seed_ids]
                jobs.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        question_id=qid,
                        scope=scope_of(qtype),
                        question=str(q["text"]),
                        seed_chunks=seed_chunks,
                        seed_ids=seed_ids,
                        rerank_source=rerank_source,
                    )
                )
                per_corpus_count[corpus] += 1

    log(
        f"built jobs={len(jobs)} smoke={smoke} per_corpus={dict(per_corpus_count)} "
        f"K_seed={K_SEED} K_full={K_FULL}"
    )
    return jobs


def parse_route(content: str) -> tuple[bool, str]:
    """Return (escalated, route_decision). escalated True -> NEED_MORE / K_FULL."""
    raw = (content or "").strip()
    normalized = raw.lower()
    # Paper-faithful: unanswerable => need more context
    if "unanswerable" in normalized:
        return True, "NEED_MORE"
    # Also accept explicit binary tags if model emits them
    if re.search(r"\bneed[_\s-]?more\b", normalized) or re.search(
        r"\binsufficient\b", normalized
    ):
        return True, "NEED_MORE"
    if not raw:
        return True, "NEED_MORE"
    return False, "ANSWERABLE"


def call_route(question: str, chunks: list[str]) -> dict:
    context = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(chunks))
    context = context[:MAX_CONTEXT_CHARS]
    prompt = ROUTE_PROMPT.format(context=context, question=question)
    client = get_client()
    last = None
    for attempt in range(MAX_RETRY):
        try:
            resp = client.chat.completions.create(
                model=GEN_MODEL,
                temperature=0.0,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            content = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
            total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else (
                prompt_tokens + completion_tokens
            )
            escalated, decision = parse_route(content)
            return dict(
                escalated=int(escalated),
                route_decision=decision,
                effective_K=K_FULL if escalated else K_SEED,
                draft_preview=content.replace("\n", " ")[:MAX_DRAFT_PREVIEW],
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                error="",
            )
        except Exception as e:
            last = e
            msg = str(e)
            if "402" in msg or "prepayment" in msg.lower() or "RESOURCE_EXHAUSTED" in msg:
                raise RuntimeError(f"Billing/quota error, stop: {msg[:300]}") from e
            m = re.search(r"try again in ([\d.]+)s", msg)
            time.sleep(min(float(m.group(1)), 45) if m else 3 * (attempt + 1))
    raise RuntimeError(f"route call failed after retries: {last}")


def process_job(job: dict) -> dict:
    try:
        route = call_route(job["question"], job["seed_chunks"])
        return dict(
            corpus=job["corpus"],
            qtype=job["qtype"],
            question_id=job["question_id"],
            scope=job["scope"],
            effective_K=route["effective_K"],
            escalated=route["escalated"],
            route_decision=route["route_decision"],
            seed_k=K_SEED,
            full_k=K_FULL,
            prompt_tokens=route["prompt_tokens"],
            completion_tokens=route["completion_tokens"],
            total_tokens=route["total_tokens"],
            draft_preview=route["draft_preview"],
            rerank_source=job["rerank_source"],
            model=GEN_MODEL,
            error=route.get("error", ""),
        )
    except Exception as e:
        return dict(
            corpus=job["corpus"],
            qtype=job["qtype"],
            question_id=job["question_id"],
            scope=job["scope"],
            effective_K="",
            escalated="",
            route_decision="",
            seed_k=K_SEED,
            full_k=K_FULL,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            draft_preview="",
            rerank_source=job["rerank_source"],
            model=GEN_MODEL,
            error=f"{type(e).__name__}: {str(e)[:300]}",
        )


def write_summary(df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Self-Route effective-K summary (K-only)",
        "",
        "Adapter: `scripts/self_route_adapter.py`.",
        "Upstream: `work/taa-k/Self-Route.py` (two-tier seed → escalate).",
        "",
        f"**Tiers (locked):** K_seed={K_SEED}, K_full={K_FULL}.",
        "**Fair shell:** dense top-350 → bge-reranker-v2-m3 → top-K evidence",
        "(same as residual AQ). Seed route uses top-10 after that shell.",
        "",
        "K-only mode: one seed-tier LLM call; NO second-tier full generation.",
        f"Model: `{GEN_MODEL}` via OpenRouter. Escalate if seed draft contains",
        '`unanswerable` (paper-faithful).',
        "",
        f"Rows: {len(df)}. Generated: {time.strftime('%Y-%m-%d %H:%M %Z')}.",
        "",
        "## Per corpus",
        "",
        "| corpus | n | escalate_rate | mean_K | median_K | n_at_10 | n_at_300 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for corpus, g in df.groupby("corpus", sort=True):
        n = len(g)
        esc = float(g["escalated"].astype(float).mean()) if n else 0.0
        mean_k = float(g["effective_K"].astype(float).mean()) if n else 0.0
        med_k = float(g["effective_K"].astype(float).median()) if n else 0.0
        n10 = int((g["effective_K"].astype(float) == K_SEED).sum())
        n300 = int((g["effective_K"].astype(float) == K_FULL).sum())
        lines.append(
            f"| {corpus} | {n} | {esc:.3f} | {mean_k:.2f} | {med_k:.1f} | {n10} | {n300} |"
        )

    n = len(df)
    esc = float(df["escalated"].astype(float).mean()) if n else 0.0
    mean_k = float(df["effective_K"].astype(float).mean()) if n else 0.0
    med_k = float(df["effective_K"].astype(float).median()) if n else 0.0
    n10 = int((df["effective_K"].astype(float) == K_SEED).sum())
    n300 = int((df["effective_K"].astype(float) == K_FULL).sum())
    lines += [
        "",
        "## Overall",
        "",
        f"| ALL | {n} | {esc:.3f} | {mean_k:.2f} | {med_k:.1f} | {n10} | {n300} |",
        "",
        "## By corpus x scope",
        "",
        "| corpus | scope | n | escalate_rate | mean_K | n_at_10 | n_at_300 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (corpus, scope), g in df.groupby(["corpus", "scope"], sort=True):
        n = len(g)
        esc = float(g["escalated"].astype(float).mean())
        mean_k = float(g["effective_K"].astype(float).mean())
        n10 = int((g["effective_K"].astype(float) == K_SEED).sum())
        n300 = int((g["effective_K"].astype(float) == K_FULL).sum())
        lines.append(
            f"| {corpus} | {scope} | {n} | {esc:.3f} | {mean_k:.2f} | {n10} | {n300} |"
        )

    if "total_tokens" in df.columns:
        tok = df["total_tokens"].astype(float).fillna(0)
        lines += [
            "",
            "## Routing token usage (seed call only)",
            "",
            f"- sum_total_tokens: {int(tok.sum())}",
            f"- mean_total_tokens: {tok.mean():.1f}",
            f"- mean_prompt_tokens: {df['prompt_tokens'].astype(float).fillna(0).mean():.1f}",
        ]
    if "rerank_source" in df.columns:
        vc = df["rerank_source"].value_counts().to_dict()
        lines += ["", "## Rerank source counts", "", str(vc)]
    err_n = 0
    if "error" in df.columns:
        err_n = int(df["error"].fillna("").astype(str).str.strip().ne("").sum())
    lines += ["", f"Errored rows (non-empty error): {err_n}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote summary {path}")


def run(jobs: list[dict], workers: int, out_csv: Path) -> pd.DataFrame:
    done = load_done_keys(out_csv)
    pending = [j for j in jobs if (j["corpus"], j["qtype"], j["question_id"]) not in done]
    log(f"resume: done={len(done)} pending={len(pending)} workers={workers}")

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_job, j): j for j in pending}
            finished = 0
            for fut in as_completed(futs):
                row = fut.result()
                append_row(out_csv, row)
                finished += 1
                if finished % 10 == 0 or finished == len(pending):
                    log(
                        f"progress {finished}/{len(pending)} "
                        f"last={row['corpus']}/{row['qtype']}/{row['question_id']} "
                        f"K={row.get('effective_K')} esc={row.get('escalated')} "
                        f"err={str(row.get('error') or '')[:80]}"
                    )

    df = pd.read_csv(out_csv)
    # Drop errored duplicates if later success exists
    df["_ok"] = df["error"].fillna("").astype(str).str.strip().eq("")
    df = df.sort_values("_ok").drop_duplicates(
        subset=["corpus", "qtype", "question_id"], keep="last"
    ).drop(columns=["_ok"])
    df.to_csv(out_csv, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1-2 queries per corpus")
    ap.add_argument("--smoke-n", type=int, default=2, help="queries per corpus in smoke")
    ap.add_argument("--emit", action="store_true", help="full 360 AQ set")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--out", type=Path, default=CSV_PATH)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    set_below_normal_priority()

    if not args.emit and not args.smoke:
        args.smoke = True  # safe default

    smoke = not args.emit
    # Separate smoke CSV so --emit starts clean / resume-safe on main path
    out_csv = OUT / "per_query_self_route_smoke.csv" if smoke else args.out

    log("=" * 60)
    log(f"Self-Route K-only start smoke={smoke} out={out_csv}")
    jobs = build_jobs(smoke=smoke, smoke_n=args.smoke_n)
    if not jobs:
        raise SystemExit("no jobs built — check k3 CSV / embeddings / cache")

    # Verify API before fan-out
    get_client()

    t0 = time.time()
    df = run(jobs, workers=args.workers, out_csv=out_csv)
    # For summary: prefer successful rows only
    ok = df[df["error"].fillna("").astype(str).str.strip().eq("")].copy()
    if len(ok) == 0:
        log("WARNING: no successful rows")
    else:
        summary_path = OUT / "SUMMARY_self_route_smoke.md" if smoke else SUMMARY_PATH
        write_summary(ok, summary_path)
    log(f"done in {time.time() - t0:.1f}s rows={len(df)} ok={len(ok)} path={out_csv}")


if __name__ == "__main__":
    main()
