#!/usr/bin/env python3
"""AB-RAG adaptive deepen loop adapted to residual-k3 stack (budget + answers).

Upstream (cloned):
  third_party/ab-rag/
  https://github.com/AnshKamthan/adaptive-budgeted-rag  (MIT)
  Paper: arXiv:2606.29090  configs/config.py + experiments/04_adaptive_loop.py

Paper defaults (CONFIG; NOT used as this run's defaults):
  K0=rerank_topk=5, k_step=5, T_max=3, tau=0.6,
  alpha=0.7, beta=0.05, gamma=0.25, n_consistency_samples=3.
  Implied schedule: K ∈ {5, 10, 15}. Conf = a*S1 + b*S2 + g*S3.

PROJECT-SCALE defaults (this workspace — NOT paper defaults):
  K0=10, k_step=50, T_max=9, tau=0.6 (same tau/weights/n_consistency).
  Schedule: {10, 60, 110, 160, 210, 260, 300, 300, 300}
  (natural K at step t = K0+(t-1)*k_step; clip K_MAX=300).
  Early-stop: if K already at K_MAX and conf < tau → budget_exhausted
  (do not spend more API rounds at the same clipped K).
  Archives:
    k_budgets/archive_paper_default_K15/  (paper K0=5,k_step=5,T_max=3)
    k_budgets/archive_project_kstep40/   (prior project K0=10,k_step=40,T_max=9)

Our adaptation:
  - Candidates = dense top-350 then bge-reranker-v2-m3 order (same as residual AQ)
  - Generator = OpenRouter google/gemini-2.5-flash (NO local HF LLM)
  - S1 = self-consistency (n=3, temp=0.7) — closed-API path like paper Claude
  - S2 = GPU-safe bag-of-words cosine (beta=0.05; ST skipped)
  - S3 = variance of our bge-m3 cache scores
  - Prompt = residual AQ GEN_PROMPT (comprehensive) for answer comparability
  - Token usage + wall_sec recorded per query (OpenRouter response.usage)
  - Paper-faithful: keep loop final answer as method ab_rag

Flags:
  --dry-run   build one query loop plan; NO API (default if nothing else)
  --limit N   smoke / partial API run for N queries
  --emit      write k_budgets/per_query_ab_rag.csv (+ answers if API ran)
  --K0 --k_step --T_max --tau  optional CLI overrides of project-scale defaults

Resume-safe: skips question_ids already present in per_query_ab_rag.csv (ONLY if
  row K0/k_step/T_max match CURRENT defaults) or matching answer files; flushes
  CSV after each new query.
Concurrency (ACTIVE):
  - within-step ThreadPoolExecutor for n_consistency samples
  - --workers N across-query ThreadPoolExecutor (default 2, cap 4) ACTIVE
GPU policy: never load local HF LLMs. BelowNormal priority when calling API.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from datetime import datetime
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = _REPO
WS = _REPO
AB = _REPO / "third_party" / "ab-rag"
B = WS / "benchmarkqed"
EMB = B / "embeddings"
DATA = WS / "data"
OUT = WS / "archive" / "residual_k3" / "k_budgets"
ANS_ROOT = WS / "results" / "answers"
CACHE_PATH = WS / "bge_m3_cache.json"
K3_CSV = OUT / "per_query_k3.csv"
EMIT_CSV = OUT / "per_query_ab_rag.csv"
SUMMARY_MD = OUT / "SUMMARY_ab_rag.md"
DOCS = WS / "archive" / "residual_k3" / "docs" / "BASELINES_ab_rag.md"
TRACE_DIR = WS / "results" / "ab_rag_traces"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
TOP_POOL = 350
K_MIN, K_MAX = 1, 300

# Paper CONFIG (configs/config.py) — documented only; NOT module defaults:
#   PAPER_K0, PAPER_K_STEP, PAPER_T_MAX = 5, 5, 3  → schedule {5,10,15}

# PROJECT-SCALE defaults (NOT paper): hit method K_max≈300
K0 = 10
K_STEP = 50
T_MAX = 9
TAU = 0.6
ALPHA, BETA, GAMMA = 0.7, 0.05, 0.25
N_CONSISTENCY = 3
GEN_MODEL = "google/gemini-2.5-flash"
METHOD = "ab_rag"
IO_LOCK = threading.RLock()  # CSV/answer/trace writes under --workers (reentrant)
MAX_CONTEXT_CHARS = 3_800_000
MAX_OUT_TOKENS = 2048  # residual uses large; paper used 64 — keep room for AQ prose

# Rough gemini-2.5-flash OpenRouter list rates ($/1M) for SUMMARY note
FLASH_IN_PER_M = 0.30
FLASH_OUT_PER_M = 2.50

GEN_PROMPT = (
    "Based on the following context, answer the question. Be comprehensive and "
    "specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
)

load_dotenv(B / ".env")


def set_below_normal() -> None:
    """Windows: BelowNormal so GPU/desktop stay responsive."""
    try:
        import ctypes

        BELOW_NORMAL = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL)
        print("process priority: BelowNormal", flush=True)
    except Exception as e:
        print(f"priority skip: {e}", flush=True)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def bow_cosine_01(a: str, b: str) -> float:
    """S2 GPU-safe substitute for SentenceTransformer cosine → [0,1]."""
    ta, tb = tok(a), tok(b)
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    keys = set(ca) | set(cb)
    va = np.array([ca[k] for k in keys], dtype=np.float64)
    vb = np.array([cb[k] for k in keys], dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    cos = float(np.dot(va, vb) / denom)  # [0,1] for nonneg bags
    return float(np.clip(cos, 0.0, 1.0))


def retrieval_score_variance(rerank_scores: list[float]) -> float:
    """Paper confidence.retrieval_score_variance (S3)."""
    s = np.array(rerank_scores, dtype=np.float64)
    if s.size <= 1:
        return 0.0
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return 0.0
    s_norm = (s - lo) / (hi - lo)
    return float(np.clip(s_norm.var(), 0.0, 1.0))


def combined_conf(c_tok: float, c_con: float, v_ret: float) -> float:
    conf = ALPHA * c_tok + BETA * c_con + GAMMA * v_ret
    return float(np.clip(conf, 0.0, 1.0))


def norm_answer(s: str) -> str:
    return " ".join((s or "").lower().strip().split())


def openrouter_client():
    from openai import OpenAI

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("missing OPENROUTER_API_KEY (benchmarkqed/.env)")
    return OpenAI(
        api_key=key,
        base_url="https://openrouter.ai/api/v1",
        timeout=180.0,
        default_headers={
            "HTTP-Referer": "https://adaptive-k.local",
            "X-Title": "adaptive-k ab-rag",
        },
    )


def _usage_from_resp(resp) -> dict:
    """Extract OpenRouter/OpenAI usage; zeros if missing."""
    u = getattr(resp, "usage", None)
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    pt = int(getattr(u, "prompt_tokens", 0) or 0)
    ct = int(getattr(u, "completion_tokens", 0) or 0)
    tt = int(getattr(u, "total_tokens", 0) or (pt + ct))
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}


def call_gen(client, question: str, chunks: list[str], temperature: float) -> tuple[str, dict]:
    """Return (text, usage_dict) from OpenRouter response.usage."""
    context = "\n\n---\n\n".join(chunks)[:MAX_CONTEXT_CHARS]
    last = None
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=GEN_MODEL,
                temperature=temperature,
                max_tokens=MAX_OUT_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": GEN_PROMPT.format(context=context, question=question),
                    }
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            return text, _usage_from_resp(resp)
        except Exception as e:
            last = e
            msg = str(e)
            if "402" in msg or "prepayment" in msg.lower():
                raise RuntimeError(f"Billing/quota: {msg[:300]}") from e
            m = re.search(r"retry in ([\d.]+)s", msg, flags=re.I) or re.search(
                r"try again in ([\d.]+)s", msg, flags=re.I
            )
            wait = float(m.group(1)) + 2 if m else 5 * (attempt + 1)
            wait = min(max(wait, 5), 120)
            print(f"  gen retry {attempt+1}/6 wait={wait:.0f}s: {msg[:140]}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"generation failed: {last}")


def self_consistency_generate(client, question: str, chunks: list[str]) -> dict:
    """Paper Claude/Ollama S1 path: n samples @ temp>0, modal answer + agreement.

    Within-step concurrency: fire all N_CONSISTENCY calls in parallel
    (ThreadPoolExecutor, max_workers=N_CONSISTENCY). Modal logic unchanged.
    """
    samples: list[str] = [""] * N_CONSISTENCY
    usages: list[dict] = [{} for _ in range(N_CONSISTENCY)]

    def _one(i: int):
        text, usage = call_gen(client, question, chunks, temperature=0.7)
        return i, text, usage

    with ThreadPoolExecutor(max_workers=N_CONSISTENCY) as pool:
        futs = [pool.submit(_one, i) for i in range(N_CONSISTENCY)]
        for fut in as_completed(futs):
            i, text, usage = fut.result()  # propagate Billing/quota etc.
            samples[i] = text
            usages[i] = usage

    usage_sum = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in usages:
        for k in usage_sum:
            usage_sum[k] += int(usage.get(k, 0) or 0)
    norms = [norm_answer(s) for s in samples]
    counts = Counter(norms)
    modal_norm, modal_count = counts.most_common(1)[0]
    consistency = modal_count / max(len(samples), 1)
    answer = next(s for s in samples if norm_answer(s) == modal_norm)
    return {
        "answer": answer,
        "self_consistency": float(consistency),
        "samples": samples,
        "signal1_kind": "self_consistency",
        "usage": usage_sum,
    }


def load_text_units(corpus: str) -> tuple[list[str], list[int]]:
    pq = pd.read_parquet(DATA / corpus / "text_units.parquet")
    texts = pq["text"].astype(str).tolist()
    ntok = (
        pq["n_tokens"].astype(int).tolist()
        if "n_tokens" in pq.columns
        else [max(1, len(t) // 4) for t in texts]
    )
    return texts, ntok


def bge_ordered_pool(
    corpus: str,
    qtype: str,
    qid: str,
    q_emb: np.ndarray,
    D: np.ndarray,
    texts: list[str],
    ce: dict,
) -> tuple[list[int], list[float], list[str]]:
    """Dense top-350 → bge reorder; return (doc_ids, ce_scores, texts) aligned."""
    order = np.argsort(-(D @ q_emb))[:TOP_POOL]
    scores = []
    for cid in order:
        key = f"{corpus}|{qtype}|{qid}|{int(cid)}"
        if key not in ce:
            scores.append(-1e9)
        else:
            scores.append(float(ce[key]))
    scores_a = np.asarray(scores, dtype=np.float64)
    rr = order[np.argsort(-scores_a)]
    rr_scores = scores_a[np.argsort(-scores_a)]
    rr_texts = [texts[int(i)] if 0 <= int(i) < len(texts) else "" for i in rr]
    return [int(i) for i in rr], [float(x) for x in rr_scores], rr_texts


def plan_loop_ks() -> list[int]:
    """Project-scale schedule; each step clipped to [K_MIN, K_MAX]=[1,300]."""
    ks, k = [], K0
    for _t in range(1, T_MAX + 1):
        ks.append(int(min(K_MAX, max(K_MIN, k))))
        k += K_STEP
    return ks


def run_adaptive_loop(
    question: str,
    rr_ids: list[int],
    rr_scores: list[float],
    rr_texts: list[str],
    client=None,
    dry: bool = False,
) -> dict:
    """Paper loop over our bge prefixes. dry=True: no API, synthetic conf plan."""
    trace = []
    t = 1
    K = K0
    final = None
    tot_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    while True:
        K_use = int(min(K, len(rr_texts), K_MAX))
        K_use = max(K_MIN, K_use)
        ev_texts = rr_texts[:K_use]
        ev_scores = rr_scores[:K_use]
        v_ret = retrieval_score_variance(ev_scores)
        step_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        if dry:
            answer = f"[dry-run placeholder K={K_use}]"
            c_tok = float("nan")
            c_con = bow_cosine_01("placeholder", " ".join(ev_texts)[:2000])
            conf = float("nan")
            stop_sim = "(dry — would call API)"
            g_kind = "dry_run"
        else:
            assert client is not None
            g = self_consistency_generate(client, question, ev_texts)
            answer = g["answer"]
            c_tok = float(g["self_consistency"])
            c_con = bow_cosine_01(answer, "\n".join(ev_texts))
            conf = combined_conf(c_tok, c_con, v_ret)
            g_kind = g["signal1_kind"]
            stop_sim = None
            step_usage = dict(g.get("usage") or step_usage)
            for k in tot_usage:
                tot_usage[k] += int(step_usage.get(k, 0) or 0)

        step = {
            "t": t,
            "K": K_use,
            "answer": answer if dry else answer[:500],
            "conf": None if dry else round(conf, 4),
            "c_tok": None if dry else round(c_tok, 4),
            "c_con": round(c_con, 4)
            if not (isinstance(c_con, float) and math.isnan(c_con))
            else None,
            "v_ret": round(v_ret, 4),
            "signal1_kind": g_kind,
            "prompt_tokens": int(step_usage["prompt_tokens"]),
            "completion_tokens": int(step_usage["completion_tokens"]),
            "total_tokens": int(step_usage["total_tokens"]),
        }
        if dry:
            step["note"] = stop_sim
        trace.append(step)

        final = {
            "answer": answer,
            "conf": conf,
            "K": K_use,
            "iters": t,
            "c_tok": c_tok,
            "c_con": c_con,
            "v_ret": v_ret,
            "signal1_kind": g_kind,
            "prompt_tokens": int(tot_usage["prompt_tokens"]),
            "completion_tokens": int(tot_usage["completion_tokens"]),
            "total_tokens": int(tot_usage["total_tokens"]),
        }

        if dry:
            if t >= T_MAX:
                final["stop_reason"] = "budget_exhausted_plan"
                break
            if K_use >= K_MAX:
                final["stop_reason"] = "budget_exhausted_plan"
                break
            t += 1
            K += K_STEP
            continue

        if conf >= TAU:
            final["stop_reason"] = "confident"
            break
        if t >= T_MAX:
            final["stop_reason"] = "budget_exhausted"
            break
        # Already at K_MAX: further deepen would re-call API at the same clipped K
        if K_use >= K_MAX:
            final["stop_reason"] = "budget_exhausted"
            break
        t += 1
        K += K_STEP

    return {"final": final, "trace": trace, "usage_total": tot_usage}


def load_ce() -> dict:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(CACHE_PATH)
    print(f"loading bge cache {CACHE_PATH} ...", flush=True)
    return json.loads(CACHE_PATH.read_text(encoding="utf-8"))


def save_answer(corpus: str, qtype: str, rec: dict, caches: dict) -> None:
    with IO_LOCK:
        caches.setdefault(qtype, {})[rec["question_id"]] = rec
        p = ANS_ROOT / METHOD / corpus / f"{qtype}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(list(caches[qtype].values()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def load_answer_cache(corpus: str, qtype: str) -> dict:
    """Load existing ab_rag answers for resume (qid -> record).

    Only keep records whose stored K0/k_step/T_max match CURRENT defaults
    (or missing config fields → treat as incompatible / ignore for resume).
    """
    p = ANS_ROOT / METHOD / corpus / f"{qtype}.json"
    if not p.exists():
        return {}
    try:
        items = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"warn: could not load {p}: {e}", flush=True)
        return {}
    out = {}
    for rec in items if isinstance(items, list) else []:
        qid = str(rec.get("question_id", ""))
        if not qid or not rec.get("answer") or str(rec.get("answer")).startswith("[dry-run"):
            continue
        # Prefer explicit config fields; if absent, do not resume (avoid paper-default mix)
        rk0 = rec.get("K0")
        rks = rec.get("k_step")
        rtm = rec.get("T_max")
        if rk0 is None or rks is None or rtm is None:
            continue
        if int(rk0) != int(K0) or int(rks) != int(K_STEP) or int(rtm) != int(T_MAX):
            continue
        out[qid] = rec
    return out


def row_from_existing(corpus: str, qtype: str, scope: str, qid: str, ans: dict) -> dict:
    """Rebuild CSV row from saved answer (+ optional trace) for resume."""
    fin_conf = ans.get("final_conf")
    stop = ans.get("stop_reason", "unknown")
    K = int(ans.get("K", K0))
    iters = int(ans.get("iterations_used") or (ans.get("trace") or [{}])[-1].get("t") or 1)
    c_tok = c_con = v_ret = float("nan")
    sig = "self_consistency"
    prompt_tokens = int(ans.get("prompt_tokens") or 0)
    completion_tokens = int(ans.get("completion_tokens") or 0)
    total_tokens = int(ans.get("total_tokens") or 0)
    context_tokens = int(ans.get("context_tokens") or 0)
    wall_sec = float(ans.get("wall_sec") or 0.0)
    tp = TRACE_DIR / f"{corpus}__{qtype}__{qid}.json"
    if tp.exists():
        try:
            tr = json.loads(tp.read_text(encoding="utf-8"))
            fin = tr.get("final") or {}
            if fin:
                K = int(fin.get("K", K))
                iters = int(fin.get("iters", iters))
                stop = fin.get("stop_reason", stop)
                if fin.get("conf") is not None:
                    fin_conf = fin["conf"]
                if fin.get("c_tok") is not None:
                    c_tok = float(fin["c_tok"])
                if fin.get("c_con") is not None:
                    c_con = float(fin["c_con"])
                if fin.get("v_ret") is not None:
                    v_ret = float(fin["v_ret"])
                sig = fin.get("signal1_kind", sig)
                if fin.get("prompt_tokens") is not None:
                    prompt_tokens = int(fin["prompt_tokens"])
                if fin.get("completion_tokens") is not None:
                    completion_tokens = int(fin["completion_tokens"])
                if fin.get("total_tokens") is not None:
                    total_tokens = int(fin["total_tokens"])
            if tr.get("wall_sec") is not None:
                wall_sec = float(tr["wall_sec"])
            if tr.get("context_tokens") is not None:
                context_tokens = int(tr["context_tokens"])
        except Exception as e:
            print(f"warn: bad trace {tp.name}: {e}", flush=True)

    def _r(x):
        try:
            return round(float(x), 4)
        except Exception:
            return None

    return {
        "corpus": corpus,
        "qtype": qtype,
        "scope": scope,
        "question_id": qid,
        "K": K,
        "iterations_used": iters,
        "stop_reason": stop,
        "final_conf": _r(fin_conf),
        "c_tok": _r(c_tok),
        "c_con": _r(c_con),
        "v_ret": _r(v_ret),
        "K0": K0,
        "k_step": K_STEP,
        "T_max": T_MAX,
        "tau": TAU,
        "candidate_pool": TOP_POOL,
        "model": GEN_MODEL,
        "signal1_kind": sig,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "context_tokens": context_tokens,
        "wall_sec": round(wall_sec, 3),
    }


def flush_emit_csv(rows: list[dict]) -> None:
    if not rows:
        return
    with IO_LOCK:
        EMIT_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(EMIT_CSV, index=False)


def estimate_cost_banner() -> str:
    worst_calls = T_MAX * N_CONSISTENCY  # ≤9 iters × 3 consistency = ≤27 calls/query
    return (
        f"Cost estimate full 360 (NOT a run): worst-case ≤{worst_calls} OpenRouter "
        f"calls/query (T_max={T_MAX} × n_consistency={N_CONSISTENCY}); "
        f"≤{360 * worst_calls} calls total. Ballpark at gemini-2.5-flash "
        f"${FLASH_IN_PER_M}/${FLASH_OUT_PER_M} per 1M in/out — see docs/BASELINES_ab_rag.md. "
        f"Project-scale schedule {plan_loop_ks()} (NOT paper {{5,10,15}})."
    )


def _pct(series: pd.Series, q: float) -> float:
    try:
        return float(np.nanpercentile(series.astype(float), q))
    except Exception:
        return float("nan")


def write_summary(df: pd.DataFrame, run_start_iso: str, total_wall: float) -> None:
    """Write k_budgets/SUMMARY_ab_rag.md after full --emit."""
    lines: list[str] = []
    lines.append("# AB-RAG SUMMARY (project-scale)")
    lines.append("")
    lines.append(f"- Run start (local): **{run_start_iso}**")
    lines.append(f"- Written: **{datetime.now().isoformat(timespec='seconds')}**")
    lines.append("")
    lines.append("## Config")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append("| Mode | **PROJECT-SCALE** (NOT paper defaults) |")
    lines.append("| τ + Conf weights (α/β/γ) | **paper-faithful** (no corpus re-tune; only K0/k_step/T_max scaled) |")
    lines.append(f"| K0 / k_step / T_max / tau | **{K0} / {K_STEP} / {T_MAX} / {TAU}** |")
    lines.append(f"| alpha / beta / gamma | {ALPHA} / {BETA} / {GAMMA} |")
    lines.append(f"| n_consistency | {N_CONSISTENCY} |")
    lines.append(f"| K_MAX clip | {K_MAX} |")
    lines.append(f"| Schedule | `{plan_loop_ks()}` |")
    lines.append("| Paper defaults (archived) | K0=5, k_step=5, T_max=3 → {5,10,15} |")
    lines.append(f"| Archive | `k_budgets/archive_paper_default_K15/` |")
    lines.append(f"| Model | `{GEN_MODEL}` via OpenRouter |")
    lines.append(f"| Candidate pool | dense top-{TOP_POOL} → bge order |")
    lines.append("")
    lines.append("## Rows / K")
    lines.append("")
    lines.append(f"- n rows: **{len(df)}**")

    def k_stats(sub: pd.DataFrame, label: str) -> None:
        if sub.empty:
            return
        kk = sub["K"].astype(float)
        lines.append(
            f"- **{label}**: n={len(sub)} mean_K={kk.mean():.2f} "
            f"median_K={kk.median():.2f} p90_K={_pct(kk, 90):.2f}"
        )

    k_stats(df, "overall")
    for c in CORPORA:
        k_stats(df[df.corpus == c], c)

    lines.append("")
    lines.append("## stop_reason distribution")
    lines.append("")
    if "stop_reason" in df.columns:
        vc = df["stop_reason"].value_counts()
        for reason, cnt in vc.items():
            lines.append(f"- `{reason}`: {cnt}")
    lines.append("")
    lines.append("## Tokens (OpenRouter usage)")
    lines.append("")

    def tok_stats(sub: pd.DataFrame, label: str) -> None:
        if sub.empty:
            return
        for col in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if col not in sub.columns:
                continue
            s = sub[col].astype(float)
            lines.append(
                f"- **{label} {col}**: sum={int(s.sum())} mean={s.mean():.1f}"
            )

    tok_stats(df, "overall")
    for c in CORPORA:
        tok_stats(df[df.corpus == c], c)

    lines.append("")
    lines.append("## Wall time")
    lines.append("")
    wall = df["wall_sec"].astype(float) if "wall_sec" in df.columns else pd.Series(dtype=float)
    lines.append(f"- total wall (sum wall_sec): **{wall.sum():.1f}s** ({wall.sum()/3600:.2f}h)")
    lines.append(f"- process elapsed: **{total_wall:.1f}s** ({total_wall/3600:.2f}h)")
    if len(wall):
        lines.append(f"- mean wall_sec/query: **{wall.mean():.2f}s**")
    lines.append("")
    lines.append("## Rough $ note (gemini-2.5-flash)")
    lines.append("")
    if "prompt_tokens" in df.columns and "completion_tokens" in df.columns:
        pin = float(df["prompt_tokens"].astype(float).sum())
        cout = float(df["completion_tokens"].astype(float).sum())
        cost = (pin / 1e6) * FLASH_IN_PER_M + (cout / 1e6) * FLASH_OUT_PER_M
        lines.append(
            f"- Assumed list rates: **${FLASH_IN_PER_M}/${FLASH_OUT_PER_M}** per 1M in/out."
        )
        lines.append(
            f"- Rough cost from recorded tokens: "
            f"{pin/1e6:.3f}M in + {cout/1e6:.3f}M out ≈ **${cost:.2f}** "
            f"(excludes retries / thinking-token surprises)."
        )
    lines.append("")
    lines.append("## Schedule")
    lines.append("")
    lines.append(f"`{plan_loop_ks()}`")
    lines.append("")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_MD}", flush=True)


def main() -> None:
    global K0, K_STEP, T_MAX, TAU

    ap = argparse.ArgumentParser(description="AB-RAG deepen loop on residual-k3 stack")
    ap.add_argument("--dry-run", action="store_true", help="Plan one query; no API")
    ap.add_argument("--limit", type=int, default=0, help="API smoke / partial run N queries")
    ap.add_argument("--emit", action="store_true", help="Write per_query_ab_rag.csv")
    ap.add_argument("--corpus", type=str, default="", help="Optional corpus filter")
    ap.add_argument("--K0", type=int, default=None, help="Override initial K (project default 10)")
    ap.add_argument("--k_step", type=int, default=None, help="Override deepen step (default 50)")
    ap.add_argument("--T_max", type=int, default=None, help="Override max iterations (default 9)")
    ap.add_argument("--tau", type=float, default=None, help="Override confidence threshold")
    ap.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Across-query concurrency ACTIVE (default 2, cap 4). "
        "Within-step always parallelizes n_consistency samples.",
    )
    args = ap.parse_args()
    if not (args.dry_run or args.limit or args.emit):
        args.dry_run = True

    if args.K0 is not None:
        K0 = int(args.K0)
    if args.k_step is not None:
        K_STEP = int(args.k_step)
    if args.T_max is not None:
        T_MAX = int(args.T_max)
    if args.tau is not None:
        TAU = float(args.tau)

    if not AB.exists():
        raise SystemExit(f"AB-RAG clone missing: {AB}")
    if not K3_CSV.exists():
        raise SystemExit(f"missing {K3_CSV}")

    sched = plan_loop_ks()
    print(f"AB-RAG clone: {AB}")
    print(
        f"PROJECT-SCALE defaults (NOT paper): K0={K0} k_step={K_STEP} "
        f"T_max={T_MAX} tau={TAU}"
    )
    print(f"(paper was K0=5,k_step=5,T_max=3 → {{5,10,15}}; archived)")
    print(f"weights alpha/beta/gamma={ALPHA}/{BETA}/{GAMMA} n_consistency={N_CONSISTENCY}")
    print(f"K schedule: {sched}  (clip each step to [{K_MIN},{K_MAX}])")
    print(f"model: {GEN_MODEL} (OpenRouter; no local HF LLM)")
    print(
        f"concurrency: within-step parallel n_consistency={N_CONSISTENCY}; "
        f"--workers across-query ACTIVE (API path, default 2 capped 4)",
        flush=True,
    )
    print(estimate_cost_banner())
    print(f"Docs: {DOCS}")

    k3 = pd.read_csv(K3_CSV)
    k3 = k3[k3.corpus.isin(CORPORA)].copy()
    k3["question_id"] = k3["question_id"].astype(str)
    if args.corpus:
        k3 = k3[k3.corpus == args.corpus]
    print(f"target keys: {len(k3)}")

    # ---- dry-run: one query plan ----
    if args.dry_run and not args.limit and not args.emit:
        pref = k3[k3.corpus == "ap_news"]
        row = (pref if len(pref) else k3).iloc[0]
        corpus, qtype, qid = str(row.corpus), str(row.qtype), str(row.question_id)
        scope = str(row.scope)
        print(f"\n=== DRY-RUN plan: {corpus}/{qtype}/{qid} scope={scope} ===")

        ce = load_ce()
        texts, _ntok = load_text_units(corpus)
        D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
        qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
        Q = l2_normalize(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
        qi = next(i for i, q in enumerate(qs) if str(q["id"]) == qid)
        qtext = str(qs[qi].get("text") or "")
        rr_ids, rr_scores, rr_texts = bge_ordered_pool(corpus, qtype, qid, Q[qi], D, texts, ce)
        print(f"question: {qtext[:200]}")
        print(
            f"bge pool size={len(rr_ids)} top5_ids={rr_ids[:5]} "
            f"top5_scores={[round(s, 4) for s in rr_scores[:5]]}"
        )
        print(f"loop would deepen K={sched} then stop on conf>=tau or T_max")
        result = run_adaptive_loop(qtext, rr_ids, rr_scores, rr_texts, client=None, dry=True)
        for step in result["trace"]:
            print(
                f"  t={step['t']} K={step['K']} v_ret={step['v_ret']} "
                f"c_con~={step.get('c_con')} {step.get('note', '')}"
            )
        print(
            f"planned final_K schedule end={result['final']['K']} "
            f"reason={result['final']['stop_reason']}"
        )
        print("Done dry-run. No API, no HF LLM load, no CSV write, per_query_k3 untouched.")
        return

    # ---- API path (--limit and/or --emit) ----
    n_workers = max(1, min(4, int(getattr(args, "workers", 2) or 2)))
    print(
        f"concurrency: within-step parallel n_consistency={N_CONSISTENCY} "
        f"(ThreadPoolExecutor); across-query --workers={n_workers} ACTIVE",
        flush=True,
    )
    set_below_normal()
    client = openrouter_client()
    ce = load_ce()
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    (ANS_ROOT / METHOD).mkdir(parents=True, exist_ok=True)

    rows_out: list[dict] = []
    done_keys: set[tuple[str, str, str]] = set()
    n_api = 0
    n_skipped = 0
    n_errors = 0
    n_ignored_old = 0
    t0 = time.perf_counter()
    run_start_iso = datetime.now().isoformat(timespec="seconds")
    cum_prompt = cum_completion = cum_total = 0
    stats_lock = threading.Lock()

    # Resume: seed from existing canonical CSV ONLY if config matches CURRENT
    if EMIT_CSV.exists():
        try:
            prev = pd.read_csv(EMIT_CSV)
            prev["question_id"] = prev["question_id"].astype(str)
            for _, r in prev.iterrows():
                key = (str(r.corpus), str(r.qtype), str(r.question_id))
                if key in done_keys:
                    continue
                # Require matching K0/k_step/T_max; ignore paper-default / old rows
                try:
                    rk0 = int(r["K0"]) if "K0" in prev.columns and pd.notna(r.get("K0")) else None
                    rks = (
                        int(r["k_step"])
                        if "k_step" in prev.columns and pd.notna(r.get("k_step"))
                        else None
                    )
                    rtm = (
                        int(r["T_max"])
                        if "T_max" in prev.columns and pd.notna(r.get("T_max"))
                        else None
                    )
                except Exception:
                    rk0 = rks = rtm = None
                if rk0 != K0 or rks != K_STEP or rtm != T_MAX:
                    n_ignored_old += 1
                    continue
                rows_out.append(r.to_dict())
                done_keys.add(key)
                cum_prompt += int(r.get("prompt_tokens") or 0)
                cum_completion += int(r.get("completion_tokens") or 0)
                cum_total += int(r.get("total_tokens") or 0)
            print(
                f"resume: loaded {len(done_keys)} matching rows from {EMIT_CSV.name} "
                f"(ignored_old_config={n_ignored_old})",
                flush=True,
            )
        except Exception as e:
            print(f"resume: could not read existing CSV: {e}", flush=True)

    limit = args.limit if args.limit > 0 else (len(k3) if args.emit else 0)
    if limit <= 0:
        raise SystemExit("nothing to do: pass --limit N and/or --emit")
    max_new = args.limit if args.limit > 0 and not args.emit else None
    if args.emit and args.limit > 0:
        max_new = args.limit
    target_total = limit

    # Preload corpus/qtype assets (read-only after load) and collect pending jobs
    corpus_assets: dict[str, dict] = {}
    # ans_caches[(corpus, qtype)] -> {qid: rec} for matching-config answers
    ans_caches: dict[tuple[str, str], dict] = {}
    pending: list[dict] = []

    for corpus in CORPORA:
        sub = k3[k3.corpus == corpus]
        if sub.empty:
            continue
        texts, ntok = load_text_units(corpus)
        D = l2_normalize(np.load(EMB / f"{corpus}_doc_emb.npy"))
        corpus_assets[corpus] = {"texts": texts, "ntok": ntok, "D": D}
        for qtype in QTYPES:
            qsub = sub[sub.qtype == qtype]
            if qsub.empty:
                continue
            ans_caches[(corpus, qtype)] = load_answer_cache(corpus, qtype)
            qs = json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))
            Q = l2_normalize(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            id_to_i = {str(q["id"]): i for i, q in enumerate(qs)}
            for _, row in qsub.iterrows():
                if (not args.emit) and len(rows_out) + len(pending) >= target_total:
                    break
                if args.emit and args.limit > 0 and len(rows_out) + len(pending) >= args.limit:
                    break
                qid = str(row.question_id)
                scope = str(row.scope)
                key = (corpus, qtype, qid)
                if qid not in id_to_i:
                    print(f"SKIP missing query {corpus}/{qtype}/{qid}", flush=True)
                    continue

                if key in done_keys:
                    n_skipped += 1
                    print(f"[skip {n_skipped} done] {corpus}/{qtype}/{qid}", flush=True)
                    continue
                existing_ans = ans_caches[(corpus, qtype)].get(qid)
                if existing_ans is not None:
                    rec = row_from_existing(corpus, qtype, scope, qid, existing_ans)
                    rows_out.append(rec)
                    done_keys.add(key)
                    n_skipped += 1
                    cum_prompt += int(rec.get("prompt_tokens") or 0)
                    cum_completion += int(rec.get("completion_tokens") or 0)
                    cum_total += int(rec.get("total_tokens") or 0)
                    print(
                        f"[skip-existing {n_skipped}] {corpus}/{qtype}/{qid} "
                        f"K={rec['K']} stop={rec['stop_reason']}",
                        flush=True,
                    )
                    continue

                if max_new is not None and len(pending) >= max_new:
                    continue

                qi = id_to_i[qid]
                qtext = str(qs[qi].get("text") or "")
                pending.append(
                    {
                        "corpus": corpus,
                        "qtype": qtype,
                        "qid": qid,
                        "scope": scope,
                        "qtext": qtext,
                        "qi": qi,
                        "Q_row": Q[qi],
                        "qs_id_ok": True,
                    }
                )
            if (not args.emit) and len(rows_out) + len(pending) >= target_total:
                break
            if args.emit and args.limit > 0 and len(rows_out) + len(pending) >= args.limit:
                break
        if (not args.emit) and len(rows_out) + len(pending) >= target_total:
            break
        if args.emit and args.limit > 0 and len(rows_out) + len(pending) >= args.limit:
            break

    if args.emit and n_skipped and rows_out:
        flush_emit_csv(rows_out)

    print(
        f"pending API jobs={len(pending)} resume_done={len(done_keys)} "
        f"skipped={n_skipped} workers={n_workers} ACTIVE",
        flush=True,
    )

    def _process_job(job: dict) -> tuple[str, object]:
        """Run one query. Returns (status, payload). status: ok|error|billing."""
        corpus = job["corpus"]
        qtype = job["qtype"]
        qid = job["qid"]
        scope = job["scope"]
        qtext = job["qtext"]
        key = (corpus, qtype, qid)
        assets = corpus_assets[corpus]
        texts, ntok, D = assets["texts"], assets["ntok"], assets["D"]
        try:
            with IO_LOCK:
                print(f"[api start] {corpus}/{qtype}/{qid}", flush=True)
            rr_ids, rr_scores, rr_texts = bge_ordered_pool(
                corpus, qtype, qid, job["Q_row"], D, texts, ce
            )
            q_t0 = time.perf_counter()
            result = run_adaptive_loop(
                qtext, rr_ids, rr_scores, rr_texts, client=client, dry=False
            )
            wall_sec = time.perf_counter() - q_t0
            fin = result["final"]
            ctx_toks = int(
                sum(ntok[i] for i in rr_ids[: fin["K"]] if 0 <= i < len(ntok))
            )
            pt = int(fin.get("prompt_tokens") or 0)
            ct = int(fin.get("completion_tokens") or 0)
            tt = int(fin.get("total_tokens") or 0)
            rec = {
                "corpus": corpus,
                "qtype": qtype,
                "scope": scope,
                "question_id": qid,
                "K": int(fin["K"]),
                "iterations_used": int(fin["iters"]),
                "stop_reason": fin["stop_reason"],
                "final_conf": round(float(fin["conf"]), 4),
                "c_tok": round(float(fin["c_tok"]), 4),
                "c_con": round(float(fin["c_con"]), 4),
                "v_ret": round(float(fin["v_ret"]), 4),
                "K0": K0,
                "k_step": K_STEP,
                "T_max": T_MAX,
                "tau": TAU,
                "candidate_pool": TOP_POOL,
                "model": GEN_MODEL,
                "signal1_kind": fin["signal1_kind"],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": tt,
                "context_tokens": ctx_toks,
                "wall_sec": round(wall_sec, 3),
            }
            ans_rec = {
                "question_id": qid,
                "question": qtext,
                "answer": fin["answer"],
                "K": int(fin["K"]),
                "context_tokens": ctx_toks,
                "method": METHOD,
                "stop_reason": fin["stop_reason"],
                "final_conf": rec["final_conf"],
                "iterations_used": rec["iterations_used"],
                "trace": result["trace"],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": tt,
                "wall_sec": round(wall_sec, 3),
                "K0": K0,
                "k_step": K_STEP,
                "T_max": T_MAX,
                "tau": TAU,
            }
            # save_answer expects caches[qtype]; adapt per-corpus view under IO_LOCK
            with IO_LOCK:
                qtype_view = ans_caches.setdefault((corpus, qtype), {})
                # save_answer mutates caches[qtype] and writes JSON
                save_answer(corpus, qtype, ans_rec, {qtype: qtype_view})
                # keep shared cache in sync
                ans_caches[(corpus, qtype)] = qtype_view
            trace_payload = {
                **result,
                "wall_sec": round(wall_sec, 3),
                "context_tokens": ctx_toks,
                "usage_total": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": tt,
                },
                "config": {
                    "K0": K0,
                    "k_step": K_STEP,
                    "T_max": T_MAX,
                    "tau": TAU,
                    "schedule": sched,
                },
            }
            tp = TRACE_DIR / f"{corpus}__{qtype}__{qid}.json"
            with IO_LOCK:
                tp.write_text(
                    json.dumps(trace_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            return ("ok", {"rec": rec, "key": key, "pt": pt, "ct": ct, "tt": tt, "wall": wall_sec})
        except Exception as e:
            msg = str(e)
            if "Billing/quota" in msg or "402" in msg:
                return ("billing", e)
            return ("error", (key, e))

    billing_exc = None
    if pending:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_process_job, job): job for job in pending}
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    status, payload = fut.result()
                except Exception as e:
                    status, payload = "error", ((job["corpus"], job["qtype"], job["qid"]), e)
                if status == "billing":
                    billing_exc = payload
                    with IO_LOCK:
                        print(f"BILLING/402 hard-fail — cancelling remaining: {payload}", flush=True)
                    for f in futs:
                        f.cancel()
                    break
                if status == "error":
                    key, err = payload
                    with stats_lock:
                        n_errors += 1
                        ne = n_errors
                    with IO_LOCK:
                        print(f"ERROR {key[0]}/{key[1]}/{key[2]}: {err}", flush=True)
                        print(f"  (continuing pool; errors so far={ne})", flush=True)
                    continue
                # ok
                rec = payload["rec"]
                key = payload["key"]
                with stats_lock:
                    rows_out.append(rec)
                    done_keys.add(key)
                    n_api += 1
                    cum_prompt += payload["pt"]
                    cum_completion += payload["ct"]
                    cum_total += payload["tt"]
                    na, ns, ne = n_api, n_skipped, n_errors
                    ctot = cum_total
                    n_rows = len(rows_out)
                    snapshot = list(rows_out)
                if args.emit:
                    flush_emit_csv(snapshot)
                elapsed = time.perf_counter() - t0
                with IO_LOCK:
                    print(
                        f"  -> [{key[0]}/{key[1]}/{key[2]}] "
                        f"K={rec['K']} iters={rec['iterations_used']} "
                        f"stop={rec['stop_reason']} conf={rec['final_conf']} "
                        f"tok={payload['tt']} (p={payload['pt']}/c={payload['ct']}) "
                        f"wall={payload['wall']:.1f}s "
                        f"cum_tok={ctot} elapsed={elapsed/60:.1f}m "
                        f"api={na} skip={ns} err={ne} rows={n_rows}",
                        flush=True,
                    )
        if billing_exc is not None:
            raise billing_exc

    if args.emit or args.limit:
        if not rows_out:
            raise SystemExit("no rows produced")
        df = pd.DataFrame(rows_out)
        order = {(str(r.corpus), str(r.qtype), str(r.question_id)): i for i, r in k3.iterrows()}
        df["_ord"] = [
            order.get((str(a), str(b), str(c)), 10**9)
            for a, b, c in zip(df.corpus, df.qtype, df.question_id)
        ]
        df = df.sort_values("_ord").drop(columns=["_ord"])
        if args.emit:
            flush_emit_csv(df.to_dict(orient="records"))
            print(f"wrote {EMIT_CSV} rows={len(df)}")
        else:
            preview = OUT / "per_query_ab_rag_smoke.csv"
            df.to_csv(preview, index=False)
            print(f"smoke preview {preview} rows={len(df)} (use --emit for canonical path)")
        cols = [
            "corpus",
            "qtype",
            "question_id",
            "K",
            "iterations_used",
            "stop_reason",
            "final_conf",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "wall_sec",
        ]
        show = [c for c in cols if c in df.columns]
        print(df[show].head(20).to_string(index=False))
        if len(df) > 20:
            print(f"... ({len(df)} rows total)")

        # Full emit summary when we covered (or attempted) all mainline keys
        if args.emit and args.limit <= 0:
            write_summary(df, run_start_iso, time.perf_counter() - t0)

    elapsed = time.perf_counter() - t0
    print(
        f"Done. api_new={n_api} skipped={n_skipped} errors={n_errors} "
        f"rows_out={len(rows_out)} cum_tokens={cum_total} "
        f"(p={cum_prompt}/c={cum_completion}) elapsed_min={elapsed/60:.1f}. "
        f"per_query_k3 and residual answers untouched."
    )


if __name__ == "__main__":
    main()
