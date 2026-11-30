#!/usr/bin/env python3
"""Full 360-query robustness run: GTE + BM25 RRF, no neural reranker.

The K estimators are intentionally unchanged.  Dense cosine still supplies the
scores from which adaptive K was estimated; this script changes only the order
in which passages are consumed.  Every method receives the same hybrid order.

Stages are resume-safe.  Paid outputs are append-only JSONL files.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace":
    raise RuntimeError(f"workspace guard failed: {WS}")
sys.path.insert(0, str(WS / "scripts"))
import gte_k0_vs_k3_aq as g  # noqa: E402

R = WS / "results" / "gte_mainline"
OUT = R / "hybrid_no_reranker_full"
SAMPLE = R / "full_k0_vs_k3" / "sampled_queries.csv"
BUDGETS = R / "full_common_component_vs_surprise" / "budgets.csv"
BASE = R / "baselines_gen"
FIXED = R / "fixed_baselines_gen"
ORDER_FILE = OUT / "hybrid_orders_dense0.80_bm250.20.jsonl"
ROUTE_FILE = OUT / "routing_self_route.jsonl"
DATA = WS / "data"
EMB = WS / "embeddings_gte-large-en-v1.5"
TOP_POOL = 350
RRF_K = 60
DENSE_WEIGHT = 0.80
BM25_WEIGHT = 0.20
SEED = 20260929
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
ROUTE_MAX_CONTEXT_CHARS = 120_000
ROUTE_PROMPT = (
    "Answer the question based on the given passages. Only give me the answer "
    "and do not output any other words. "
    'If the question cannot be answered based on the information in the article, '
    'write "unanswerable". The following are given passages. Text: {context}\n'
    "Answer the question based on the given passages. Only give me the answer "
    "and do not output any other words. "
    'If the question cannot be answered based on the information in the article, '
    'write "unanswerable". Question: {question}\nAnswer:'
)
METHODS = ("common_component", "taguchi", "taa_k", "surprise",
           "self_route", "fixed_10", "fixed_100", "fixed_300")
BASELINES = METHODS[1:]
LABELS = {
    "common_component": "Common-component K0", "taguchi": "Taguchi",
    "taa_k": "TAA-k", "surprise": "Surprise", "self_route": "Self-Route",
    "fixed_10": "Fixed-10", "fixed_100": "Fixed-100", "fixed_300": "Fixed-300",
}
OLD_K_FILES = {
    "taguchi": BASE / "answers_taguchi.jsonl",
    "taa_k": BASE / "answers_taa_k_top350.jsonl",
    "surprise": BASE / "answers_surprise_top350.jsonl",
}
_lock = threading.Lock()


def key_of(r) -> tuple[str, str, str]:
    return str(r["corpus"]), str(r["qtype"]), str(r["question_id"])


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with _lock:
        with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def sample() -> pd.DataFrame:
    d = pd.read_csv(SAMPLE, dtype={"question_id": str})
    if len(d) != 360 or d[["corpus", "qtype", "question_id"]].duplicated().any():
        raise RuntimeError("sample must contain exactly 360 unique keys")
    return d


def keys360() -> list[tuple[str, str, str]]:
    d = sample()
    return list(zip(d.corpus, d.qtype, d.question_id))


def qtexts() -> dict:
    return {(c, t, str(q["id"])): q["text"]
            for c in g.CORPORA for t in g.QTYPES for q in g.queries(c, t)}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def parse_route(content: str) -> tuple[bool, str]:
    raw = (content or "").strip()
    normalized = raw.lower()
    if ("unanswerable" in normalized or
            re.search(r"\bneed[_\s-]?more\b", normalized) or
            re.search(r"\binsufficient\b", normalized) or not raw):
        return True, "NEED_MORE"
    return False, "ANSWERABLE"


def rows_map(path: Path, required: str | None = None) -> dict:
    out = {}
    for r in g.read_jsonl(path):
        if required is None or r.get(required):
            out[key_of(r)] = r
    return out


def stage_rank() -> None:
    done = rows_map(ORDER_FILE)
    want = set(keys360())
    if set(done) == want and all(len(r.get("chunk_rows", [])) == TOP_POOL for r in done.values()):
        log("rank: 360 valid hybrid orders already cached")
        return
    if done:
        bad = [k for k, r in done.items() if k not in want or len(r.get("chunk_rows", [])) != TOP_POOL
               or r.get("rrf_k") != RRF_K or r.get("ranking") != "weighted_rrf"
               or r.get("dense_weight") != DENSE_WEIGHT or r.get("bm25_weight") != BM25_WEIGHT]
        if bad:
            raise RuntimeError(f"invalid hybrid order cache entries: {bad[:3]}")
        log(f"rank: safely resuming partial cache with {len(done)}/360 orders")
    qt = qtexts()
    for corpus in g.CORPORA:
        tu = pd.read_parquet(DATA / corpus / "text_units.parquet")
        texts = tu["text"].astype(str).tolist()
        bm25 = BM25Okapi([tokenize(x) for x in texts])
        D = g.norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        if len(D) != len(texts):
            raise RuntimeError(f"embedding/text mismatch for {corpus}: {len(D)} vs {len(texts)}")
        for qtype in g.QTYPES:
            Q = g.norm(np.load(EMB / f"{corpus}_{qtype}_q_emb.npy"))
            qs = g.queries(corpus, qtype)
            if len(Q) != len(qs):
                raise RuntimeError(f"query embedding mismatch: {corpus}/{qtype}")
            for q, qe in zip(qs, Q):
                key = (corpus, qtype, str(q["id"]))
                if key not in want or key in done:
                    continue
                dense = np.asarray(D @ qe, float)
                lexical = np.asarray(bm25.get_scores(tokenize(qt[key])), float)
                dense_order = np.argsort(-dense, kind="stable")
                bm_order = np.argsort(-lexical, kind="stable")
                dr = np.empty(len(texts), dtype=np.int32)
                br = np.empty(len(texts), dtype=np.int32)
                dr[dense_order] = np.arange(1, len(texts) + 1)
                br[bm_order] = np.arange(1, len(texts) + 1)
                score = DENSE_WEIGHT / (RRF_K + dr) + BM25_WEIGHT / (RRF_K + br)
                # Dense rank is a deterministic secondary key for exact RRF ties.
                order = np.lexsort((dr, -score))[:TOP_POOL]
                g.append_jsonl(ORDER_FILE, dict(
                    corpus=corpus, qtype=qtype, question_id=key[2],
                    ranking="weighted_rrf", rrf_k=RRF_K,
                    dense_weight=DENSE_WEIGHT, bm25_weight=BM25_WEIGHT,
                    dense="gte-large-en-v1.5 cosine full corpus",
                    lexical="BM25Okapi regex lowercase alphanumeric full corpus",
                    tie_break="dense_rank", chunk_rows=[int(i) for i in order]))
        log(f"rank: completed {corpus}")
    out = rows_map(ORDER_FILE)
    if set(out) != want or any(len(r["chunk_rows"]) != TOP_POOL for r in out.values()):
        raise RuntimeError(f"rank validation failed: {len(out)}/360")
    log("rank: validated 360 x top-350 hybrid orders")


def k_maps(include_route: bool = True) -> dict[str, dict]:
    keys = set(keys360())
    b = pd.read_csv(BUDGETS, dtype={"question_id": str})
    common = {(r.corpus, r.qtype, r.question_id): int(r.K_common_component) for r in b.itertuples()}
    maps: dict[str, dict] = {"common_component": common}
    for method, path in OLD_K_FILES.items():
        maps[method] = {k: int(r["k"]) for k, r in rows_map(path, "answer").items()}
    maps.update({f"fixed_{n}": {k: n for k in keys} for n in (10, 100, 300)})
    if include_route:
        maps["self_route"] = {k: int(r["effective_K"]) for k, r in rows_map(ROUTE_FILE).items()
                              if r.get("effective_K")}
    return maps


def context_records(methods: tuple[str, ...] = METHODS) -> list[dict]:
    orders = rows_map(ORDER_FILE)
    km = k_maps(True)
    qt = qtexts()
    tus = {c: pd.read_parquet(DATA / c / "text_units.parquet") for c in g.CORPORA}
    out = []
    for method in methods:
        if method not in km:
            continue
        for key in keys360():
            if key not in orders or key not in km[method]:
                continue
            k_est = int(km[method][key])
            k = max(1, min(k_est, TOP_POOL))
            ids = orders[key]["chunk_rows"][:k]
            tu = tus[key[0]]
            out.append(dict(corpus=key[0], qtype=key[1], question_id=key[2], question=qt[key],
                            method=method, k_estimated=k_est, k=k, chunk_rows=ids,
                            chunks=[str(tu.iloc[i]["text"]) for i in ids],
                            context_tokens=int(tu.iloc[ids]["n_tokens"].astype(int).sum())))
    return out


def stage_preflight() -> None:
    orders = rows_map(ORDER_FILE)
    if len(orders) != 360:
        raise RuntimeError(f"need 360 rankings, found {len(orders)}")
    km = k_maps(False)
    keys = set(keys360())
    for m in ("common_component", "taguchi", "taa_k", "surprise", "fixed_10", "fixed_100", "fixed_300"):
        miss = keys - set(km[m])
        if miss:
            raise RuntimeError(f"{m}: missing {len(miss)} K values")
    recs = context_records(tuple(m for m in METHODS if m != "self_route"))
    d = pd.DataFrame([{k: r[k] for k in ("corpus", "qtype", "question_id", "method", "k_estimated", "k", "context_tokens")}
                      for r in recs])
    d.to_csv(OUT / "preflight_contexts_before_self_route.csv", index=False)
    s = d.groupby("method").agg(n=("k", "size"), mean_k=("k", "mean"),
                                  mean_context_tokens=("context_tokens", "mean"),
                                  total_context_tokens=("context_tokens", "sum")).reset_index()
    s.to_csv(OUT / "preflight_method_totals_before_self_route.csv", index=False)
    # Existing run gives a conservative, empirically grounded completion/cost proxy.
    old_answer_cost = 0.0
    old_answer_n = 0
    for p in [R / "full_common_component_vs_surprise" / "answers_K0_common_component.jsonl",
              *OLD_K_FILES.values(), BASE / "answers_self_route.jsonl",
              FIXED / "answers_fixed_10.jsonl", FIXED / "answers_fixed_100.jsonl", FIXED / "answers_fixed_300.jsonl"]:
        rr = list(rows_map(p, "answer").values())
        old_answer_cost += sum(float(x.get("usage_cost") or 0) for x in rr)
        old_answer_n += len(rr)
    judge_files = list(R.glob("common_component_vs_*/judgments_*.jsonl"))
    jrows = [x for p in judge_files for x in g.read_jsonl(p) if x.get("overall")]
    old_judge_cost = sum(float(x.get("usage_cost") or 0) for x in jrows)
    old_judge_n = len(jrows)
    proxy = old_answer_cost + old_judge_cost + 0.75
    (OUT / "PREFLIGHT.md").write_text(
        "# Hybrid no-reranker preflight\n\n"
        f"- Ranking: weighted full-corpus RRF (GTE cosine {DENSE_WEIGHT:.2f} + BM25 {BM25_WEIGHT:.2f}), RRF k={RRF_K}; no reranker.\n"
        "- Adaptive K values are unchanged and still estimated from GTE cosine scores.\n"
        f"- Orders validated: {len(orders)}/360, each with {TOP_POOL} unique passages.\n"
        f"- Paid plan: 8 x 360 answer generations, 7 x 360 bidirectional comparisons, plus 360 Self-Route calls.\n"
        f"- Prior-run direct cost proxy: ${proxy:.2f} (answers ${old_answer_cost:.2f}; judges ${old_judge_cost:.2f}; route ~$0.75).\n\n"
        + "```csv\n" + s.to_csv(index=False).strip() + "\n```\n", encoding="utf-8")
    log(f"preflight: 360 rankings and 7 non-routing K maps valid; prior-run proxy=${proxy:.2f}")
    print(s.to_string(index=False), flush=True)


def stage_route(workers: int) -> None:
    done = rows_map(ROUTE_FILE)
    recs = context_records(("fixed_10",))
    todo = [r for r in recs if key_of(r) not in done]
    log(f"route: cached={len(done)}, todo={len(todo)}, workers={workers}")

    def work(r):
        context = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(r["chunks"]))[:ROUTE_MAX_CONTEXT_CHARS]
        prompt = ROUTE_PROMPT.format(context=context, question=r["question"])
        wrapped, usage, calls = g.call_api(prompt, "route", lambda s: {"raw": s}, max_tokens=512)
        raw = wrapped["raw"] if wrapped else ""
        escalated, decision = parse_route(raw)
        return r, raw, escalated, decision, usage, calls

    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, r) for r in todo]):
            try:
                r, raw, esc, dec, u, calls = fu.result()
            except g.FatalAPIError as e:
                log(f"FATAL route: {e}")
                continue
            g.append_jsonl(ROUTE_FILE, dict(
                corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"],
                effective_K=300 if esc else 10, escalated=int(esc), route_decision=dec,
                seed_k=10, full_k=300, seed_chunk_rows=r["chunk_rows"], draft_preview=raw[:240],
                usage_prompt_tokens=u["prompt_tokens"], usage_completion_tokens=u["completion_tokens"],
                usage_cost=u["cost"], api_calls=calls, model=g.base.GEN_MODEL))
            n += 1
            if n % 20 == 0 or n == len(todo):
                log(f"route {n}/{len(todo)}")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error during routing")
    if len(rows_map(ROUTE_FILE)) != 360:
        raise RuntimeError("routing incomplete")


def answer_path(method: str) -> Path:
    return OUT / f"answers_{method}.jsonl"


def stage_gen(workers: int) -> None:
    for method in METHODS:
        recs = context_records((method,))
        done = rows_map(answer_path(method), "answer")
        todo = [r for r in recs if key_of(r) not in done]
        log(f"gen {method}: cached={len(done)}, todo={len(todo)}, workers={workers}")

        def work(r):
            context = "\n\n---\n\n".join(r["chunks"])[:g.base.MAX_CONTEXT_CHARS]
            ans, u, calls = g.call_api(g.base.GEN_PROMPT.format(context=context, question=r["question"]),
                                       "gen", lambda s: s or None)
            return r, ans, u, calls

        n = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fu in as_completed([ex.submit(work, r) for r in todo]):
                try:
                    r, ans, u, calls = fu.result()
                except g.FatalAPIError as e:
                    log(f"FATAL gen {method}: {e}")
                    continue
                if not ans:
                    log(f"gen failed {method} {key_of(r)}")
                    continue
                g.append_jsonl(answer_path(method), dict(
                    corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"], method=method,
                    k_estimated=r["k_estimated"], k=r["k"], context_tokens=r["context_tokens"],
                    chunk_rows=r["chunk_rows"], answer=ans, api_calls=calls,
                    usage_prompt_tokens=u["prompt_tokens"], usage_completion_tokens=u["completion_tokens"],
                    usage_cost=u["cost"], model=g.base.GEN_MODEL))
                n += 1
                if n % 20 == 0 or n == len(todo):
                    log(f"gen {method} {n}/{len(todo)}")
        if g.STOP.is_set():
            raise SystemExit(f"stopped on billing error during {method} generation")


def judge_path(baseline: str) -> Path:
    return OUT / f"judgments_common_component_vs_{baseline}.jsonl"


def stage_judge(workers: int) -> None:
    qt = qtexts()
    aa = rows_map(answer_path("common_component"), "answer")
    for baseline in BASELINES:
        bb = rows_map(answer_path(baseline), "answer")
        done = rows_map(judge_path(baseline), "overall")
        todo = [k for k in keys360() if k in aa and k in bb and k not in done]
        log(f"judge {baseline}: cached={len(done)}, todo={len(todo)} (2 calls each), workers={workers}")

        def one(question, a, b):
            prompt = g.base.JUDGE_PROMPT.format(question=question, answer_a=a[:12000], answer_b=b[:12000])
            return g.call_api(prompt, "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

        def work(key):
            fwd, uf, nf = one(qt[key], aa[key]["answer"], bb[key]["answer"])
            if fwd is None:
                return key, None, uf, nf
            rev, ur, nr = one(qt[key], bb[key]["answer"], aa[key]["answer"])
            usage = {x: uf[x] + ur[x] for x in uf}
            if rev is None:
                return key, None, usage, nf + nr
            return key, dict(fwd=fwd[0], rev=rev[0], raw_fwd=fwd[1], raw_rev=rev[1],
                             **g.base.resolve_pair(fwd[0], rev[0])), usage, nf + nr

        n = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fu in as_completed([ex.submit(work, k) for k in todo]):
                try:
                    key, result, u, calls = fu.result()
                except g.FatalAPIError as e:
                    log(f"FATAL judge {baseline}: {e}")
                    continue
                if result is None:
                    log(f"judge failed {baseline} {key}")
                    continue
                g.append_jsonl(judge_path(baseline), dict(
                    corpus=key[0], qtype=key[1], question_id=key[2], adaptive="common_component",
                    baseline=baseline, k_method=aa[key]["k"], k_baseline=bb[key]["k"],
                    api_calls=calls, usage_prompt_tokens=u["prompt_tokens"],
                    usage_completion_tokens=u["completion_tokens"], usage_cost=u["cost"],
                    model=g.base.JUDGE_MODEL, **result))
                n += 1
                if n % 20 == 0 or n == len(todo):
                    log(f"judge {baseline} {n}/{len(todo)}")
        if g.STOP.is_set():
            raise SystemExit(f"stopped on billing error during {baseline} judging")


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p), float)
    out[order] = np.minimum(adj_sorted, 1.0)
    return out.tolist()


def stage_summary() -> None:
    keys = keys360()
    route = rows_map(ROUTE_FILE)
    method_rows = []
    total_cost = 0.0
    for method in METHODS:
        a = rows_map(answer_path(method), "answer")
        rr = [a[k] for k in keys if k in a]
        cost = sum(float(x.get("usage_cost") or 0) for x in rr)
        total_cost += cost
        method_rows.append(dict(method=method, n=len(rr), mean_K=np.mean([x["k"] for x in rr]) if rr else np.nan,
                                mean_context_tokens=np.mean([x["context_tokens"] for x in rr]) if rr else np.nan,
                                generation_cost=cost))
    route_cost = sum(float(x.get("usage_cost") or 0) for x in route.values())
    total_cost += route_cost
    stats, perq = [], []
    rng = np.random.default_rng(SEED)
    aa = rows_map(answer_path("common_component"), "answer")
    for baseline in BASELINES:
        bb = rows_map(answer_path(baseline), "answer")
        jj = rows_map(judge_path(baseline), "overall")
        judge_cost = sum(float(x.get("usage_cost") or 0) for x in jj.values())
        total_cost += judge_cost
        rows = []
        for k in keys:
            if k not in aa or k not in bb or k not in jj:
                continue
            score = g.SCORE[jj[k]["overall"]]
            route_tok = 0.0
            if baseline == "self_route" and k in route:
                route_tok = float(route[k].get("usage_prompt_tokens") or 0) + float(route[k].get("usage_completion_tokens") or 0)
            row = dict(corpus=k[0], qtype=k[1], scope="global" if "global" in k[1] else "local",
                       question_id=k[2], baseline=baseline, overall=jj[k]["overall"], score=score,
                       K_method=aa[k]["k"], K_baseline=bb[k]["k"], tok_method=aa[k]["context_tokens"],
                       tok_baseline=bb[k]["context_tokens"], route_tokens=route_tok)
            rows.append(row); perq.append(row)
        d = pd.DataFrame(rows)
        groups = [("pooled", d)] + [(c, d[d.corpus == c]) for c in g.CORPORA] + \
                 [(s, d[d.scope == s]) for s in ("local", "global")]
        for group, x in groups:
            w = int((x.overall == "adaptive").sum()); loss = int((x.overall == "baseline").sum())
            tie = int((x.overall == "TIE").sum())
            wr, lo, hi = g.boot_ci(x.score.to_numpy(float), rng)
            diff = x.tok_method.to_numpy(float) - (x.tok_baseline + x.route_tokens).to_numpy(float)
            _, dlo, dhi = g.boot_ci(diff, rng)
            stats.append(dict(baseline=baseline, group=group, n=len(x), wins=w, losses=loss, ties=tie,
                              win_rate=wr, ci_lo=lo, ci_hi=hi, p_vs_half=g.boot_p(x.score, .5, rng),
                              sign_p=g.sign_p(w, loss), mean_K_method=x.K_method.mean(),
                              mean_K_baseline=x.K_baseline.mean(), mean_tokens_method=x.tok_method.mean(),
                              mean_tokens_baseline_incl_route=(x.tok_baseline + x.route_tokens).mean(),
                              token_difference=diff.mean(), token_diff_ci_lo=dlo, token_diff_ci_hi=dhi,
                              token_p_vs_zero=g.boot_p(diff, 0, rng), judge_cost=judge_cost))
    st = pd.DataFrame(stats)
    for group in st.group.unique():
        idx = st.index[st.group == group]
        st.loc[idx, "holm_p_vs_half"] = holm(st.loc[idx, "p_vs_half"].tolist())
        st.loc[idx, "holm_token_p"] = holm(st.loc[idx, "token_p_vs_zero"].tolist())
    pd.DataFrame(method_rows).to_csv(OUT / "summary_methods.csv", index=False)
    pd.DataFrame(perq).to_csv(OUT / "per_query_comparisons.csv", index=False)
    st.to_csv(OUT / "answer_quality_and_tokens.csv", index=False)
    pooled = st[st.group == "pooled"]
    lines = ["# Hybrid retrieval without reranker — full 360-query results", "",
             f"All methods use the same weighted RRF order over full-corpus GTE cosine ({DENSE_WEIGHT:.2f}) and BM25 ({BM25_WEIGHT:.2f}) ranks (RRF k=60). "
             "Adaptive K estimation is unchanged and remains based on GTE cosine. No matched-mean baseline is included.", "",
             "| comparison | n | K0 win rate [95% CI] | p | Holm p | W/L/T | tokens K0/base | token p (Holm) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in pooled.itertuples():
        lines.append(f"| K0 vs {LABELS[r.baseline]} | {r.n} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                     f"{r.p_vs_half:.3g} | {r.holm_p_vs_half:.3g} | {r.wins}/{r.losses}/{r.ties} | "
                     f"{r.mean_tokens_method:,.0f}/{r.mean_tokens_baseline_incl_route:,.0f} | "
                     f"{r.token_p_vs_zero:.3g} ({r.holm_token_p:.3g}) |")
    lines += ["", f"Recorded OpenRouter cost (including Self-Route routing): ${total_cost:.2f}.",
              f"Self-Route routing cost: ${route_cost:.2f}.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"summary: recorded total cost=${total_cost:.2f}")
    print(pooled[["baseline", "n", "win_rate", "ci_lo", "ci_hi", "p_vs_half", "holm_p_vs_half",
                  "mean_tokens_method", "mean_tokens_baseline_incl_route"]].to_string(index=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rank", "preflight", "route", "gen", "judge", "summary", "all"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    selected_path = OUT / "weight_selection" / "selected_weight.json"
    if not selected_path.exists():
        raise RuntimeError("run select_hybrid_weight.py before the full experiment")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    if not (math.isclose(float(selected["alpha_dense"]), DENSE_WEIGHT) and
            math.isclose(float(selected["alpha_bm25"]), BM25_WEIGHT)):
        raise RuntimeError(f"pipeline weights do not match selected weight: {selected}")
    g.OUT = OUT
    g.base.LOG_PATH = OUT / "run_log.txt"
    if args.stage in ("rank", "all"):
        stage_rank()
    if args.stage in ("preflight", "all"):
        stage_preflight()
    if args.stage in ("route", "gen", "judge", "all"):
        g.base.setup_client("openrouter")
    if args.stage in ("route", "all"):
        stage_route(args.workers)
    if args.stage in ("gen", "all"):
        stage_gen(args.workers)
    if args.stage in ("judge", "all"):
        stage_judge(args.workers)
    if args.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
