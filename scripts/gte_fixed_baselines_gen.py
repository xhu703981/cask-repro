#!/usr/bin/env python3
"""Generate full GTE fixed-budget baselines with exact-context reuse."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gte_k0_vs_k3_aq as g  # noqa: E402

WS = Path(__file__).resolve().parents[1]
if WS.name != "residual_k3_workspace" or g.WS.resolve() != WS:
    raise RuntimeError(f"workspace guard failed: {WS} / {g.WS}")

R = WS / "results" / "gte_mainline"
FULL = R / "full_k0_vs_k3"
COMMON = R / "full_common_component_vs_surprise" / "answers_K0_common_component.jsonl"
DYNAMIC = R / "baselines_gen"
OUT = R / "fixed_baselines_gen"
CACHE = WS / "caches" / "bge_m3_rerank_gte_top350.json"
METHODS = ["fixed_10", "fixed_100", "fixed_300", "fixed_matched_mean"]
MATCHED = {"ap_news": 100, "podcast": 150, "ect_qa": 92}


def guard(path: Path) -> Path:
    p = path.resolve()
    if p != WS and WS not in p.parents:
        raise RuntimeError(f"path outside residual_k3_workspace: {p}")
    return p


for _p in (FULL, COMMON, DYNAMIC, OUT, CACHE):
    guard(_p)


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def amap(path: Path) -> dict:
    return {(r["corpus"], r["qtype"], str(r["question_id"])): r
            for r in g.read_jsonl(path) if r.get("answer")}


def keys360() -> pd.DataFrame:
    x = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    if len(x) != 360:
        raise RuntimeError(f"expected 360 queries, got {len(x)}")
    return x


def k_for(method: str, corpus: str) -> int:
    if method == "fixed_matched_mean":
        return MATCHED[corpus]
    return int(method.rsplit("_", 1)[1])


def records(method: str) -> list[dict]:
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    data = {c: pd.read_parquet(g.DATA / c / "text_units.parquet") for c in g.CORPORA}
    out = []
    for c, t, q, qt, top in g.iter_pool(keys360()):
        score = np.asarray([cache[f"{c}|{t}|{q}|{int(i)}"] for i in top], float)
        rr = top[np.argsort(-score)]
        k = k_for(method, c)
        sel = rr[:k]
        texts, ntok = data[c].text.astype(str), data[c].n_tokens.astype(int)
        out.append(dict(corpus=c, qtype=t, question_id=q, question=qt, method=method, k=k,
                        chunk_rows=[int(i) for i in sel], chunks=[texts.iloc[int(i)] for i in sel],
                        context_tokens=int(ntok.iloc[sel].sum())))
    return out


def reuse_sources() -> list[Path]:
    return [COMMON, DYNAMIC / "answers_self_route.jsonl"] + [OUT / f"answers_{m}.jsonl" for m in METHODS]


def import_exact(method: str, recs: list[dict]) -> int:
    dest = OUT / f"answers_{method}.jsonl"
    have = amap(dest)
    want = {(r["corpus"], r["qtype"], r["question_id"]): r for r in recs}
    n = 0
    for src in reuse_sources():
        if not src.exists() or src.resolve() == dest.resolve():
            continue
        for key, old in amap(src).items():
            if key in have or key not in want:
                continue
            r = want[key]
            if old.get("chunk_rows") != r["chunk_rows"]:
                continue
            x = dict(old)
            x.update(method=method, side=method, k=r["k"], context_tokens=r["context_tokens"],
                     chunk_rows=r["chunk_rows"], reused_from=str(src.relative_to(WS)),
                     source_usage_cost=x.get("usage_cost"), source_api_calls=x.get("api_calls"),
                     usage_cost=0.0, api_calls=0, usage_prompt_tokens=0, usage_completion_tokens=0)
            g.append_jsonl(dest, x)
            have[key] = x
            n += 1
    return n


def preflight(methods: list[str]) -> None:
    for method in methods:
        recs = records(method)
        reused = import_exact(method, recs)
        have = amap(OUT / f"answers_{method}.jsonl")
        frame = pd.DataFrame(recs)
        log(f"preflight {method}: cached={len(have)}/360, imported exact={reused}, "
            f"todo={360-len(have)}, mean K={frame.k.mean():.1f}, mean tokens={frame.context_tokens.mean():,.0f}")


def stage_gen(methods: list[str], workers: int) -> None:
    for method in methods:
        recs = records(method)
        reused = import_exact(method, recs)
        dest = OUT / f"answers_{method}.jsonl"
        have = amap(dest)
        todo = [r for r in recs if (r["corpus"], r["qtype"], r["question_id"]) not in have]
        log(f"gen {method}: cached={len(have)}, newly reused={reused}, paid todo={len(todo)}, workers={workers}")

        def work(r):
            context = "\n\n---\n\n".join(r["chunks"])[:g.base.MAX_CONTEXT_CHARS]
            ans, usage, calls = g.call_api(g.base.GEN_PROMPT.format(context=context, question=r["question"]),
                                           "gen", lambda s: s or None)
            return r, ans, usage, calls

        n, t0 = 0, time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fu in as_completed([ex.submit(work, r) for r in todo]):
                try:
                    r, ans, usage, calls = fu.result()
                except g.FatalAPIError as exc:
                    log(f"FATAL {exc}")
                    continue
                if not ans:
                    log(f"gen failed {method} {r['corpus']}/{r['qtype']}/{r['question_id']}")
                    continue
                g.append_jsonl(dest, dict(
                    corpus=r["corpus"], qtype=r["qtype"], question_id=r["question_id"], method=method,
                    k=r["k"], context_tokens=r["context_tokens"], chunk_rows=r["chunk_rows"], answer=ans,
                    api_calls=calls, usage_prompt_tokens=usage["prompt_tokens"],
                    usage_completion_tokens=usage["completion_tokens"], usage_cost=usage["cost"], model=g.base.GEN_MODEL))
                n += 1
                if n % 20 == 0 or n == len(todo):
                    log(f"gen {method} {n}/{len(todo)} ({(time.time()-t0)/60:.1f} min)")
        if g.STOP.is_set():
            raise SystemExit("stopped on billing error")


def stage_summary() -> None:
    rows = []
    lines = ["# GTE fixed-budget baseline generation", "",
             "Same 360 queries and GTE top-350 -> BGE reranker order as the common-component main method.", "",
             "| method | n | mean K | mean tokens | reused | new generation cost |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        ans = list(amap(OUT / f"answers_{method}.jsonl").values())
        nreuse = sum(bool(r.get("reused_from")) for r in ans)
        cost = sum(float(r.get("usage_cost") or 0) for r in ans)
        row = dict(method=method, n=len(ans), mean_K=np.mean([r["k"] for r in ans]),
                   mean_tokens=np.mean([r["context_tokens"] for r in ans]), reused=nreuse, new_cost=cost)
        rows.append(row)
        lines.append(f"| {method} | {row['n']} | {row['mean_K']:.1f} | {row['mean_tokens']:,.0f} | "
                     f"{nreuse} | ${cost:.3f} |")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    lines += ["", "Matched-mean K by corpus: AP News=100, Podcast=150, ECT-QA=92.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "gen", "summary", "all"])
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    if any(x not in METHODS for x in methods):
        raise ValueError(methods)
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT
    g.base.LOG_PATH = OUT / "run_log.txt"
    if args.stage in ("preflight", "all"):
        preflight(methods)
    if args.stage in ("gen", "all"):
        g.base.setup_client("openrouter")
        stage_gen(methods, args.workers)
    if args.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
