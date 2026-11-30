#!/usr/bin/env python3
"""Judge common-component K0 against one completed GTE dynamic baseline."""
from __future__ import annotations

import argparse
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
BASE_DIR = R / "baselines_gen"
FIXED_DIR = R / "fixed_baselines_gen"
METHOD = "K0_common_component"
LABELS = {"taguchi": "Taguchi", "taa_k_top350": "TAA-k@top350",
          "surprise_top350": "Surprise@top350", "self_route": "Self-Route {10,300}",
          "fixed_10": "Fixed-10", "fixed_100": "Fixed-100", "fixed_300": "Fixed-300",
          "fixed_matched_mean": "Fixed matched-mean"}
BASELINE = "taguchi"
OUT = R / "common_component_vs_taguchi"
SEED = 20260927


def guard(path: Path) -> Path:
    p = path.resolve()
    if p != WS and WS not in p.parents:
        raise RuntimeError(f"path outside residual_k3_workspace: {p}")
    return p


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def amap(path: Path) -> dict:
    return {(r["corpus"], r["qtype"], str(r["question_id"])): r
            for r in g.read_jsonl(path) if r.get("answer")}


def qtexts() -> dict:
    return {(c, t, str(q["id"])): q["text"]
            for c in g.CORPORA for t in g.QTYPES for q in g.queries(c, t)}


def keys360() -> list[tuple[str, str, str]]:
    x = pd.read_csv(FULL / "sampled_queries.csv", dtype={"question_id": str})
    if len(x) != 360:
        raise RuntimeError(f"expected 360 query keys, got {len(x)}")
    return list(zip(x.corpus, x.qtype, x.question_id))


def answer_paths() -> tuple[Path, Path]:
    base_dir = FIXED_DIR if BASELINE.startswith("fixed_") else BASE_DIR
    return COMMON, base_dir / f"answers_{BASELINE}.jsonl"


def judge_path() -> Path:
    return OUT / f"judgments_{METHOD}_vs_{BASELINE}.jsonl"


def preflight() -> None:
    ap, bp = answer_paths()
    aa, bb = amap(ap), amap(bp)
    keys = keys360()
    done = {(r["corpus"], r["qtype"], str(r["question_id"]))
            for r in g.read_jsonl(judge_path()) if r.get("overall")}
    log(f"preflight {BASELINE}: method answers={sum(k in aa for k in keys)}/360; "
        f"baseline answers={sum(k in bb for k in keys)}/360; judgments={sum(k in done for k in keys)}/360")


def stage_judge(workers: int) -> None:
    ap, bp = answer_paths()
    aa, bb = amap(ap), amap(bp)
    qt, keys = qtexts(), keys360()
    done = {(r["corpus"], r["qtype"], str(r["question_id"]))
            for r in g.read_jsonl(judge_path()) if r.get("overall")}
    missing_a, missing_b = sum(k not in aa for k in keys), sum(k not in bb for k in keys)
    todo = [k for k in keys if k in aa and k in bb and k not in done]
    log(f"judge {METHOD} vs {BASELINE}: cached={len(done)}, todo={len(todo)}, "
        f"missing method/base={missing_a}/{missing_b}, workers={workers}")

    def one(question, a, b):
        prompt = g.base.JUDGE_PROMPT.format(question=question, answer_a=(a or "")[:12000], answer_b=(b or "")[:12000])
        return g.call_api(prompt, "judge", lambda s: (g.base.parse_judge(s), s) if g.base.parse_judge(s) else None)

    def work(key):
        fwd, uf, nf = one(qt[key], aa[key]["answer"], bb[key]["answer"])
        if fwd is None:
            return key, None, None, nf
        rev, ur, nr = one(qt[key], bb[key]["answer"], aa[key]["answer"])
        usage = {x: uf[x] + ur[x] for x in uf}
        if rev is None:
            return key, None, usage, nf + nr
        result = dict(fwd=fwd[0], rev=rev[0], raw_fwd=fwd[1], raw_rev=rev[1],
                      **g.base.resolve_pair(fwd[0], rev[0]))
        return key, result, usage, nf + nr

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, key) for key in todo]):
            try:
                key, result, usage, calls = fu.result()
            except g.FatalAPIError as exc:
                log(f"FATAL {exc}")
                continue
            if result is None:
                log(f"judge failed {key}")
                continue
            g.append_jsonl(judge_path(), dict(
                corpus=key[0], qtype=key[1], question_id=key[2], adaptive=METHOD, baseline=BASELINE,
                k_method=aa[key]["k"], k_baseline=bb[key]["k"], api_calls=calls,
                usage_prompt_tokens=usage["prompt_tokens"], usage_completion_tokens=usage["completion_tokens"],
                usage_cost=usage["cost"], model=g.base.JUDGE_MODEL, **result))
            n += 1
            if n % 20 == 0 or n == len(todo):
                log(f"judge {n}/{len(todo)} ({(time.time()-t0)/60:.1f} min)")
    if g.STOP.is_set():
        raise SystemExit("stopped on billing error")


def stage_summary() -> None:
    aa, bb = (amap(p) for p in answer_paths())
    jj = {(r["corpus"], r["qtype"], str(r["question_id"])): r
          for r in g.read_jsonl(judge_path()) if r.get("overall")}
    route = {(r["corpus"], r["qtype"], str(r["question_id"])): r
             for r in g.read_jsonl(BASE_DIR / "routing_self_route.jsonl")}
    rows = []
    for key in keys360():
        a, b, j = aa.get(key, {}), bb.get(key, {}), jj.get(key, {})
        rt = route.get(key) if BASELINE == "self_route" else None
        route_tok = (float(rt.get("usage_prompt_tokens") or 0) + float(rt.get("usage_completion_tokens") or 0)) if rt else 0
        rows.append(dict(corpus=key[0], qtype=key[1], scope="global" if "global" in key[1] else "local",
                         question_id=key[2], K_method=a.get("k"), K_baseline=b.get("k"),
                         tok_method=a.get("context_tokens"), tok_baseline=b.get("context_tokens"),
                         route_tokens=route_tok, overall=j.get("overall"),
                         score=g.SCORE.get(j.get("overall"), np.nan)))
    d = pd.DataFrame(rows)
    d["tok_baseline_incl_route"] = d.tok_baseline + d.route_tokens
    d.to_csv(OUT / "per_query.csv", index=False)
    groups = [("pooled", d)] + [(c, d[d.corpus == c]) for c in g.CORPORA] + \
             [(s, d[d.scope == s]) for s in ("local", "global")] + \
             [(f"{c}/{s}", d[(d.corpus == c) & (d.scope == s)]) for c in g.CORPORA for s in ("local", "global")]
    rng = np.random.default_rng(SEED)
    stats, tokens = [], []
    for name, x in groups:
        y = x[x.overall.notna()]
        w, loss, tie = (int((y.overall == z).sum()) for z in ("adaptive", "baseline", "TIE"))
        wr, lo, hi = g.boot_ci(y.score, rng)
        stats.append(dict(group=name, n=len(y), wins=w, losses=loss, ties=tie, win_rate=wr,
                          ci_lo=lo, ci_hi=hi, p_vs_half=g.boot_p(y.score, .5, rng), sign_p=g.sign_p(w, loss),
                          mean_K_method=y.K_method.mean(), mean_K_baseline=y.K_baseline.mean(),
                          mean_tok_method=y.tok_method.mean(), mean_tok_baseline=y.tok_baseline.mean()))
        for kind, base_col in (["context", "tok_baseline"], ["incl_route", "tok_baseline_incl_route"]):
            if kind == "incl_route" and BASELINE != "self_route":
                continue
            z = x[["tok_method", base_col]].dropna()
            diff = (z.tok_method - z[base_col]).to_numpy(float)
            mean, dlo, dhi = g.boot_ci(diff, rng)
            tokens.append(dict(group=name, kind=kind, n=len(z), mean_method=z.tok_method.mean(),
                               mean_baseline=z[base_col].mean(), difference=mean, ci_lo=dlo, ci_hi=dhi,
                               p_vs_zero=g.boot_p(diff, 0, rng)))
    st, tk = pd.DataFrame(stats), pd.DataFrame(tokens)
    st.to_csv(OUT / "summary_stats.csv", index=False)
    tk.to_csv(OUT / "token_stats.csv", index=False)
    jrows = g.read_jsonl(judge_path())
    jcost = sum(float(r.get("usage_cost") or 0) for r in jrows)
    brows = g.read_jsonl(answer_paths()[1])
    bcost = sum(float(r.get("usage_cost") or 0) for r in brows)
    label = LABELS[BASELINE]
    lines = [f"# Common-component K0 vs {label} (GTE, 360 queries)", "",
             "Same GTE top-350, BGE reranker, generator, and bidirectional judge; only K selection differs.", "",
             "| group | n | win rate [95% CI] | p vs .5 | W/L/T | K (method/base) | tokens (method/base) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in st.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.win_rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {g.fp(r.p_vs_half)} | "
                     f"{r.wins}/{r.losses}/{r.ties} | {r.mean_K_method:.1f}/{r.mean_K_baseline:.1f} | "
                     f"{r.mean_tok_method:,.0f}/{r.mean_tok_baseline:,.0f} |")
    lines += ["", f"Baseline generation cost recorded in its answer file: ${bcost:.3f}.",
              f"Judge cost: ${jcost:.3f}."]
    if BASELINE == "self_route":
        pooled = tk[(tk.group == "pooled") & (tk.kind == "incl_route")].iloc[0]
        lines.append(f"Self-Route mean tokens including routing: {pooled.mean_baseline:,.0f} per query.")
    lines.append("")
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    p = st.iloc[0]
    log(f"summary {BASELINE}: wr={p.win_rate:.3f} [{p.ci_lo:.3f},{p.ci_hi:.3f}], "
        f"p={g.fp(p.p_vs_half)}, judge_cost=${jcost:.3f}")
    print(st.round(4).to_string(index=False))


def main() -> None:
    global BASELINE, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "judge", "summary", "all"])
    ap.add_argument("--baseline", choices=list(LABELS), required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    BASELINE = args.baseline
    OUT = R / f"common_component_vs_{BASELINE}"
    for path in (COMMON, BASE_DIR / f"answers_{BASELINE}.jsonl", OUT):
        guard(path)
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = OUT
    g.base.LOG_PATH = OUT / "run_log.txt"
    if args.stage in ("preflight", "all"):
        preflight()
    if args.stage in ("judge", "all"):
        g.base.setup_client("openrouter")
        stage_judge(args.workers)
    if args.stage in ("summary", "all"):
        stage_summary()


if __name__ == "__main__":
    main()
