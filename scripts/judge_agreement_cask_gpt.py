#!/usr/bin/env python3
"""Judge-agreement check for the final CASK (common-component K0) answer-quality results.

Re-judges a stratified sample of the primary reranker-stack pairs (CASK vs each of the
seven retained baselines) with OpenAI gpt-4o, using the identical JUDGE_PROMPT (v2),
12,000-character answer truncation, temperature 0, and bidirectional fwd/rev
resolution as the primary gemini-2.5-flash judge. Primary judgments are read only.

Sample: 3 corpora x 7 baselines x 2 scopes x PER_CELL pairs (default 5 -> 210 pairs,
420 gpt-4o calls). Resumable: finished pairs are kept in judgments.jsonl.

Usage:  python judge_agreement_cask_gpt.py run [--per-cell 5] [--workers 8]
        python judge_agreement_cask_gpt.py summary
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_aq_k_ablation as base  # noqa: E402  (JUDGE_PROMPT, parse_judge, resolve_pair)

WS = Path(__file__).resolve().parents[1]
R = WS / "results" / "gte_mainline"
PKG = WS / "result for paper"
ALT_MODEL = "gpt-4o"  # overridden by --alt-model
OUT = R / f"judge_agreement_cask_{ALT_MODEL}"
JSONL = OUT / "judgments.jsonl"
PKG_OUT = PKG / "09_judge_agreement" / ALT_MODEL


def set_alt_model(model: str) -> None:
    global ALT_MODEL, OUT, JSONL, PKG_OUT
    ALT_MODEL = model
    OUT = R / f"judge_agreement_cask_{model}"
    JSONL = OUT / "judgments.jsonl"
    PKG_OUT = PKG / "09_judge_agreement" / model

PRIMARY_MODEL = "google/gemini-2.5-flash"
SEED = 20260930
B = 10_000
CORPORA = ["ap_news", "podcast", "ect_qa"]
LABELS = ["adaptive", "TIE", "baseline"]  # ordinal: CASK better > tie > baseline better
BASELINES = {
    "taguchi": "Taguchi", "taa_k_top350": "TAA-k", "surprise_top350": "Surprise",
    "self_route": "Self-Route", "fixed_10": "Fixed-10", "fixed_100": "Fixed-100",
    "fixed_300": "Fixed-300",
}
CASK_ANSWERS = R / "full_common_component_vs_surprise" / "answers_K0_common_component.jsonl"

_lock = threading.Lock()
client: OpenAI | None = None


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def primary_path(b: str) -> Path:
    if b == "surprise_top350":
        return R / "full_common_component_vs_surprise" / f"judgments_K0_common_component_vs_{b}.jsonl"
    return R / f"common_component_vs_{b}" / f"judgments_K0_common_component_vs_{b}.jsonl"


def baseline_answers(b: str) -> Path:
    d = "fixed_baselines_gen" if b.startswith("fixed_") else "baselines_gen"
    return R / d / f"answers_{b}.jsonl"


def key(r: dict) -> tuple[str, str, str]:
    return r["corpus"], r["qtype"], str(r["question_id"])


def answer_map(p: Path) -> dict:
    return {key(r): r["answer"] for r in read_jsonl(p) if r.get("answer")}


def build_sample(per_cell: int) -> list[dict]:
    qtext = pd.read_csv(PKG / "00_key_tables" / "gte_budgets_360.csv", dtype={"question_id": str})
    qtext = {(r.corpus, r.qtype, r.question_id): r.question for r in qtext.itertuples()}
    cask = answer_map(CASK_ANSWERS)
    rng = random.Random(SEED)
    tasks = []
    for b in BASELINES:
        prim = read_jsonl(primary_path(b))
        base_ans = answer_map(baseline_answers(b))
        for corpus in CORPORA:
            for scope in ("local", "global"):
                cell = sorted((r for r in prim if r["corpus"] == corpus and scope in r["qtype"]),
                              key=lambda r: r["question_id"])
                for r in rng.sample(cell, per_cell):
                    k = key(r)
                    if k not in cask or k not in base_ans or k not in qtext:
                        raise RuntimeError(f"missing answer or question for {b} {k}")
                    tasks.append(dict(corpus=k[0], qtype=k[1], question_id=k[2], scope=scope,
                                      baseline=b, question=qtext[k], a=cask[k], b=base_ans[k],
                                      primary_overall=r["overall"],
                                      primary_per_criterion=r["per_criterion"]))
    return tasks


def call_judge(question: str, a: str, b: str) -> dict:
    assert client is not None
    prompt = base.JUDGE_PROMPT.format(question=question, answer_a=(a or "")[:12000],
                                      answer_b=(b or "")[:12000])
    last = None
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=ALT_MODEL, temperature=0.0, max_tokens=2048,
                messages=[{"role": "user", "content": prompt}])
            parsed = base.parse_judge(resp.choices[0].message.content or "")
            if parsed:
                return dict(verdict=parsed, prompt_tokens=resp.usage.prompt_tokens,
                            completion_tokens=resp.usage.completion_tokens)
            last = RuntimeError("parse failed")
        except Exception as e:  # noqa: BLE001
            last = e
            if "insufficient_quota" in str(e):
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"judge failed after retries: {last}")


def judge_task(t: dict) -> dict:
    fwd = call_judge(t["question"], t["a"], t["b"])   # A = CASK
    rev = call_judge(t["question"], t["b"], t["a"])   # A = baseline
    res = base.resolve_pair(fwd["verdict"], rev["verdict"])
    row = {k: t[k] for k in ("corpus", "qtype", "question_id", "scope", "baseline",
                             "primary_overall", "primary_per_criterion")}
    row.update(alt_model=ALT_MODEL, fwd=fwd["verdict"], rev=rev["verdict"],
               alt_overall=res["overall"], alt_per_criterion=res["per_criterion"],
               prompt_tokens=fwd["prompt_tokens"] + rev["prompt_tokens"],
               completion_tokens=fwd["completion_tokens"] + rev["completion_tokens"])
    return row


def run(per_cell: int, workers: int) -> None:
    global client
    load_dotenv(WS / "benchmarkqed" / ".env")
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=180.0)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = build_sample(per_cell)
    pd.DataFrame([{k: t[k] for k in ("corpus", "qtype", "question_id", "scope", "baseline")}
                  for t in tasks]).to_csv(OUT / "sample_pairs.csv", index=False)
    done = {(r["baseline"],) + key(r) for r in read_jsonl(JSONL)} if JSONL.exists() else set()
    todo = [t for t in tasks if (t["baseline"],) + key(t) not in done]
    print(f"sample={len(tasks)} done={len(done)} todo={len(todo)}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(judge_task, t) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            row = f.result()
            with _lock, JSONL.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 20 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def kappa(y1: np.ndarray, y2: np.ndarray, k: int, weighted: bool) -> float:
    m = np.zeros((k, k))
    np.add.at(m, (y1, y2), 1)
    m /= m.sum()
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1) if weighted \
        else 1.0 - np.eye(k)
    e = np.outer(m.sum(1), m.sum(0))
    denom = (w * e).sum()
    return float(1 - (w * m).sum() / denom) if denom > 0 else 1.0


def metrics(p: np.ndarray, a: np.ndarray) -> dict:
    both = (p != 1) & (a != 1)
    return dict(
        exact_agreement=float((p == a).mean()),
        cohen_kappa=kappa(p, a, 3, False),
        linear_weighted_kappa=kappa(p, a, 3, True),
        tie_vs_nontie_kappa=kappa((p == 1).astype(int), (a == 1).astype(int), 2, False),
        n_both_decisive=int(both.sum()),
        directional_agreement=float((p[both] == a[both]).mean()) if both.any() else np.nan,
        opposite_direction_pairs=int(((p == 0) & (a == 2) | (p == 2) & (a == 0)).sum()),
        winrate_primary=float((np.array([1.0, 0.5, 0.0])[p]).mean()),
        winrate_alt=float((np.array([1.0, 0.5, 0.0])[a]).mean()),
    )


def boot(p: np.ndarray, a: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> dict:
    idx_by = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    # Directional agreement gets an exact Clopper-Pearson interval instead (see summary);
    # its bootstrap degenerates to [1, 1] when every decisive pair agrees.
    names = ["exact_agreement", "cohen_kappa", "linear_weighted_kappa"]
    draws = {n: [] for n in names}
    for _ in range(B):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])
        m = metrics(p[idx], a[idx])
        for n in names:
            draws[n].append(m[n])
    return {f"{n}_ci": tuple(np.nanpercentile(draws[n], [2.5, 97.5])) for n in names}


def summary() -> None:
    df = pd.DataFrame(read_jsonl(JSONL))
    df = df.drop_duplicates(["baseline", "corpus", "qtype", "question_id"], keep="last")
    code = {l: i for i, l in enumerate(LABELS)}
    df["p"] = df.primary_overall.map(code)
    df["a"] = df.alt_overall.map(code)
    df["stratum"] = df.corpus + "|" + df.baseline + "|" + df.scope
    rng = np.random.default_rng(SEED)
    PKG_OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    slices = [("all", "all", df)]
    slices += [("corpus", c, df[df.corpus == c]) for c in CORPORA]
    slices += [("scope", s, df[df.scope == s]) for s in ("local", "global")]
    slices += [("baseline", BASELINES[b], df[df.baseline == b]) for b in BASELINES]
    for kind, name, d in slices:
        p, a = d.p.to_numpy(), d.a.to_numpy()
        m = dict(slice_type=kind, slice=name, n=len(d), **metrics(p, a))
        if kind == "all":
            for k, (lo, hi) in boot(p, a, d.stratum.to_numpy(), rng).items():
                m[k.replace("_ci", "_ci_lo")], m[k.replace("_ci", "_ci_hi")] = lo, hi
        both = (p != 1) & (a != 1)
        agree = int((p[both] == a[both]).sum())
        if both.any():
            ci = binomtest(agree, int(both.sum())).proportion_ci(method="exact")
            m["directional_agreement_ci_lo"], m["directional_agreement_ci_hi"] = ci.low, ci.high
        rows.append(m)
    out = pd.DataFrame(rows)
    out.to_csv(PKG_OUT / "agreement_summary.csv", index=False)

    cm = pd.crosstab(df.primary_overall, df.alt_overall).reindex(index=LABELS, columns=LABELS,
                                                                  fill_value=0)
    cm.index.name = f"primary_{PRIMARY_MODEL}"
    cm.columns.name = f"alt_{ALT_MODEL}"
    cm.to_csv(PKG_OUT / "confusion_matrix.csv")

    crit = []
    for c in base.CRITERIA:
        p = df.primary_per_criterion.map(lambda x: code[x[c]]).to_numpy()
        a = df.alt_per_criterion.map(lambda x: code[x[c]]).to_numpy()
        crit.append(dict(criterion=c, n=len(df), exact_agreement=float((p == a).mean()),
                         cohen_kappa=kappa(p, a, 3, False),
                         linear_weighted_kappa=kappa(p, a, 3, True)))
    pd.DataFrame(crit).to_csv(PKG_OUT / "agreement_by_criterion.csv", index=False)

    df[["corpus", "qtype", "scope", "question_id", "baseline", "primary_overall",
        "alt_overall"]].to_csv(PKG_OUT / "per_pair_judgments.csv", index=False)
    price_in, price_out = {"gpt-4o": (2.5e-6, 10e-6), "gpt-4.1": (2e-6, 8e-6)}[ALT_MODEL]
    cost = df.prompt_tokens.sum() * price_in + df.completion_tokens.sum() * price_out
    print(out.round(3).to_string(index=False))
    print(cm)
    print(pd.DataFrame(crit).round(3).to_string(index=False))
    print(f"estimated {ALT_MODEL} cost (list price): ${cost:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary"])
    ap.add_argument("--per-cell", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--alt-model", default="gpt-4o")
    args = ap.parse_args()
    set_alt_model(args.alt_model)
    if args.stage == "run":
        run(args.per_cell, args.workers)
    summary()


if __name__ == "__main__":
    main()
