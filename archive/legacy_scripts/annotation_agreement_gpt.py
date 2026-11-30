#!/usr/bin/env python3
"""Inter-annotator agreement for the LLM relevance labels behind the retrieval metrics.

Re-labels the complete GTE top-500 pools of a stratified query subset with OpenAI
gpt-4.1, reusing the exact batch prompts of the primary gemini-2.5-flash annotation
(request_manifest.jsonl: same system prompt, same 25-chunk shuffled batches).
Reports chunk-level agreement and whether the paired F1 conclusions (CASK minus each
baseline, reranked order) change when the gpt-4.1 labels replace the primary labels.

Usage:  python annotation_agreement_gpt.py run [--per-cell 3] [--workers 8]
        python annotation_agreement_gpt.py summary
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_gte_top500_annotation_pilot as ev  # noqa: E402  (score, k_maps, CACHE)
import gte_top500_annotation_pilot as ann  # noqa: E402  (SYSTEM_PROMPT, parse_response)

WS = _REPO
A = WS / "results" / "gte_mainline" / "relevance_annotations"
SOURCES = [A / "pilot_top500_stratified", A / "full_top500_remaining"]
ALT_MODEL = "gpt-4.1"
OUT = A / f"agreement_{ALT_MODEL}"
PKG_OUT = WS / "results" / "paper" / "10_annotation_agreement"
SEED = 20260930
B = 10_000
CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
_lock = threading.Lock()
client: OpenAI | None = None


def iter_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sample_queries(per_cell: int) -> list[dict]:
    qs = [q for s in SOURCES for q in iter_jsonl(s / "selected_queries.jsonl")]
    if len({q["query_id"] for q in qs}) != 360:
        raise RuntimeError("expected 360 annotated queries")
    rng = random.Random(SEED)
    out = []
    for c in CORPORA:
        for t in QTYPES:
            cell = sorted((q for q in qs if q["corpus"] == c and q["qtype"] == t),
                          key=lambda q: q["query_id"])
            out += rng.sample(cell, per_cell)
    return out


def load_batches(qids: set[str]) -> list[dict]:
    batches = [b for s in SOURCES for b in iter_jsonl(s / "request_manifest.jsonl")
               if b["query_id"] in qids]
    if len(batches) != 20 * len(qids):
        raise RuntimeError(f"expected {20 * len(qids)} batches, got {len(batches)}")
    return batches


def sub_batch(b: dict, missing: set[int]) -> dict:
    """Repair request for chunks the model skipped, mirroring the primary run's repair
    step: same system prompt and query, only the missing chunks, original shuffled order."""
    chunks = [c for c in b["chunks"] if c["chunk_id"] in missing]
    block = "".join(f"--- Chunk {c['chunk_id']} ---\n{c['chunk_text']}\n\n" for c in chunks)
    return dict(b, chunks=chunks, chunk_count=len(chunks),
                user_prompt=f"## Query\n{b['query_text']}\n\n## Chunks to assess\n{block}")


def run_batch(b: dict) -> list[dict]:
    assert client is not None
    got: dict[int, dict] = {}
    usage = [0, 0]
    last = None
    for attempt in range(6):
        missing = {c["chunk_id"] for c in b["chunks"]} - set(got)
        if not missing:
            break
        req = b if len(missing) == b["chunk_count"] else sub_batch(b, missing)
        try:
            resp = client.chat.completions.create(
                model=ALT_MODEL, temperature=0.0, max_tokens=4096,
                messages=[{"role": "system", "content": ann.SYSTEM_PROMPT},
                          {"role": "user", "content": req["user_prompt"]}])
            usage[0] += resp.usage.prompt_tokens
            usage[1] += resp.usage.completion_tokens
            rows, errs = ann.parse_response(resp.choices[0].message.content or "", req)
            for r in rows:  # valid items are kept even when others in the response failed
                got[r["chunk_id"]] = r
            last = RuntimeError(f"{len(errs)} parse errors: {errs[:2]}") if errs else None
        except Exception as e:  # noqa: BLE001
            last = e
            if "insufficient_quota" in str(e):
                raise
            time.sleep(4 * (attempt + 1))
    if len(got) != b["chunk_count"]:
        raise RuntimeError(f"{b['batch_id']} failed: {last}")
    rows = list(got.values())
    for r in rows:
        r.pop("chunk_text")
        r.update(model=ALT_MODEL, repaired=int(attempt > 0))
    rows[0]["usage"] = usage
    return rows


def run(per_cell: int, workers: int) -> None:
    global client
    load_dotenv(WS / "benchmarkqed" / ".env")
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=180.0)
    OUT.mkdir(parents=True, exist_ok=True)
    qs = sample_queries(per_cell)
    pd.DataFrame(qs).to_csv(OUT / "sample_queries.csv", index=False)
    batches = load_batches({q["query_id"] for q in qs})
    out_path = OUT / "annotations.jsonl"
    done = {r["batch_id"] for r in iter_jsonl(out_path)} if out_path.exists() else set()
    todo = [b for b in batches if b["batch_id"] not in done]
    print(f"queries={len(qs)} batches={len(batches)} todo={len(todo)}", flush=True)
    failures = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_batch, b): b for b in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows = f.result()
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"FAILED {e}", flush=True)
                continue
            with _lock, out_path.open("a", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    if failures:
        raise SystemExit(f"{failures} batches failed; rerun to resume")


def kappa(y1: np.ndarray, y2: np.ndarray, k: int, weights: str | None) -> float:
    m = np.zeros((k, k))
    np.add.at(m, (y1, y2), 1)
    m /= m.sum()
    d = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    w = {None: 1.0 - np.eye(k), "linear": d, "quadratic": d ** 2}[weights]
    e = np.outer(m.sum(1), m.sum(0))
    return float(1 - (w * m).sum() / (w * e).sum())


def chunk_metrics(p: np.ndarray, a: np.ndarray) -> dict:
    pb, ab = (p >= 2).astype(int), (a >= 2).astype(int)
    return dict(n_chunks=len(p), exact_agreement_4level=float((p == a).mean()),
                within_one_agreement=float((np.abs(p - a) <= 1).mean()),
                quadratic_weighted_kappa=kappa(p, a, 4, "quadratic"),
                binary_agreement=float((pb == ab).mean()), binary_kappa=kappa(pb, ab, 2, None),
                relevant_rate_primary=float(pb.mean()), relevant_rate_alt=float(ab.mean()))


def summary() -> None:
    alt = pd.DataFrame(list(iter_jsonl(OUT / "annotations.jsonl")))
    alt = alt.drop_duplicates(["query_id", "chunk_id"], keep="last")
    qids = set(alt.query_id)
    prim = pd.DataFrame([{k: r[k] for k in ("corpus", "qtype", "query_id", "chunk_id", "label")}
                         for s in SOURCES for r in iter_jsonl(s / "annotations.jsonl")
                         if r["query_id"] in qids])
    m = prim.merge(alt[["query_id", "chunk_id", "label"]], on=["query_id", "chunk_id"],
                   suffixes=("_primary", "_alt"), validate="one_to_one")
    if len(m) != 500 * len(qids):
        raise RuntimeError(f"incomplete overlap: {len(m)} rows for {len(qids)} queries")
    m["scope"] = np.where(m.qtype.str.contains("global"), "global", "local")
    PKG_OUT.mkdir(parents=True, exist_ok=True)

    # Chunk-level agreement with a query-cluster bootstrap for the overall row.
    rows = []
    for kind, name, d in ([("all", "all", m)] + [("corpus", c, m[m.corpus == c]) for c in CORPORA]
                          + [("scope", s, m[m.scope == s]) for s in ("local", "global")]):
        rows.append(dict(slice_type=kind, slice=name, n_queries=d.query_id.nunique(),
                         **chunk_metrics(d.label_primary.to_numpy(), d.label_alt.to_numpy())))
    rng = np.random.default_rng(SEED)
    groups = {q: g for q, g in m.groupby("query_id")}
    strata = m.drop_duplicates("query_id").groupby(["corpus", "qtype"]).query_id.apply(list)
    draws = defaultdict(list)
    for _ in range(B):
        pick = [q for qs in strata for q in rng.choice(qs, len(qs))]
        idx = np.concatenate([groups[q].index.to_numpy() for q in pick])  # m has a RangeIndex
        cm = chunk_metrics(m.label_primary.to_numpy()[idx], m.label_alt.to_numpy()[idx])
        for k in ("quadratic_weighted_kappa", "binary_kappa", "binary_agreement"):
            draws[k].append(cm[k])
    for k, v in draws.items():
        rows[0][f"{k}_ci_lo"], rows[0][f"{k}_ci_hi"] = np.percentile(v, [2.5, 97.5])
    chunk = pd.DataFrame(rows)
    chunk.to_csv(PKG_OUT / "chunk_agreement.csv", index=False)
    conf = pd.crosstab(m.label_primary, m.label_alt).reindex(index=range(4), columns=range(4),
                                                             fill_value=0)
    conf.index.name, conf.columns.name = "primary_gemini-2.5-flash", f"alt_{ALT_MODEL}"
    conf.to_csv(PKG_OUT / "label_confusion.csv")

    # Downstream: recompute F1 on the reranked order under each label set.
    kmaps = ev.k_maps()
    cache = json.loads(ev.CACHE.read_text(encoding="utf-8"))
    pools = defaultdict(list)
    for raw, v in cache.items():
        c, t, q, cid = raw.split("|")
        if q in qids:
            pools[(c, t, q)].append((int(cid), float(v)))
    per = []
    for key, pool in pools.items():
        order = [cid for cid, _ in sorted(pool, key=lambda x: x[1], reverse=True)]
        sub = m[m.query_id == key[2]]
        for src in ("primary", "alt"):
            labels = dict(zip(sub.chunk_id.astype(int), sub[f"label_{src}"].astype(int)))
            for method, mp in kmaps.items():
                s = ev.score(order, labels, mp[key])
                per.append(dict(corpus=key[0], qtype=key[1], question_id=key[2], labels=src,
                                method=method, f1=s["f1_at_top500"], ndcg=s["ndcg_at_k"],
                                relevant_in_top500=s["relevant_in_top500"]))
    per = pd.DataFrame(per)
    per.to_csv(PKG_OUT / "per_query_f1_both_label_sets.csv", index=False)
    wide = per.pivot_table(index=["question_id", "labels"], columns="method", values="f1")
    drows = []
    for base in [x for x in kmaps if x != "common-component"]:
        rec = dict(baseline=base)
        for src in ("primary", "alt"):
            w = wide.xs(src, level="labels")
            delta = (w["common-component"] - w[base]).to_numpy()
            bs = [rng.choice(delta, len(delta)).mean() for _ in range(B)]
            rec.update({f"f1_delta_{src}": delta.mean(),
                        f"ci_lo_{src}": np.percentile(bs, 2.5), f"ci_hi_{src}": np.percentile(bs, 97.5),
                        f"wilcoxon_p_{src}": wilcoxon(delta).pvalue if np.any(delta) else 1.0})
        rec["same_sign"] = int(np.sign(rec["f1_delta_primary"]) == np.sign(rec["f1_delta_alt"]))
        drows.append(rec)
    deltas = pd.DataFrame(drows)
    deltas.to_csv(PKG_OUT / "paired_f1_deltas_both_label_sets.csv", index=False)

    rel = per[per.method == "common-component"].pivot_table(
        index="question_id", columns="labels", values="relevant_in_top500")
    f1w = per.pivot_table(index=["question_id", "method"], columns="labels", values="f1")
    extra = dict(spearman_relevant_count=spearmanr(rel.primary, rel.alt).statistic,
                 spearman_per_query_method_f1=spearmanr(f1w.primary, f1w.alt).statistic)
    pd.DataFrame([extra]).to_csv(PKG_OUT / "query_level_agreement.csv", index=False)

    u = alt.dropna(subset=["usage"]).usage.tolist() if "usage" in alt else []
    cost = sum(x[0] for x in u) * 2e-6 + sum(x[1] for x in u) * 8e-6
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(chunk.round(3).to_string(index=False))
        print(conf)
        print(deltas.round(4).to_string(index=False))
        print(extra)
    print(f"estimated {ALT_MODEL} cost: ${cost:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary"])
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "run":
        run(args.per_cell, args.workers)
    summary()


if __name__ == "__main__":
    main()
