#!/usr/bin/env python3
"""LLM-K baseline (retrieval metrics only, no answer generation).

gemini-2.5-flash (OpenRouter, T=0) sees the question and a one-sentence corpus description and
returns how many top-ranked passages to retrieve (1-350). Evaluated like CASK on the reranked
list with the primary relevance labels. Writes result for paper/13_llm_k_baseline/.

Usage: python llm_k_baseline.py [--workers 8]
"""
from __future__ import annotations

import argparse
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cask_reviewer_checks import Evaluator, scope  # noqa: E402

WS = _REPO
PKG = WS / "results" / "paper"
OUT = PKG / "13_llm_k_baseline"
RAW = WS / "results" / "gte_mainline" / "llm_k_baseline" / "responses.jsonl"
MODEL = "google/gemini-2.5-flash"
POOL = 350
SEED = 20260930

CORPUS_DESC = {
    "ap_news": "1,397 Associated Press health news articles, split into 3,037 passages of about 600 tokens",
    "podcast": "transcripts of 60 episodes of a technology interview podcast, split into 1,829 passages of about 600 tokens",
    "ect_qa": "480 earnings-call transcripts of 24 public companies (2020-2024), split into 3,148 passages of about 600 tokens",
}
PROMPT = (
    "A retrieval system will rank passages from a document collection by relevance to a question, "
    "and a language model will then answer the question using the top-ranked passages.\n\n"
    "Collection: {desc}.\n\nQuestion: {question}\n\n"
    "How many of the top-ranked passages should be retrieved so that the answer is comprehensive "
    "without including unnecessary passages? Reply with a single integer between 1 and 350 and nothing else."
)
_lock = threading.Lock()


def ask(client: OpenAI, row) -> dict:
    prompt = PROMPT.format(desc=CORPUS_DESC[row.corpus], question=row.question)
    last = None
    for attempt in range(6):
        try:
            r = client.chat.completions.create(model=MODEL, temperature=0.0, max_tokens=16,
                                               messages=[{"role": "user", "content": prompt}])
            text = (r.choices[0].message.content or "").strip()
            m = re.search(r"\d+", text)
            if m:
                return dict(corpus=row.corpus, qtype=row.qtype, question_id=row.question_id, raw=text,
                            K_llm=min(max(int(m.group()), 1), POOL),
                            prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens)
            last = RuntimeError(f"no integer in {text!r}")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{row.question_id}: {last}")


def run(workers: int) -> None:
    load_dotenv(WS / "benchmarkqed" / ".env")
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1", timeout=120)
    q = pd.read_csv(PKG / "00_key_tables" / "gte_budgets_360.csv", dtype={"question_id": str})
    RAW.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["question_id"] for x in RAW.read_text(encoding="utf-8").splitlines()} if RAW.exists() else set()
    todo = [r for r in q.itertuples() if r.question_id not in done]
    print(f"todo={len(todo)}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(ask, client, r) for r in todo]):
            with _lock, RAW.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n")


def evaluate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    llm = pd.read_json(RAW, lines=True, dtype={"question_id": str}).drop_duplicates("question_id", keep="last")
    ab = pd.read_csv(PKG / "11_ablation" / "per_query_ablation.csv", dtype={"question_id": str})
    d = ab[["corpus", "qtype", "question_id", "scope", "K_CASK", "F1_CASK", "K_oracle"]].merge(
        llm[["question_id", "K_llm", "raw"]], on="question_id", validate="one_to_one")
    assert len(d) == 360, len(d)
    E = Evaluator()
    d["F1_llm"] = [E.f1((r.corpus, r.qtype, r.question_id), r.K_llm) for r in d.itertuples()]
    d.to_csv(OUT / "per_query_llm_k.csv", index=False)

    rows = []
    for name, kc, fc in (("CASK", "K_CASK", "F1_CASK"), ("LLM-K", "K_llm", "F1_llm")):
        rec = dict(method=name, mean_K=d[kc].mean(), mean_K_local=d[d.scope == "local"][kc].mean(),
                   mean_K_global=d[d.scope == "global"][kc].mean(), F1=d[fc].mean(),
                   mae_oracle=float(np.mean(np.abs(d[kc] - d.K_oracle))),
                   rho_oracle_pooled=spearmanr(d[kc], d.K_oracle).statistic)
        aucs, rhos, bias = [], [], []
        for c, g in d.groupby("corpus"):
            aucs.append(roc_auc_score((g.scope == "global").astype(int), g[kc]))
            rhos.append(spearmanr(g[kc], g.K_oracle).statistic)
            bias.append(float(np.median(np.log2(g[kc] / g.K_oracle))))
            rec[f"auc_{c}"], rec[f"rho_{c}"], rec[f"bias_{c}"] = aucs[-1], rhos[-1], bias[-1]
        rec.update(auc_macro=np.mean(aucs), rho_within_mean=np.mean(rhos), spread_log2=max(bias) - min(bias),
                   distinct_K_values=d[kc].nunique())
        rows.append(rec)
    delta = (d.F1_CASK - d.F1_llm).to_numpy()
    rng = np.random.default_rng(SEED)
    bs = [rng.choice(delta, len(delta)).mean() for _ in range(10_000)]
    rows[1].update(F1_CASK_minus_this=delta.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).T.to_string())
    print("\nmost common LLM answers:", d.K_llm.value_counts().head(8).to_dict())
    tok = pd.read_json(RAW, lines=True)
    print(f"cost approx ${tok.prompt_tokens.sum() * 0.3e-6 + tok.completion_tokens.sum() * 2.5e-6:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    if not a.eval_only:
        run(a.workers)
    evaluate()


if __name__ == "__main__":
    main()
