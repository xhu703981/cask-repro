#!/usr/bin/env python3
"""Embedding-swap robustness check for K selection (NO LLM / API calls).

Re-embeds the 3 mainline corpora (ap_news, podcast, ect_qa) + their 120 AutoQ
queries with a second dense model (default Alibaba-NLP/gte-large-en-v1.5) and
recomputes the K selectors, REUSING the original implementations unchanged:

  residual-k3 / K0 : scripts/compute_residual_k3_new.py  (residual_ksup, budget)
  Taguchi          : scripts/compute_taguchi_k.py        (taguchi_largest_gap_k)   full-corpus pool
  TAA-k            : scripts/taa_k_adapter.py            (taa_k_from_sorted_scores) dense top-350 pool
  surprise         : scripts/surprise_adapter.py         (surprise_k_from_sorted_scores) dense top-350 pool
  Self-Route       : SKIPPED (routing needs an LLM seed answer -> "unanswerable" check)

Only the embedding directory changes; all hyper-parameters come from the imported
modules (identical to the bge-large-en-v1.5 runs). The baseline K tables are read
from k_budgets/ (bge-large-en-v1.5).

Stages (each resume-safe / idempotent):
  --stage embed    encode docs in shards -> embeddings_<model>/  (parts merged + deleted)
  --stage k        write per-method per-query CSVs under results/embedding_swap_<model>/
  --stage analyze  join with bge tables, stats, correlations, AUC, top-350 Jaccard
  --stage all      (default) all of the above

GPU hygiene: BelowNormal priority, torch.cuda.set_per_process_memory_fraction(0.7),
fp16, small batch (default 8).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

WS = _REPO
ROOT = WS.parent
SCRIPTS = WS / "archive" / "legacy_scripts"
B = WS / "benchmarkqed"
BGE_EMB = B / "embeddings"                 # bge-large-en-v1.5 (original)
KB = WS / "archive" / "residual_k3" / "k_budgets"                      # original (bge) K tables
DATA = WS / "data"

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
TOP350 = 350

MODELS = {
    # short name -> (hf id, revision, query prefix, doc prefix)
    "gte-large-en-v1.5": ("Alibaba-NLP/gte-large-en-v1.5", "104333d6af6f97649377c2afbde10a7704870c7b", "", ""),
    "e5-large-v2": ("intfloat/e5-large-v2", None, "query: ", "passage: "),
    "qwen3-embedding-0.6b": (
        "Qwen/Qwen3-Embedding-0.6B",
        "3d106eabb5535a84de3ae88f45887a78259b52de",
        "Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: ",
        "",
    ),
    # Same 1024-dimensional output size as GTE-large and Qwen3, with an
    # 8192-token context.  The official dense-retrieval recipe uses no prefix.
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "", ""),
    # Symmetric long-context encoder: the official recipe directly encodes
    # queries and passages with no instruction or query/passage prefix.
    "jina-v2-base-en": (
        "jinaai/jina-embeddings-v2-base-en",
        "322d4d7e2f35e84137961a65af894fda0385eb7a",
        "",
        "",
    ),
    # Strong 8k-context retrieval encoder; the official dense recipe is
    # symmetric and directly encodes both sides without a textual instruction.
    "gte-multilingual-base": (
        "Alibaba-NLP/gte-multilingual-base",
        "9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
        "",
        "",
    ),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def mods():
    """Import the ORIGINAL implementations (unchanged)."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    res = _load_module("compute_residual_k3_new", SCRIPTS / "compute_residual_k3_new.py")
    tag = _load_module("compute_taguchi_k", SCRIPTS / "compute_taguchi_k.py")
    taa = _load_module("taa_k_adapter", SCRIPTS / "taa_k_adapter.py")
    sur = _load_module("surprise_adapter", SCRIPTS / "surprise_adapter.py")
    return res, tag, taa, sur


def set_low_priority() -> None:
    try:
        import psutil
        p = psutil.Process()
        if os.name == "nt":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(10)
    except Exception as e:  # pragma: no cover
        log(f"could not lower priority: {e}")


def paths(model: str):
    emb = WS / f"embeddings_{model}"
    out = WS / "results" / f"embedding_swap_{model}"
    return emb, out


def load_queries(corpus: str, qtype: str) -> list[dict]:
    return json.loads((B / corpus / "queries" / f"{qtype}.json").read_text(encoding="utf-8"))


def key_frame() -> pd.DataFrame:
    k3 = pd.read_csv(KB / "per_query_k3.csv")
    k3 = k3[k3.corpus.isin(CORPORA)].copy()
    k3["question_id"] = k3["question_id"].astype(str)
    return k3


# ----------------------------------------------------------------------------- embed
def load_model(model: str):
    import torch
    from sentence_transformers import SentenceTransformer

    hf_id, rev, _, _ = MODELS[model]
    m = SentenceTransformer(hf_id, revision=rev, trust_remote_code=True, device="cpu")
    if model.startswith("gte-") and "v1.5" in model:
        # transformers>=5 leaves the remote-code model's NON-persistent buffers
        # (position_ids, RoPE inv_freq / cos / sin caches) uninitialised -> garbage
        # -> CUDA device-side assert. Rebuild them exactly as the model's own __init__ does.
        am = m[0].auto_model
        emb = am.embeddings
        emb._init_rope(am.config)
        emb.register_buffer("position_ids", torch.arange(am.config.max_position_embeddings), persistent=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.7)
        m = m.to(dev).half()
    return m, dev


def check_model(m) -> list[float]:
    """Small directional sanity check; not an evaluation result."""
    t = ["what is the capital of China?", "how to implement quick sort in python?", "Beijing", "sorting algorithms"]
    e = m.encode(t, normalize_embeddings=True)
    return [round(float(x) * 100, 2) for x in (e[:1] @ e[1:].T)[0]]


def audit_lengths(tok, texts: list[str], max_seq_length: int, label: str) -> dict:
    """Measure untruncated token lengths and fail rather than silently truncate."""
    lens = [len(x) for x in tok(texts, add_special_tokens=True, truncation=False)["input_ids"]]
    n_over = sum(x > max_seq_length for x in lens)
    stats = dict(n=len(lens), mean=float(np.mean(lens)), max=int(np.max(lens)),
                 n_over_max_seq=int(n_over), n_over_512=int(sum(x > 512 for x in lens)))
    if n_over:
        raise RuntimeError(
            f"TRUNCATION BLOCKED for {label}: {n_over}/{len(lens)} inputs exceed "
            f"max_seq_length={max_seq_length}; maximum={max(lens)}"
        )
    return stats


def stage_embed(model: str, batch: int, shard: int) -> None:
    import torch

    set_low_priority()
    emb_dir, _ = paths(model)
    emb_dir.mkdir(parents=True, exist_ok=True)
    _, _, qpref, dpref = MODELS[model]
    need = [c for c in CORPORA if not (emb_dir / f"{c}_doc_emb.npy").exists()] + [
        (c, q) for c in CORPORA for q in QTYPES if not (emb_dir / f"{c}_{q}_q_emb.npy").exists()
    ]
    meta_path = emb_dir / "embed_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not need:
        log("embed: all caches present, skip")
        return
    t0 = time.time()
    m, dev = load_model(model)
    ref = check_model(m)
    log(f"loaded {model} on {dev}; max_seq_length={m.max_seq_length}; directional sanity scores={ref}")
    meta.update(model=model, hf_id=MODELS[model][0], revision=MODELS[model][1], device=dev, dtype="float16" if dev == "cuda" else "float32",
                max_seq_length=int(m.max_seq_length), query_prefix=qpref, doc_prefix=dpref, batch=batch,
                model_card_check=ref, normalize=True)
    tok = m.tokenizer
    for corpus in CORPORA:
        out = emb_dir / f"{corpus}_doc_emb.npy"
        texts = pd.read_parquet(DATA / corpus / "text_units.parquet")["text"].tolist()
        meta.setdefault("doc_token_stats", {})[corpus] = audit_lengths(
            tok, [dpref + t for t in texts], int(m.max_seq_length), f"{corpus} documents")
        if out.exists():
            continue
        n_sh = math.ceil(len(texts) / shard)
        parts = []
        for i in range(n_sh):
            pp = emb_dir / f"_{corpus}_doc_part{i:03d}.npy"
            parts.append(pp)
            if pp.exists():
                continue
            chunk = [dpref + t for t in texts[i * shard:(i + 1) * shard]]
            with torch.inference_mode():
                e = m.encode(chunk, batch_size=batch, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            np.save(pp, e)
            log(f"  {corpus} shard {i + 1}/{n_sh} ({(time.time() - t0) / 60:.1f} min)")
            if dev == "cuda":
                torch.cuda.empty_cache()
        E = np.concatenate([np.load(p) for p in parts])
        assert E.shape[0] == len(texts), (E.shape, len(texts))
        np.save(out, E)
        for p in parts:
            p.unlink()
        log(f"{corpus}: saved {out.name} {E.shape}")
    for corpus in CORPORA:
        for qtype in QTYPES:
            out = emb_dir / f"{corpus}_{qtype}_q_emb.npy"
            if out.exists():
                continue
            qs = load_queries(corpus, qtype)
            qtexts = [qpref + q["text"] for q in qs]
            meta.setdefault("query_token_stats", {}).setdefault(corpus, {})[qtype] = audit_lengths(
                tok, qtexts, int(m.max_seq_length), f"{corpus}/{qtype} queries")
            e = m.encode(qtexts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            np.save(out, e)
        log(f"{corpus}: queries embedded")
    meta["embed_seconds"] = round(time.time() - t0, 1) + float(meta.get("embed_seconds", 0) or 0)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    log(f"embed done in {(time.time() - t0) / 60:.1f} min")


# ----------------------------------------------------------------------------- K
def iter_scores(emb_dir: Path, keys: set):
    """Yield (corpus, qtype, scope, qid, D, qe, scores) exactly as the original scripts do."""
    for corpus in CORPORA:
        D = mods_cache["res"].norm(np.load(emb_dir / f"{corpus}_doc_emb.npy"))
        for qtype in QTYPES:
            qs = load_queries(corpus, qtype)
            Q = mods_cache["res"].norm(np.load(emb_dir / f"{corpus}_{qtype}_q_emb.npy"))
            assert len(qs) == len(Q)
            scope = "local" if "local" in qtype else "global"
            for qobj, qe in zip(qs, Q):
                qid = str(qobj["id"])
                if (corpus, qtype, qid) in keys:
                    yield corpus, qtype, scope, qid, D, qe, D @ qe


mods_cache: dict = {}


def _surprise_worker(job):
    corpus, qtype, scope, qid, score_list = job
    set_low_priority()
    if "sur" not in mods_cache:
        mods_cache["sur"] = _load_module("surprise_adapter", SCRIPTS / "surprise_adapter.py")
    meta = mods_cache["sur"].surprise_k_from_sorted_scores(score_list)
    return dict(corpus=corpus, qtype=qtype, question_id=qid, scope=scope, **meta)


def compute_residual_taguchi(emb_dir: Path, k3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    res, tag = mods_cache["res"], mods_cache["tag"]
    keys = set(zip(k3.corpus, k3.qtype, k3.question_id))
    rr, tr = [], []
    for corpus, qtype, scope, qid, D, qe, c in iter_scores(emb_dir, keys):
        order = np.argsort(-c)
        ksup0, ksup3 = res.residual_ksup(D, qe, order, res.KSTAR)
        rr.append(dict(corpus=corpus, qtype=qtype, scope=scope, question_id=qid, ksup0=ksup0, K0=res.budget(ksup0),
                       ksup3=ksup3, K3=res.budget(ksup3), top1=float(c[order[0]]), top1_top10_gap=float(c[order[0]] - c[order[9]])))
        s = c[order]
        k_raw, thr, gap = tag.taguchi_largest_gap_k(s)
        tr.append(dict(corpus=corpus, qtype=qtype, scope=scope, question_id=qid, K=int(min(tag.K_MAX, max(tag.K_MIN, k_raw))),
                       raw_threshold_index=int(thr), largest_gap=gap, candidate_pool=int(D.shape[0]), retrieve_more=tag.RETRIEVE_MORE))
    order_df = k3[["corpus", "qtype", "question_id"]]
    return order_df.merge(pd.DataFrame(rr), how="left"), order_df.merge(pd.DataFrame(tr), how="left")


def stage_k(model: str, workers: int) -> None:
    set_low_priority()
    res, tag, taa, sur = mods()
    mods_cache.update(res=res, tag=tag, taa=taa, sur=sur)
    emb_dir, out = paths(model)
    out.mkdir(parents=True, exist_ok=True)
    k3 = key_frame()
    keys = set(zip(k3.corpus, k3.qtype, k3.question_id))
    order_df = k3[["corpus", "qtype", "question_id"]]
    t0 = time.time()

    # sanity: the reused code path on the ORIGINAL bge embeddings must reproduce k_budgets exactly
    rb, tb = compute_residual_taguchi(BGE_EMB, k3)
    ob = pd.read_csv(KB / "per_query_taguchi.csv")
    mism = dict(K3=int((rb.K3.values != k3.K3.values).sum()), K0=int((rb.K0.values != k3.K0.values).sum()),
                taguchi=int((tb.K.values != ob.K.values).sum()))
    log(f"sanity (bge re-run vs k_budgets) mismatches: {mism}")
    assert sum(mism.values()) == 0, mism

    f_res, f_tag = out / "per_query_residual_k3_k0.csv", out / "per_query_taguchi.csv"
    if not (f_res.exists() and f_tag.exists()):
        r, t = compute_residual_taguchi(emb_dir, k3)
        r.to_csv(f_res, index=False)
        t.to_csv(f_tag, index=False)
    log(f"residual/K0/Taguchi done ({time.time() - t0:.0f}s)")

    f_taa = out / "per_query_taa_k_top350.csv"
    if not f_taa.exists():
        rows = []
        for i, (corpus, qtype, scope, qid, D, qe, c) in enumerate(iter_scores(emb_dir, keys)):
            s = np.sort(c)[::-1][:TOP350].astype(np.float64).tolist()
            rows.append(dict(corpus=corpus, qtype=qtype, scope=scope, question_id=qid, **taa.taa_k_from_sorted_scores(s)))
            if (i + 1) % 60 == 0:
                log(f"  TAA-k {i + 1}/360")
        order_df.merge(pd.DataFrame(rows), how="left").to_csv(f_taa, index=False)
    log(f"TAA-k@350 done ({time.time() - t0:.0f}s)")

    f_sur = out / "per_query_surprise_top350.csv"
    partial = out / "_surprise_top350.partial.csv"
    if not f_sur.exists():
        done = pd.read_csv(partial, dtype={"question_id": str}) if partial.exists() else pd.DataFrame()
        done_keys = set(zip(done.corpus, done.qtype, done.question_id)) if len(done) else set()
        jobs = [(c_, q_, s_, id_, np.sort(c)[::-1][:TOP350].astype(np.float64).tolist())
                for c_, q_, s_, id_, D, qe, c in iter_scores(emb_dir, keys) if (c_, q_, id_) not in done_keys]
        log(f"surprise@350: {len(done_keys)} cached, {len(jobs)} to run, workers={workers}")
        n = len(done_keys)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_surprise_worker, j) for j in jobs]
            for f in as_completed(futs):
                row = pd.DataFrame([f.result()])
                row.to_csv(partial, mode="a", header=not partial.exists(), index=False)
                n += 1
                if n % 30 == 0:
                    log(f"  surprise {n}/360 ({(time.time() - t0) / 60:.1f} min)")
        df = pd.read_csv(partial, dtype={"question_id": str}).drop_duplicates(["corpus", "qtype", "question_id"])
        df = order_df.merge(df, how="left")
        assert df.K.notna().all() and len(df) == 360
        df.to_csv(f_sur, index=False)
        partial.unlink()
    log(f"surprise@350 done ({(time.time() - t0) / 60:.1f} min)")


# ----------------------------------------------------------------------------- analyze
def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def stage_analyze(model: str) -> None:
    from scipy.stats import pearsonr, spearmanr

    emb_dir, out = paths(model)
    k3 = key_frame()
    base = k3[["corpus", "qtype", "scope", "question_id"]].copy()
    bge = {
        "K3": k3.K3.values,
        "K0": k3.K0.values,
        "Taguchi": pd.read_csv(KB / "per_query_taguchi.csv").K.values,
        "TAA-k@350": pd.read_csv(KB / "per_query_taa_k_top350.csv").K.values,
        "surprise@350": pd.read_csv(KB / "per_query_surprise_top350.csv").K.values,
    }
    r = pd.read_csv(out / "per_query_residual_k3_k0.csv")
    new = {
        "K3": r.K3.values,
        "K0": r.K0.values,
        "Taguchi": pd.read_csv(out / "per_query_taguchi.csv").K.values,
        "TAA-k@350": pd.read_csv(out / "per_query_taa_k_top350.csv").K.values,
        "surprise@350": pd.read_csv(out / "per_query_surprise_top350.csv").K.values,
    }
    for k in bge:
        base[f"{k}|bge"] = bge[k]
        base[f"{k}|new"] = new[k]

    # dense pool overlap (bge vs new) per query
    jac350, ov3, ov10, top1_same = [], [], [], []
    for corpus in CORPORA:
        Db = np.load(BGE_EMB / f"{corpus}_doc_emb.npy")
        Dn = np.load(emb_dir / f"{corpus}_doc_emb.npy")
        for qtype in QTYPES:
            Qb = np.load(BGE_EMB / f"{corpus}_{qtype}_q_emb.npy")
            Qn = np.load(emb_dir / f"{corpus}_{qtype}_q_emb.npy")
            for qb, qn in zip(Qb, Qn):
                ob, on = np.argsort(-(Db @ qb)), np.argsort(-(Dn @ qn))
                a, b = set(ob[:TOP350]), set(on[:TOP350])
                jac350.append(len(a & b) / len(a | b))
                ov3.append(len(set(ob[:3]) & set(on[:3])) / 3)
                ov10.append(len(set(ob[:10]) & set(on[:10])) / 10)
                top1_same.append(int(ob[0] == on[0]))
    # iteration order above = corpus x qtype x file order = same as k3 key order? verify
    ko = []
    for corpus in CORPORA:
        for qtype in QTYPES:
            ko += [(corpus, qtype, str(q["id"])) for q in load_queries(corpus, qtype)]
    pos = {k: i for i, k in enumerate(ko)}
    idx = [pos[k] for k in zip(base.corpus, base.qtype, base.question_id)]
    base["jaccard_top350"] = np.array(jac350)[idx]
    base["overlap_top3"] = np.array(ov3)[idx]
    base["overlap_top10"] = np.array(ov10)[idx]
    base["top1_same"] = np.array(top1_same)[idx]
    base.to_csv(out / "per_query_joined_bge_vs_new.csv", index=False)

    rows = []
    groups = [(c, base[base.corpus == c]) for c in CORPORA] + [("pooled", base)]
    for g, d in groups:
        y = (d.scope == "global").astype(int).values
        for meth in bge:
            kb, kn = d[f"{meth}|bge"].values, d[f"{meth}|new"].values
            row = dict(group=g, method=meth, n=len(d))
            for tag_, k in (("bge", kb), ("new", kn)):
                row.update({
                    f"mean_{tag_}": k.mean(), f"median_{tag_}": float(np.median(k)),
                    f"clip1_{tag_}": float((k <= 1).mean()), f"clip300_{tag_}": float((k >= 300).mean()),
                    f"local_mean_{tag_}": k[y == 0].mean(), f"global_mean_{tag_}": k[y == 1].mean(),
                    f"auc_global_{tag_}": auc(y, k),
                })
            row["spearman"] = float(spearmanr(kb, kn).statistic) if np.std(kb) > 0 and np.std(kn) > 0 else float("nan")
            row["pearson"] = float(pearsonr(kb, kn).statistic) if np.std(kb) > 0 and np.std(kn) > 0 else float("nan")
            rows.append(row)
        # K3 - K0 paired shift
    st = pd.DataFrame(rows)
    st.to_csv(out / "stats_by_corpus_method.csv", index=False)

    ov = base.groupby("corpus").agg(jaccard_top350_mean=("jaccard_top350", "mean"), jaccard_top350_median=("jaccard_top350", "median"),
                                    overlap_top3=("overlap_top3", "mean"), overlap_top10=("overlap_top10", "mean"),
                                    top1_same=("top1_same", "mean")).reindex(CORPORA)
    ov.loc["pooled"] = [base.jaccard_top350.mean(), base.jaccard_top350.median(), base.overlap_top3.mean(), base.overlap_top10.mean(), base.top1_same.mean()]
    ov.to_csv(out / "pool_overlap_bge_vs_new.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(st.round(3).to_string(index=False))
    print(ov.round(3).to_string())
    # score-distribution context (why shapes may differ)
    for tag_, ed in (("bge", BGE_EMB), ("new", emb_dir)):
        top1, sd, rng = [], [], []
        for corpus in CORPORA:
            D = np.load(ed / f"{corpus}_doc_emb.npy")
            for qtype in QTYPES:
                for q in np.load(ed / f"{corpus}_{qtype}_q_emb.npy"):
                    c = D @ q
                    top1.append(c.max()); sd.append(c.std()); rng.append(c.max() - np.median(c))
        print(f"score dist {tag_}: mean top1={np.mean(top1):.3f} mean std={np.mean(sd):.4f} mean (top1-median)={np.mean(rng):.3f}")

    # K3 vs K0 budget shift by scope, under each embedding
    sh = []
    for g, d in groups:
        for scope in ("local", "global", "all"):
            dd = d if scope == "all" else d[d.scope == scope]
            row = dict(group=g, scope=scope, n=len(dd))
            for tag_ in ("bge", "new"):
                k3v, k0v = dd[f"K3|{tag_}"].values, dd[f"K0|{tag_}"].values
                row.update({f"K3_{tag_}": k3v.mean(), f"K0_{tag_}": k0v.mean(), f"K3_minus_K0_{tag_}": (k3v - k0v).mean(),
                            f"frac_K3_gt_K0_{tag_}": float((k3v > k0v).mean())})
            sh.append(row)
        # global/local mean-K ratio (relative allocation)
    shd = pd.DataFrame(sh)
    shd.to_csv(out / "k3_vs_k0_shift.csv", index=False)
    print(shd.round(3).to_string(index=False))
    # does K3 instability track disagreement in the removed top-3 span?
    dk3 = (base["K3|new"] - base["K3|bge"]).abs()
    dk0 = (base["K0|new"] - base["K0|bge"]).abs()
    print(f"spearman(|dK3|, top3 overlap)={spearmanr(dk3, base.overlap_top3).statistic:.3f}; "
          f"spearman(|dK0|, top3 overlap)={spearmanr(dk0, base.overlap_top3).statistic:.3f}; "
          f"mean |dK3|={dk3.mean():.1f}, mean |dK0|={dk0.mean():.1f}")
    for ov_ in (1.0,):
        m_ = base.overlap_top3 == ov_
        if m_.sum() > 5:
            print(f"queries with identical top-3 span: n={int(m_.sum())}, spearman K3={spearmanr(base.loc[m_, 'K3|bge'], base.loc[m_, 'K3|new']).statistic:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gte-large-en-v1.5", choices=list(MODELS))
    ap.add_argument("--stage", default="all", choices=["embed", "k", "analyze", "all"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shard", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.stage in ("embed", "all"):
        stage_embed(a.model, a.batch, a.shard)
    if a.stage in ("k", "all"):
        stage_k(a.model, a.workers)
    if a.stage in ("analyze", "all"):
        stage_analyze(a.model)


if __name__ == "__main__":
    main()
