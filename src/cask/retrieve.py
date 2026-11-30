"""Dense retrieval, the candidate pool, reranking, and hybrid RRF.

Dense scores are full-corpus cosines of unit vectors. The candidate pool size
is configs/primary_pipeline.yaml dense_candidate_pool. Hybrid fusion is the
formula in hybrid_no_reranker_full.py: weight / (rrf_constant + rank) with
ranks starting at 1, then a dense-rank tie break. BM25 is rank_bm25.BM25Okapi
on the script's alphanumeric tokens.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from cask.config import load_yaml
from cask.paths import repo_root


def load_retrieval_config(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "primary_pipeline.yaml")
    cfg = load_yaml(path)
    block = cfg["retrieve"] if "retrieve" in cfg else cfg
    for key in (
        "dense_candidate_pool",
        "reranker",
        "reranker_max_length",
        "reranker_batch",
        "reranker_backend",
        "rerank_cache",
        "hybrid",
    ):
        if key not in block:
            raise ValueError(f"retrieve config is missing {key}")
    hybrid = block["hybrid"]
    for key in ("dense_weight", "bm25_weight", "rrf_constant", "token_pattern", "rank_origin", "tie_break"):
        if key not in hybrid:
            raise ValueError(f"hybrid config is missing {key}")
    if hybrid["tie_break"] != "dense_rank":
        raise ValueError("the hybrid runner breaks ties with dense_rank")
    if int(hybrid["rank_origin"]) != 1:
        raise ValueError("the hybrid runner numbers ranks from 1")
    return block


def cache_key(corpus: str, qtype: str, question_id: str, chunk_idx: int) -> str:
    return f"{corpus}|{qtype}|{question_id}|{int(chunk_idx)}"


def dense_scores(documents: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.asarray(documents @ query, dtype=np.float64)


def top_indices(scores: np.ndarray, pool: int) -> np.ndarray:
    if pool < 1:
        raise ValueError("dense_candidate_pool must be a positive integer")
    order = np.argsort(-scores, kind="mergesort")
    return order[: min(pool, len(order))]


def tokenize(text: str, pattern: str) -> list[str]:
    return re.findall(pattern, text.lower())


def hybrid_order(
    dense: np.ndarray,
    lexical: np.ndarray,
    *,
    dense_weight: float,
    bm25_weight: float,
    rrf_constant: int,
    pool: int,
) -> np.ndarray:
    dense_order = np.argsort(-dense, kind="mergesort")
    lexical_order = np.argsort(-lexical, kind="mergesort")
    dense_rank = np.empty(len(dense), dtype=np.int32)
    lexical_rank = np.empty(len(lexical), dtype=np.int32)
    dense_rank[dense_order] = np.arange(1, len(dense) + 1)
    lexical_rank[lexical_order] = np.arange(1, len(lexical) + 1)
    fused = dense_weight / (rrf_constant + dense_rank) + bm25_weight / (rrf_constant + lexical_rank)
    return np.lexsort((dense_rank, -fused))[:pool]


def bm25_scores(texts: list[str], query: str, pattern: str) -> np.ndarray:
    from rank_bm25 import BM25Okapi

    index = BM25Okapi([tokenize(text, pattern) for text in texts])
    return np.asarray(index.get_scores(tokenize(query, pattern)), dtype=np.float64)


def load_cache(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(cache), encoding="utf-8")
    temporary.replace(path)


def stub_rerank(query: str, texts: list[str]) -> list[float]:
    """Deterministic stand-in used only when reranker_backend is stub."""
    scores = []
    for text in texts:
        scores.append(float(len(set(tokenize(query + " " + text, r"[A-Za-z0-9]+")))))
    return scores


def cross_encoder_scores(model_name: str, max_length: int, batch: int, query: str, texts: list[str]) -> list[float]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, max_length=max_length)
    pairs = [[query, text] for text in texts]
    predicted = np.asarray(model.predict(pairs, batch_size=batch, show_progress_bar=False), dtype=float)
    return [float(score) for score in predicted]


def rerank_pool(
    cfg: dict,
    cache: dict,
    *,
    corpus: str,
    qtype: str,
    question_id: str,
    query: str,
    pool_ids: list[int],
    texts: list[str],
) -> list[int]:
    missing = []
    for chunk_id in pool_ids:
        if cache_key(corpus, qtype, question_id, chunk_id) not in cache:
            missing.append(chunk_id)
    if missing:
        wanted = [texts[chunk_id] for chunk_id in missing]
        if cfg["reranker_backend"] == "stub":
            scores = stub_rerank(query, wanted)
        elif cfg["reranker_backend"] == "cross_encoder":
            scores = cross_encoder_scores(
                cfg["reranker"],
                int(cfg["reranker_max_length"]),
                int(cfg["reranker_batch"]),
                query,
                wanted,
            )
        else:
            raise ValueError(f"unknown reranker_backend {cfg['reranker_backend']}")
        for chunk_id, score in zip(missing, scores):
            cache[cache_key(corpus, qtype, question_id, chunk_id)] = score
    ranked = sorted(
        pool_ids,
        key=lambda chunk_id: float(cache[cache_key(corpus, qtype, question_id, chunk_id)]),
        reverse=True,
    )
    return ranked


def describe(cfg: dict, root: Path) -> str:
    cache = root / cfg["rerank_cache"]
    lines = [
        "stage: retrieve",
        f"dense_candidate_pool: {cfg['dense_candidate_pool']}",
        f"reranker: {cfg['reranker']}",
        f"reranker_max_length: {cfg['reranker_max_length']}",
        f"reranker_batch: {cfg['reranker_batch']}",
        f"reranker_backend: {cfg['reranker_backend']}",
        f"rerank_cache: {'present' if cache.is_file() else 'MISSING'} {cfg['rerank_cache']}",
        "hybrid: {dense_weight} dense + {bm25_weight} bm25, rrf_constant {rrf_constant}, "
        "rank_origin {rank_origin}, tie_break {tie_break}, token_pattern {token_pattern}".format(**cfg["hybrid"]),
        "bm25: rank_bm25.BM25Okapi",
        "network_calls: no",
        "files_written: none",
    ]
    return "\n".join(lines)
