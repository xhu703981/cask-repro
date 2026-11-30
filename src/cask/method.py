"""Paper formula for CASK.

K-hat(q) = max(1, ceil(T^2 * S_T(q)))
T = sqrt(b / (1 - b))
b = (||sum_i d_i||^2 - N) / (N * (N - 1))
S_T(q) = sum_i exp(-z_i / T)
z_i = (max_j s_j - s_i) / sigma(s)

sigma is the population standard deviation of the N scores, which is numpy's
default and the standard deviation used by the archived estimator. A zero
standard deviation raises. The code does not substitute a numerical floor.

Rows passed to the cosine formulas must already be unit length. l2_normalize
does that and raises on a zero row. It does not substitute a floor.
"""

from __future__ import annotations

import math

import numpy as np


def l2_normalize(rows: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2-d array of rows")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("a row has zero or non-finite norm. CASK does not substitute a floor.")
    return matrix / norms


def all_pairs_mean_cosine(unit_rows: np.ndarray) -> float:
    """Mean pairwise cosine. Paper equation for b. No document ids."""
    matrix = np.asarray(unit_rows, dtype=np.float64)
    n = matrix.shape[0]
    if n < 2:
        raise ValueError("b needs at least two passages")
    total = matrix.sum(axis=0)
    return (float(np.dot(total, total)) - n) / (n * (n - 1))


def between_document_mean_cosine(unit_rows: np.ndarray, document_ids: np.ndarray) -> float:
    """Mean cosine over pairs from different documents.

    This is the b used by the shipped budget tables. It is not the b in the
    paper equation. The caller has to ask for it by name.
    """
    matrix = np.asarray(unit_rows, dtype=np.float64)
    ids = np.asarray(document_ids).astype(str)
    if len(matrix) != len(ids):
        raise ValueError("one document id per passage")
    n = len(matrix)
    if n < 2:
        raise ValueError("b needs at least two passages")
    total_sum = (float(np.dot(matrix.sum(0), matrix.sum(0))) - n) / 2.0
    total_pairs = n * (n - 1) / 2.0
    within_sum = 0.0
    within_pairs = 0
    for label in np.unique(ids):
        block = matrix[ids == label]
        m = len(block)
        within_sum += (float(np.dot(block.sum(0), block.sum(0))) - m) / 2.0
        within_pairs += m * (m - 1) // 2
    denom = total_pairs - within_pairs
    if denom <= 0:
        raise ValueError("no between-document pairs")
    return (total_sum - within_sum) / denom


def temperature_from_b(b: float) -> float:
    if not math.isfinite(b) or not (0.0 < b < 1.0):
        raise ValueError(f"b must be finite and strictly between 0 and 1, got {b}")
    return math.sqrt(b / (1.0 - b))


def soft_support(scores: np.ndarray, temperature: float) -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("scores must be a 1-d vector of at least two passages")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    sigma = float(np.std(values))
    if sigma == 0.0:
        raise ValueError(
            "score standard deviation is 0. The paper divides by sigma(s). "
            "This estimator does not substitute a floor."
        )
    z = (float(values.max()) - values) / sigma
    return float(np.exp(-z / temperature).sum())


def estimate_k(scores: np.ndarray, temperature: float) -> int:
    """Paper K-hat. No candidate-pool limit is applied here."""
    support = soft_support(scores, temperature)
    return max(1, math.ceil((temperature ** 2) * support))


def size_rescaled_k(support: float, n_passages: int, n_ref: int) -> int:
    """Legacy rule K = max(1, ceil(S_T * n_ref / N)).

    The shipped files in results/paper/00_key_tables match this rule with
    n_ref 3037, then a separate evaluation-pool cut. n_ref has no default.
    """
    if n_passages < 1 or n_ref < 1:
        raise ValueError("n_passages and n_ref must be positive integers")
    if not math.isfinite(support) or support < 0:
        raise ValueError("support must be finite and non-negative")
    return max(1, math.ceil(support * n_ref / n_passages))


def executed_k(k_hat: int, evaluation_pool: int) -> int:
    """Cut an already computed K-hat to an experiment's candidate pool.

    evaluation_pool is required. The paper's main run uses 350 because that
    is the shared reranked pool, not because the estimator has a maximum.
    """
    if not isinstance(k_hat, (int, np.integer)) or int(k_hat) < 1:
        raise ValueError("k_hat must be a positive integer")
    if not isinstance(evaluation_pool, (int, np.integer)) or int(evaluation_pool) < 1:
        raise ValueError("evaluation_pool must be a positive integer from the experiment config")
    return min(int(k_hat), int(evaluation_pool))
