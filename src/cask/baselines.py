"""The seven budgets the paper compares with CASK.

Adaptive-k is the largest gap in the top 90 percent, then a buffer of 5.
That is find_threshold_largest_gap and retrieve_more in
third_party/adaptive-k-retrieval/retriever.py. Surprise and TAA-k call the
pinned TAA-k functions. Self-route uses the route prompt and parse_route
from self_route_adapter.py. Fixed budgets are 10, 100, and 300.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from cask.config import load_yaml
from cask.paths import repo_root
from cask.upstream import load_class, load_function


def load_baselines(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "baselines.yaml")
    cfg = load_yaml(path)
    for key in (
        "evaluation_pool",
        "adaptive_k",
        "taa_k",
        "surprise",
        "self_route",
        "fixed_k",
    ):
        if key not in cfg:
            raise ValueError(f"{path} is missing {key}")
    return cfg


def apply_bounds(raw: int, spec: dict) -> int:
    if "k_min" not in spec or "k_clip" not in spec:
        raise ValueError("a clipped baseline needs k_min and k_clip. k_clip may be null.")
    k = max(int(raw), int(spec["k_min"]))
    if spec["k_clip"] is not None:
        k = min(k, int(spec["k_clip"]))
    return k


def largest_gap_k(sorted_scores: np.ndarray, spec: dict) -> tuple[int, int, float]:
    """Largest adjacent gap, then add retrieve_more.

    Numpy form of retriever.py find_threshold_largest_gap (the argmin of the
    first difference inside the head) and adaptive_retrieve, which keeps
    every index through threshold + retrieve_more.
    """
    for key in ("ignore_extreme", "ignore_extreme_tail", "retrieve_more"):
        if key not in spec:
            raise ValueError(f"adaptive_k is missing {key}")
    ignore_extreme = spec["ignore_extreme"]
    ignore_extreme_tail = spec["ignore_extreme_tail"]
    retrieve_more = spec["retrieve_more"]
    n = len(sorted_scores)
    if n < 2:
        return n, 0, 0.0
    cut_head = int((n - 1) * ignore_extreme) if isinstance(ignore_extreme, float) else int(ignore_extreme)
    cut_tail = (
        int((n - 1) * ignore_extreme_tail) if isinstance(ignore_extreme_tail, float) else int(ignore_extreme_tail)
    )
    gaps = np.diff(sorted_scores)
    if cut_tail == 0:
        search = gaps[cut_head:]
        offset = cut_head
    else:
        search = gaps[cut_head:-cut_tail] if cut_tail else gaps[cut_head:]
        offset = cut_head
    if len(search) == 0:
        raw_threshold = int(np.argmin(gaps))
    else:
        raw_threshold = int(np.argmin(search) + offset)
    threshold = raw_threshold
    if retrieve_more:
        if isinstance(retrieve_more, float):
            threshold = int(threshold * retrieve_more)
        else:
            threshold = threshold + int(retrieve_more)
    k = max(1, min(n, threshold + 1))
    gap = (
        float(sorted_scores[raw_threshold] - sorted_scores[raw_threshold + 1])
        if raw_threshold + 1 < n
        else 0.0
    )
    return k, raw_threshold, gap


def adaptive_k(sorted_scores: np.ndarray, spec: dict) -> int:
    if spec.get("implementation") != "largest_gap_ignore_tail":
        raise ValueError(
            "adaptive_k.implementation must be largest_gap_ignore_tail. "
            "That is the paper rule. upstream_maxdiff is the TAA-k repo's _maxdiff_topn "
            "and is not this rule."
        )
    k, _, _ = largest_gap_k(sorted_scores, spec)
    return apply_bounds(k, spec)


def _pool_scores(sorted_full: np.ndarray, pool: int | str) -> list[float]:
    if pool == "full_corpus":
        return [float(score) for score in sorted_full]
    return [float(score) for score in sorted_full[: int(pool)]]


def taa_k(sorted_scores: np.ndarray, spec: dict) -> int:
    root = repo_root() / "third_party" / "taa-k"
    knee = load_function(root / "reranker.py", "_knee_detection", {})
    evt = load_function(
        root / "TAA-k.py",
        "evtCvmWindowTruncation",
        {"np": np, "genpareto": __import__("scipy.stats", fromlist=["genpareto"]).genpareto,
         "cramervonmises": __import__("scipy.stats", fromlist=["cramervonmises"]).cramervonmises},
    )
    scores = _pool_scores(sorted_scores, spec["candidate_pool"])
    n = len(scores)
    kneedle = int(knee(scores, min_topn=spec["min_topn"]))
    kneedle = min(kneedle, n)
    radius = int(math.sqrt(n * math.log10(max(n, 2))))
    window_min = max(int(spec["min_topn"]), kneedle - radius)
    window_max = min(n, kneedle + radius)
    topn = int(evt(scores, window_min, window_max, int(spec["window_step"])))
    return apply_bounds(min(topn, n), spec)


def surprise_k(sorted_scores: np.ndarray, spec: dict) -> int:
    import math as math_mod

    from scipy.stats import cramervonmises, genpareto

    root = repo_root() / "third_party" / "taa-k" / "surprise.py"
    cls = load_class(
        root,
        "TrueSurpriseTruncation",
        {"np": np, "math": math_mod, "genpareto": genpareto, "cramervonmises": cramervonmises},
        ("LEFT_TRIM_RATIO", "RIGHT_TRIM_RATIO", "MIN_NOISE_RATIO", "MIN_EXCESS_COUNT", "P_VALUE_THRESHOLD", "MIN_TOPN"),
    )
    scores = _pool_scores(sorted_scores, spec["candidate_pool"])
    truncator = cls(
        scores,
        leftTrimRatio=spec["left_trim"],
        rightTrimRatio=spec["right_trim"],
        minNoiseRatio=spec["min_noise_ratio"],
        minExcessCount=spec["min_excess_count"],
    )
    topn, _, _ = truncator.truncate(pValueThreshold=spec["p"], minTopn=spec["min_topn"])
    return apply_bounds(int(topn), spec)


def parse_route(content: str) -> tuple[bool, str]:
    """Copied from self_route_adapter.py. An empty reply escalates."""
    raw = (content or "").strip()
    normalized = raw.lower()
    if "unanswerable" in normalized:
        return True, "NEED_MORE"
    if re.search(r"\bneed[_\s-]?more\b", normalized) or re.search(r"\binsufficient\b", normalized):
        return True, "NEED_MORE"
    if not raw:
        return True, "NEED_MORE"
    return False, "ANSWERABLE"


def self_route_k(reply: str, spec: dict) -> int:
    escalated, _ = parse_route(reply)
    return int(spec["escalate_k"] if escalated else spec["seed_k"])


def describe(cfg: dict) -> str:
    lines = [
        "stage: baselines",
        f"evaluation_pool: {cfg['evaluation_pool']}",
        f"fixed_k: {cfg['fixed_k']}",
        "adaptive_k: implementation={implementation} ignore_extreme={ignore_extreme} "
        "ignore_extreme_tail={ignore_extreme_tail} retrieve_more={retrieve_more} "
        "candidate_pool={candidate_pool} k_min={k_min} k_clip={k_clip}".format(**cfg["adaptive_k"]),
        "taa_k: candidate_pool={candidate_pool} min_topn={min_topn} window_step={window_step} "
        "k_min={k_min} k_clip={k_clip} upstream=third_party/taa-k".format(**cfg["taa_k"]),
        "surprise: p={p} left_trim={left_trim} right_trim={right_trim} "
        "min_noise_ratio={min_noise_ratio} min_excess_count={min_excess_count} "
        "candidate_pool={candidate_pool} k_min={k_min} k_clip={k_clip} "
        "upstream=third_party/taa-k/surprise.py".format(**cfg["surprise"]),
        "self_route: seed_k={seed_k} escalate_k={escalate_k} route_max_tokens={route_max_tokens} "
        "route_max_context_chars={route_max_context_chars} prompt_file={prompt_file}".format(**cfg["self_route"]),
        "network_calls: no",
        "files_written: none",
    ]
    return "\n".join(lines)

