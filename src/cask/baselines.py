"""Budget selectors used beside CASK.

Adaptive-k is the largest-gap rule in compute_taguchi_k.py, which is the rule
the paper appendix describes. Surprise and TAA-k call the pinned TAA-k
functions. Self-route uses the route prompt and parse_route from
self_route_adapter.py. LLM-K uses the prompt in configs/prompts/llm_k.txt.
AB-RAG and DynamicRAG do not get a local reimplementation of their loops.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from cask.config import load_yaml
from cask.method import executed_k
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
        "llm_k",
        "ab_rag",
        "dynamicrag",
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
    """Largest adjacent gap, then add retrieve_more. From compute_taguchi_k.py."""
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


def llm_k(reply: str, evaluation_pool: int) -> int:
    match = re.search(r"\d+", reply or "")
    if not match:
        raise ValueError("LLM-K reply did not contain an integer")
    raw = int(match.group())
    if raw < 1:
        raise ValueError("LLM-K reply is below 1")
    return executed_k(raw, evaluation_pool)


def dynamicrag_prompt(query: str, docs: list[dict]) -> list[dict]:
    path = repo_root() / "third_party" / "DynamicRAG" / "inference.py"
    function = load_function(path, "get_prompt_docs", {})
    return function(query, docs)


def dynamicrag_ids(reply: str) -> list[int]:
    path = repo_root() / "third_party" / "DynamicRAG" / "inference.py"
    function = load_function(path, "map_function", {"re": re})
    parsed = function([reply])
    return [int(item) for item in parsed[0]]


def dynamicrag_k(reply: str, spec: dict, n_docs: int) -> int:
    if spec.get("selected_model") in (None, ""):
        raise ValueError(
            "dynamicrag.selected_model is null. The stub names gasolsun/DynamicRAG-7B and "
            "gasolsun/DynamicRAG-8B and does not choose one."
        )
    ids = [item for item in dynamicrag_ids(reply) if 1 <= item <= n_docs]
    return apply_bounds(len(set(ids)) if ids else 0, spec)


def ab_rag_status(spec: dict) -> str:
    checkout = repo_root() / "third_party" / "checkouts" / "ab-rag" / "experiments" / "04_adaptive_loop.py"
    schedule = spec.get("schedule")
    lines = [
        f"ab_rag.schedule: {schedule}",
        f"ab_rag checkout: {'present' if checkout.is_file() else 'MISSING'} {checkout.relative_to(repo_root())}",
        "ab_rag entry: experiments/04_adaptive_loop.py",
        "ab_rag does not reimplement confidence. A real run imports the checkout.",
    ]
    return "\n".join(lines)


def ab_rag_k(spec: dict, smoke_selected_k: int | None) -> int:
    if smoke_selected_k is not None:
        return int(smoke_selected_k)
    if spec.get("schedule") in (None, ""):
        raise ValueError(
            "ab_rag.schedule is null. Set upstream to use the cloned CONFIG, or project_scale "
            "to use the archived adapter schedule. This process does not choose."
        )
    checkout = repo_root() / "third_party" / "checkouts" / "ab-rag"
    if not (checkout / "experiments" / "04_adaptive_loop.py").is_file():
        raise FileNotFoundError(
            "AB-RAG checkout is missing. Run scripts/fetch_third_party.sh. "
            "The confidence loop is not reimplemented here."
        )
    raise RuntimeError(
        "AB-RAG checkout is present, and this runner still does not call 04_adaptive_loop.py. "
        "That script expects its own corpus, FAISS index, and generator. "
        "Wire that entry rather than a local confidence formula."
    )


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
        "llm_k: model={model} temperature={temperature} max_tokens={max_tokens} prompt_file={prompt_file}".format(
            **cfg["llm_k"]
        ),
        "dynamicrag: models={models} selected_model={selected_model} candidate_pool={candidate_pool} "
        "k_min={k_min} k_clip={k_clip}".format(**cfg["dynamicrag"]),
        ab_rag_status(cfg["ab_rag"]),
        "network_calls: no",
        "files_written: none",
    ]
    return "\n".join(lines)

