"""Synthetic check of the paper formula, the LLM stub, and the stubbed pipeline.

The formula rows exist only in memory. The pipeline writes under the evidence directory.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import numpy as np

from cask.config import load_generation, load_method_config
from cask.llm import StubClient
from cask.method import all_pairs_mean_cosine, estimate_k, l2_normalize, soft_support, temperature_from_b
from cask.paths import repo_root


class _Guard:
    def __init__(self) -> None:
        self.attempts: list = []
        self._orig_connect = socket.socket.connect
        self._orig_create = socket.create_connection

    def install(self) -> None:
        attempts = self.attempts
        orig_connect = self._orig_connect

        def connect(sock, address):
            attempts.append(address)
            raise RuntimeError(f"network blocked: {address}")

        def create_connection(*args, **kwargs):
            attempts.append(args[0] if args else kwargs)
            raise RuntimeError("network blocked")

        socket.socket.connect = connect  # type: ignore[method-assign]
        socket.create_connection = create_connection  # type: ignore[assignment]
        self._orig_connect = orig_connect

    def restore(self) -> None:
        socket.socket.connect = self._orig_connect  # type: ignore[method-assign]
        socket.create_connection = self._orig_create  # type: ignore[assignment]


def _wide_support_scores() -> np.ndarray:
    """Scores whose soft support is far above the paper's 350-candidate pool."""
    # z is invariant to an affine rescaling of a linspace, so the count grows with N.
    return np.linspace(0.0, 1.0, 2000)


def run_smoke(evidence: Path) -> int:
    guard = _Guard()
    guard.install()
    try:
        method = load_method_config()
        if method.get("formula") != "khat":
            raise RuntimeError("method config is not the paper formula")
        if "evaluation_pool" in method:
            raise RuntimeError("method config contains an evaluation pool")
        scores = _wide_support_scores()
        temperature = 1.0
        support = soft_support(scores, temperature)
        k_hat = estimate_k(scores, temperature)
        if k_hat <= 350:
            raise RuntimeError(f"synthetic K_hat={k_hat} did not exceed 350. The estimator may be capped.")
        rng = np.random.default_rng(0)
        raw = rng.normal(size=(12, 4))
        unit = l2_normalize(raw)
        b = all_pairs_mean_cosine(unit)
        temperature_from_b(b)
        try:
            l2_normalize(np.zeros((2, 3)))
        except ValueError:
            zero_row_raises = True
        else:
            zero_row_raises = False
        try:
            soft_support(np.ones(4), 1.0)
        except ValueError:
            zero_sigma_raises = True
        else:
            zero_sigma_raises = False
        generation = load_generation()
        client = StubClient()
        answer = client.complete(
            model=generation["model"],
            temperature=float(generation["temperature"]),
            messages=[{"role": "user", "content": "synthetic question"}],
            max_tokens=generation["max_tokens"],
        )
        payload = {
            "command": "python -m cask smoke",
            "formula": "khat",
            "temperature_used_for_wide_scores": temperature,
            "raw_support": support,
            "k_hat": k_hat,
            "k_hat_exceeds_350": k_hat > 350,
            "evaluation_pool_applied_inside_estimator": False,
            "zero_row_raises": zero_row_raises,
            "zero_sigma_raises": zero_sigma_raises,
            "b_of_random_unit_rows": b,
            "stub_answer": answer,
            "stub_calls": len(client.calls),
            "stub_max_tokens": client.calls[0]["max_tokens"],
            "openai_imported": "openai" in sys.modules,
            "network_connect_attempts": len(guard.attempts),
            "generation_model": generation["model"],
            "generation_temperature": generation["temperature"],
            "generation_max_tokens_in_config": generation["max_tokens"],
            "files_written": [str(evidence)],
            "does_not_prove": [
                "The synthetic scores are not AP News, Podcast, or earnings calls.",
                "No embedding file was loaded.",
                "No OpenRouter or Gemini request was sent.",
                "Shipped CSVs in results/paper were not recomputed.",
                "A K_hat above 350 only shows that this process did not apply the evaluation pool.",
            ],
        }
        if not zero_row_raises or not zero_sigma_raises:
            raise RuntimeError("numerical floors were accepted")
        if payload["openai_imported"] or payload["network_connect_attempts"] or payload["stub_max_tokens"] is not None:
            raise RuntimeError(f"smoke boundary failed: {payload}")
        from cask.pipeline import run_pipeline

        pipeline_dir = evidence.parent / "pipeline"
        if pipeline_dir.exists():
            raise RuntimeError(f"refuse to reuse {pipeline_dir}")
        code = run_pipeline(repo_root() / "configs" / "smoke_pipeline.yaml", dry_run=False, run_dir=pipeline_dir, replies=None)
        if code != 0:
            raise RuntimeError(f"smoke pipeline exited {code}")
        if guard.attempts or "openai" in sys.modules:
            raise RuntimeError("smoke pipeline touched the network boundary")
        budgets = json.loads(
            __import__("pandas").read_csv(pipeline_dir / "budgets.csv").to_json(orient="records")
        )
        payload["pipeline_queries"] = len(budgets)
        payload["pipeline_k_hat"] = [row["K_hat"] for row in budgets]
        payload["pipeline_k_eval"] = [row["K_eval"] for row in budgets]
        payload["pipeline_pool"] = 5
        payload["pipeline_k_hat_exceeds_pool"] = all(row["K_hat"] > 5 for row in budgets)
        payload["pipeline_methods"] = sorted(key.removeprefix("K_") for key in budgets[0] if key.startswith("K_"))
        payload["dynamicrag_weights_loaded"] = False
        payload["ab_rag_backend"] = "smoke_fixture"
        payload["network_connect_attempts"] = len(guard.attempts)
        payload["openai_imported"] = "openai" in sys.modules
        payload["files_written"] = [str(evidence), str(pipeline_dir)]
        payload["does_not_prove"] = [
            "The synthetic passages are not AP News, Podcast, or earnings calls.",
            "Embeddings are a local stub. No model weights were downloaded.",
            "No OpenRouter, Gemini, or reranker request was sent.",
            "DynamicRAG weights were not loaded. The reply is the fixture string.",
            "AB-RAG confidence was not computed. The fixture supplies smoke_selected_k.",
            "Shipped CSVs in results/paper were not recomputed.",
            "A K_hat above 350 only shows that the estimator itself did not apply the evaluation pool.",
            "A pipeline K_hat above 5 only shows that the smoke pool is applied by executed_k, after the estimator.",
        ]
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: payload[k] for k in ("k_hat", "k_hat_exceeds_350", "pipeline_queries", "pipeline_k_hat", "network_connect_attempts", "openai_imported")}))
        print(f"wrote {evidence}")
        return 0
    finally:
        guard.restore()
