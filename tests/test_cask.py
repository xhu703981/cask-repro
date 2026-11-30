"""Cheap checks for the paper formula and the CLI. No network and no embeddings."""

from __future__ import annotations

import io
import json
import math
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cask.cli import main  # noqa: E402
from cask.config import load_estimate_config, load_method_config, load_yaml  # noqa: E402
from cask.method import (  # noqa: E402
    all_pairs_mean_cosine,
    estimate_k,
    executed_k,
    l2_normalize,
    size_rescaled_k,
    soft_support,
    temperature_from_b,
)


class MethodTests(unittest.TestCase):
    def test_soft_support_and_k_hat_match_the_formula(self) -> None:
        scores = np.array([1.0, 0.0])
        support = soft_support(scores, 1.0)
        self.assertAlmostEqual(support, 1.0 + math.exp(-2.0))
        self.assertEqual(estimate_k(scores, 1.0), 2)

    def test_wide_support_is_not_cut_at_350(self) -> None:
        scores = np.linspace(0.0, 1.0, 2000)
        k_hat = estimate_k(scores, 1.0)
        self.assertGreater(k_hat, 350)
        self.assertEqual(executed_k(k_hat, 350), 350)

    def test_zero_sigma_and_zero_row_raise(self) -> None:
        with self.assertRaises(ValueError):
            soft_support(np.ones(4), 1.0)
        with self.assertRaises(ValueError):
            l2_normalize(np.zeros((2, 3)))

    def test_b_matches_the_pair_average(self) -> None:
        rows = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        manual = (rows @ rows.T).sum()
        manual = (manual - 3) / (3 * 2)
        self.assertAlmostEqual(all_pairs_mean_cosine(rows), manual)
        temperature_from_b(0.5)

    def test_size_rescale_needs_an_explicit_n_ref(self) -> None:
        self.assertEqual(size_rescaled_k(10.0, 100, 3037), math.ceil(10.0 * 3037 / 100))

    def test_estimate_k_has_no_pool_argument(self) -> None:
        import inspect

        self.assertNotIn("evaluation_pool", inspect.signature(estimate_k).parameters)

    def test_method_yaml_has_no_caps(self) -> None:
        cfg = load_method_config(ROOT / "configs" / "cask_method.yaml")
        self.assertEqual(cfg["formula"], "khat")
        self.assertNotIn("evaluation_pool", cfg)
        published = load_estimate_config(ROOT / "configs" / "experiments" / "00_published_budgets.yaml")
        self.assertEqual(published["n_ref"], 3037)
        self.assertEqual(published["evaluation_pool"], 350)

    def test_method_yaml_rejects_a_pool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "method.yaml"
            path.write_text("formula: khat\nb_definition: all_pairs\nevaluation_pool: 350\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_method_config(path)

    def test_baselines_are_explicit(self) -> None:
        cfg = load_yaml(ROOT / "configs" / "baselines.yaml")
        self.assertEqual(cfg["evaluation_pool"], 350)
        self.assertEqual(cfg["self_route"]["seed_k"], 10)
        self.assertEqual(cfg["self_route"]["escalate_k"], 300)
        self.assertEqual(cfg["surprise"]["p"], 0.1)
        self.assertEqual(cfg["fixed_k"], [10, 100, 300])
        generation = load_yaml(ROOT / "configs" / "generation.yaml")
        self.assertIsNone(generation["max_tokens"])


class CliTests(unittest.TestCase):
    def test_dry_run_writes_nothing_and_strict_estimate_exits_2(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["estimate", "--config", str(ROOT / "configs/experiments/00_paper_formula.yaml"), "--dry-run"])
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self.assertIn("files_written: none", text)
        self.assertIn("MISSING", text)
        self.assertIn("network_calls: no", text)
        out = ROOT / "results" / "runs" / "should_not_write.csv"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([
                "estimate",
                "--config",
                str(ROOT / "configs/experiments/00_paper_formula.yaml"),
                "--output",
                str(out),
            ])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists())

    def test_plan_lists_experiments_without_writing(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["plan", "--dry-run"])
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self.assertIn("id: 03_answer_quality", text)
        self.assertIn("id: 14_multihop_rag", text)
        self.assertIn("id: 16_subcorpus", text)
        self.assertNotIn("id: 17_nfcorpus", text)
        self.assertIn("files_written: none", text)
        self.assertIn("MISSING", text)

    def test_show_reads_shipped_budgets(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["show", "--experiment", "00_published_budgets"])
        self.assertEqual(code, 0)
        self.assertIn("gte_budgets_360.csv", buf.getvalue())
        self.assertIn("data_rows=360", buf.getvalue())

    def test_smoke_blocks_network_and_restores_sockets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp) / "evidence.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["smoke", "--evidence", str(evidence)])
            self.assertEqual(code, 0)
            payload = json.loads(evidence.read_text(encoding="utf-8"))
            self.assertTrue(payload["k_hat_exceeds_350"])
            self.assertTrue(payload["pipeline_k_hat_exceeds_pool"])
            self.assertEqual(payload["pipeline_queries"], 2)
            self.assertEqual(payload["network_connect_attempts"], 0)
            self.assertFalse(payload["openai_imported"])
            self.assertNotIn("llm_k", payload["pipeline_methods"])
            self.assertNotIn("ab_rag", payload["pipeline_methods"])
            self.assertNotIn("dynamicrag", payload["pipeline_methods"])
            self.assertIsNone(payload["stub_max_tokens"])
        self.assertEqual(socket.create_connection.__module__, "socket")
        probe = socket.socket()
        probe.close()


if __name__ == "__main__":
    unittest.main()
