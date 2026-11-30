"""Pipeline dry-run, hybrid ranks, and the stubbed smoke chain."""

from __future__ import annotations

import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from cask.baselines import largest_gap_k
from cask.cli import main
from cask.corpus import describe, load_corpus_config
from cask.paths import repo_root
from cask.pipeline import run_pipeline
from cask.retrieve import hybrid_order

ROOT = repo_root()


class PipelineTests(unittest.TestCase):
    def test_sources_do_not_import_archive(self) -> None:
        for path in (ROOT / "src" / "cask").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertFalse(name.startswith("archive"), path.name)

    def test_primary_dry_run_names_every_stage_and_model(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["pipeline", "--config", str(ROOT / "configs/primary_pipeline.yaml"), "--dry-run"])
        self.assertEqual(code, 0)
        text = buf.getvalue()
        for stage in ("stage: corpus", "stage: embed", "stage: retrieve", "stage: baselines", "stage: generate", "stage: evaluate"):
            self.assertIn(stage, text)
        for model in (
            "Alibaba-NLP/gte-large-en-v1.5",
            "BAAI/bge-m3",
            "Alibaba-NLP/gte-multilingual-base",
            "Qwen/Qwen3-Embedding-0.6B",
            "BAAI/bge-reranker-v2-m3",
            "google/gemini-2.5-flash",
        ):
            self.assertIn(model, text)
        self.assertIn("files_written: none", text)
        self.assertIn("network_calls: no", text)
        self.assertFalse((ROOT / "results" / "runs" / "primary").exists())

    def test_missing_primary_inputs_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = run_pipeline(
                    ROOT / "configs/primary_pipeline.yaml",
                    dry_run=False,
                    run_dir=Path(tmp),
                    replies=None,
                )
            self.assertEqual(code, 2)
            self.assertIn("files_written: none", buf.getvalue())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_smoke_pipeline_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            code = run_pipeline(ROOT / "configs/smoke_pipeline.yaml", dry_run=False, run_dir=dest, replies=None)
            self.assertEqual(code, 0)
            first = (dest / "budgets.jsonl").read_text(encoding="utf-8").strip().splitlines()
            buf = io.StringIO()
            with redirect_stdout(buf):
                again = run_pipeline(ROOT / "configs/smoke_pipeline.yaml", dry_run=False, run_dir=dest, replies=None)
            self.assertEqual(again, 0)
            self.assertIn("resume:", buf.getvalue())
            second = (dest / "budgets.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(first), 2)
            self.assertEqual(second, first)
            row = json.loads(first[0])
            self.assertGreater(row["K_hat"], 5)
            self.assertEqual(row["K_eval"], 5)

    def test_hybrid_ranks_are_one_based(self) -> None:
        dense = np.array([0.1, 0.9, 0.2])
        lexical = np.array([0.8, 0.1, 0.05])
        order = hybrid_order(dense, lexical, dense_weight=0.8, bm25_weight=0.2, rrf_constant=60, pool=1)
        # Document 1 is dense rank 1. Document 0 is BM25 rank 1.
        # 0.8/61 + 0.2/62 beats 0.8/62 + 0.2/61.
        self.assertEqual(int(order[0]), 1)

    def test_largest_gap_uses_the_config(self) -> None:
        scores = np.array([10, 9, 8, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=float)
        k, raw, gap = largest_gap_k(
            scores,
            {"ignore_extreme": 0.0, "ignore_extreme_tail": 0.0, "retrieve_more": 0},
        )
        self.assertEqual(raw, 2)
        self.assertEqual(k, 3)
        self.assertAlmostEqual(gap, 7.0)

    def test_ect_chunker_merges_or_drops_the_short_tail(self) -> None:
        from cask.corpus import chunk_text

        def encode(text: str) -> list[int]:
            return [ord(char) for char in text]

        def decode(ids: list[int]) -> str:
            return "".join(chr(item) for item in ids)

        # 12 tokens, window 5, min_keep 3: windows of 5, 5, 2. The tail of 2
        # does not fit onto the previous window of 5, so it is dropped.
        pieces = chunk_text("abcdefghijkl", encode=encode, decode=decode, window_tokens=5, min_keep=3)
        self.assertEqual(pieces, ["abcde", "fghij"])
        short = chunk_text("ab", encode=encode, decode=decode, window_tokens=5, min_keep=3)
        self.assertEqual(short, ["ab"])

    def test_retrieval_passages_are_not_the_autoq_cut(self) -> None:
        cfg = load_corpus_config(ROOT / "configs" / "corpora.yaml")
        recipes = cfg["chunk_recipe"]
        for corpus_id in ("ap_news", "podcast"):
            recipe = recipes[corpus_id]
            self.assertEqual(recipe["producer"], "graph_rag_distribution")
            self.assertIsNone(recipe["tokenizer"])
            self.assertEqual(recipe["window_tokens"], 600)
            self.assertEqual(recipe["overlap_tokens"], 100)
            self.assertFalse(recipe["rebuild_in_this_repo"])
        self.assertFalse((ROOT / "benchmarkqed" / "ap_news" / "settings_autoq.yaml").exists())
        podcast_autoq = recipes["podcast"]["autoq_internal"]
        self.assertEqual(podcast_autoq["tokenizer"], "o200k_base")
        self.assertEqual(podcast_autoq["applies_to"], "question_generation")
        self.assertEqual(podcast_autoq["role"], "diagnostic")
        ect = recipes["ect_qa"]
        self.assertEqual(ect["producer"], "ingest_mhrag_ect")
        self.assertEqual(ect["tokenizer"], "cl100k_base")
        self.assertEqual(ect["overlap_tokens"], 0)
        self.assertEqual(ect["autoq_internal"]["tokenizer"], "o200k_base")
        self.assertEqual(ect["autoq_internal"]["applies_to"], "question_generation")
        text = describe(cfg, ROOT)
        self.assertIn("producer=graph_rag_distribution", text)
        self.assertIn("rebuild=no", text)
        self.assertIn("autoq_not_passages ect_qa: tokenizer=o200k_base", text)
        self.assertIn("applies_to=question_generation", text)


if __name__ == "__main__":
    unittest.main()
