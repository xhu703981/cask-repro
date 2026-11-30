"""Embed passages and queries and cache the matrices.

The model id, revision, and prefixes come from configs/embeddings.yaml. They
are the values in archive/legacy_scripts/embedding_swap_k_selection.py. A real
encode imports sentence-transformers only when the backend is
sentence_transformers. The stub backend hashes the text. Neither path truncates
a text that exceeds the configured max sequence length.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from cask.config import load_yaml
from cask.method import l2_normalize
from cask.paths import repo_root


def load_embed_config(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "embeddings.yaml")
    cfg = load_yaml(path)
    for key in ("primary", "backend", "models"):
        if key not in cfg:
            raise ValueError(f"{path} is missing {key}")
    if cfg["primary"] not in cfg["models"]:
        raise ValueError("primary embedding model is not in models")
    for name, model in cfg["models"].items():
        for key in ("hf_id", "revision", "query_prefix", "doc_prefix", "output_dir", "max_seq_length"):
            if key not in model:
                raise ValueError(f"embedding model {name} is missing {key}")
    if cfg["backend"] == "stub" and ("dimension" not in cfg or "shared_component" not in cfg):
        raise ValueError("stub embeddings require dimension and shared_component")
    if cfg["backend"] == "sentence_transformers":
        for key in ("batch", "shard", "normalize"):
            if key not in cfg:
                raise ValueError(f"sentence_transformers backend is missing {key}")
    return cfg


def stub_matrix(texts: list[str], dimension: int, shared_component: float) -> np.ndarray:
    if dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if not 0.0 < shared_component < 1.0:
        raise ValueError("shared_component must be strictly between 0 and 1")
    base = np.ones(dimension, dtype=np.float64)
    base = base / np.linalg.norm(base)
    rows = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
        noise = np.random.default_rng(seed).normal(size=dimension)
        rows.append(shared_component * base + (1.0 - shared_component) * noise)
    return l2_normalize(np.vstack(rows)).astype(np.float32)


def assert_within_max_seq(lengths: list[int], max_seq_length: int, label: str) -> None:
    over = sum(1 for length in lengths if length > max_seq_length)
    if over:
        raise RuntimeError(
            f"{label}: {over} texts exceed max_seq_length {max_seq_length}. "
            "The embedding runners refused truncation."
        )


def matrix_path(output_dir: Path, corpus: str, qtype: str | None) -> Path:
    name = f"{corpus}_doc_emb.npy" if qtype is None else f"{corpus}_{qtype}_q_emb.npy"
    return output_dir / name


def describe(cfg: dict, root: Path, corpora: list[dict], qtypes: list[str]) -> str:
    lines = ["stage: embed", f"backend: {cfg['backend']}", "network_calls: no"]
    for name in [cfg["primary"], *[item for item in cfg["models"] if item != cfg["primary"]]]:
        model = cfg["models"][name]
        lines.append(
            f"model {name}: hf_id={model['hf_id']} revision={model['revision']} "
            f"max_seq_length={model['max_seq_length']} "
            f"query_prefix={model['query_prefix']!r} doc_prefix={model['doc_prefix']!r}"
        )
        out = root / model["output_dir"]
        for corpus in corpora:
            for qtype in [None, *qtypes]:
                path = matrix_path(out, corpus["id"], qtype)
                rel = path.relative_to(root) if path.is_relative_to(root) else path
                state = "present" if path.is_file() else "MISSING"
                lines.append(f"  {state}  {rel}")
    if cfg["backend"] == "sentence_transformers":
        lines.append(f"batch: {cfg['batch']}")
        lines.append(f"shard: {cfg['shard']}")
        lines.append("sentence_transformers is imported only for a real encode")
    lines.append("files_written: none" if cfg.get("_dry_run") else "files_written: embedding matrices that are missing")
    return "\n".join(lines)


def _load_encoder(model_name: str, model: dict):
    import torch
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        model["hf_id"], revision=model["revision"], trust_remote_code=True, device="cpu"
    )
    if model_name.startswith("gte-") and "v1.5" in model_name:
        # transformers 5 leaves this remote model's position and RoPE buffers empty.
        # The archived loader rebuilds them the way the model __init__ does.
        auto = encoder[0].auto_model
        embeddings = auto.embeddings
        embeddings._init_rope(auto.config)
        embeddings.register_buffer(
            "position_ids", torch.arange(auto.config.max_position_embeddings), persistent=False
        )
    if torch.cuda.is_available():
        encoder = encoder.to("cuda").half()
    return encoder


def encode_texts(cfg: dict, model_name: str, texts: list[str], prefix: str) -> np.ndarray:
    model = cfg["models"][model_name]
    prefixed = [prefix + text for text in texts]
    if cfg["backend"] == "stub":
        assert_within_max_seq([len(text.split()) for text in prefixed], int(model["max_seq_length"]), model_name)
        return stub_matrix(prefixed, int(cfg["dimension"]), float(cfg["shared_component"]))
    if cfg["backend"] != "sentence_transformers":
        raise ValueError(f"unknown embedding backend {cfg['backend']}")
    from sentence_transformers import SentenceTransformer

    encoder = _load_encoder(model_name, model)
    lengths = [len(encoder.tokenizer.encode(text, add_special_tokens=False)) for text in prefixed]
    assert_within_max_seq(lengths, int(model["max_seq_length"]), model_name)
    if not cfg["normalize"]:
        raise ValueError("the paper matrices are L2-normalized. Set normalize: true or change the config.")
    return encoder.encode(
        prefixed,
        batch_size=int(cfg["batch"]),
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)


def write_missing(
    cfg: dict,
    root: Path,
    model_name: str,
    corpus_id: str,
    documents: list[str],
    queries: dict[str, list[str]],
) -> list[Path]:
    model = cfg["models"][model_name]
    out = root / model["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    written = []
    doc_path = matrix_path(out, corpus_id, None)
    if not doc_path.exists():
        np.save(doc_path, encode_texts(cfg, model_name, documents, model["doc_prefix"]))
        written.append(doc_path)
    for qtype, texts in queries.items():
        path = matrix_path(out, corpus_id, qtype)
        if path.exists():
            continue
        np.save(path, encode_texts(cfg, model_name, texts, model["query_prefix"]))
        written.append(path)
    meta = {
        "model": model_name,
        "hf_id": model["hf_id"],
        "revision": model["revision"],
        "query_prefix": model["query_prefix"],
        "doc_prefix": model["doc_prefix"],
        "max_seq_length": model["max_seq_length"],
        "backend": cfg["backend"],
        "normalize": True if cfg["backend"] == "stub" else bool(cfg["normalize"]),
    }
    (out / "embed_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return written
