"""Load experiment YAML. Missing method fields raise. Caps are not filled in."""

from __future__ import annotations

from pathlib import Path

import yaml

from cask.paths import repo_root


METHOD_FORBIDDEN = {
    "evaluation_pool",
    "k_max",
    "k_min",
    "n_ref",
    "max_tokens",
    "top_k",
    "clip_max",
}


def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a mapping")
    return data


def load_method_config(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "cask_method.yaml")
    cfg = load_yaml(path)
    if cfg.get("formula") != "khat":
        raise ValueError("configs/cask_method.yaml formula must be khat")
    if cfg.get("b_definition") != "all_pairs":
        raise ValueError("the paper b is the all-pairs mean. cask_method.yaml must say all_pairs")
    present = METHOD_FORBIDDEN.intersection(cfg)
    if present:
        raise ValueError(
            "cask_method.yaml contains fields that are not part of the estimator: "
            + ", ".join(sorted(present))
        )
    return cfg


def load_corpora(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "corpora.yaml")
    cfg = load_yaml(path)
    if not cfg.get("corpora") or not cfg.get("qtypes"):
        raise ValueError("configs/corpora.yaml needs corpora and qtypes")
    return cfg


def load_estimate_config(path: Path) -> dict:
    cfg = load_yaml(path)
    formula = cfg.get("formula")
    if formula not in {"khat", "size_rescaled_nref"}:
        raise ValueError(f"{path} formula must be khat or size_rescaled_nref")
    inputs = cfg.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError(f"{path} needs an inputs list")
    if formula == "khat":
        if cfg.get("b_definition") != "all_pairs":
            raise ValueError(f"{path} uses the paper formula, so b_definition must be all_pairs")
        if "n_ref" in cfg:
            raise ValueError(f"{path} is the paper formula and must not set n_ref")
    else:
        if "n_ref" not in cfg:
            raise ValueError(f"{path} uses size rescaling and must set n_ref")
        if int(cfg["n_ref"]) < 1:
            raise ValueError("n_ref must be a positive integer")
        if cfg.get("b_definition") not in {"all_pairs", "between_document"}:
            raise ValueError(f"{path} must set b_definition to all_pairs or between_document")
    if "evaluation_pool" in cfg and cfg["evaluation_pool"] is not None:
        if int(cfg["evaluation_pool"]) < 1:
            raise ValueError("evaluation_pool must be a positive integer when it is set")
    return cfg


def load_generation(path: Path | None = None) -> dict:
    path = path or (repo_root() / "configs" / "generation.yaml")
    cfg = load_yaml(path)
    for key in ("model", "temperature", "max_tokens", "prompt_file"):
        if key not in cfg:
            raise ValueError(f"{path} is missing {key}")
    if cfg["max_tokens"] is not None and int(cfg["max_tokens"]) < 1:
        raise ValueError("max_tokens must be null or a positive integer")
    return cfg


def iter_experiment_paths() -> list[Path]:
    directory = repo_root() / "configs" / "experiments"
    return sorted(directory.glob("*.yaml"))


def load_experiment(path: Path) -> dict:
    cfg = load_yaml(path)
    for key in ("id", "title", "kind", "api", "command", "shipped_dir", "inputs"):
        if key not in cfg:
            raise ValueError(f"{path} is missing {key}")
    if cfg["kind"] == "estimate":
        load_estimate_config(path)
    return cfg
