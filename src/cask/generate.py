"""Fill the paper prompt and call the LLM boundary.

The prompt file is the protocol string. max_tokens is taken from the generation
config and may be null. A character limit is applied only when the config sets
context_char_limit to an integer. The paper config leaves that key null.
"""

from __future__ import annotations

from pathlib import Path

from cask.config import load_generation
from cask.paths import repo_root


def load_prompt(cfg: dict, root: Path | None = None) -> str:
    root = root or repo_root()
    return (root / cfg["prompt_file"]).read_text(encoding="utf-8")


def build_context(chunks: list[str], separator: str, char_limit) -> str:
    if "separator" == "":
        raise ValueError("separator is empty")
    text = separator.join(chunks)
    if char_limit is None:
        return text
    if int(char_limit) < 1:
        raise ValueError("context_char_limit must be null or a positive integer")
    return text[: int(char_limit)]


def render_prompt(template: str, question: str, chunks: list[str], separator: str, char_limit) -> str:
    context = build_context(chunks, separator, char_limit)
    return template.format(context=context, question=question)


def describe(cfg: dict, root: Path) -> str:
    prompt = root / cfg["prompt_file"]
    return "\n".join(
        [
            "stage: generate",
            f"model: {cfg['model']}",
            f"temperature: {cfg['temperature']}",
            f"max_tokens: {cfg['max_tokens']}",
            f"prompt_file: {'present' if prompt.is_file() else 'MISSING'} {cfg['prompt_file']}",
            f"context_separator: {cfg.get('context_separator', 'MISSING')!r}",
            f"context_char_limit: {cfg.get('context_char_limit', 'MISSING')}",
            "network_calls: no",
            "files_written: none",
        ]
    )


def require_generation_fields(cfg: dict) -> None:
    load_generation_fields = ("model", "temperature", "max_tokens", "prompt_file", "context_separator", "context_char_limit")
    missing = [key for key in load_generation_fields if key not in cfg]
    if missing:
        raise ValueError("generation config is missing " + ", ".join(missing))
    load_generation(repo_root() / "configs" / "generation.yaml")
