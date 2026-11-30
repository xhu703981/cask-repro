"""LLM boundary.

Smoke tests use StubClient. A network client is constructed only when the
caller passes kind='openrouter' and the process has CASK_ALLOW_NETWORK=1.
Nothing in `cask smoke`, `cask estimate`, or `cask plan` does that.
"""

from __future__ import annotations

import os
from typing import Any


class StubClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        model: str,
        temperature: float,
        messages: list[dict[str, str]],
        max_tokens: int | None,
    ) -> str:
        self.calls.append(
            {
                "model": model,
                "temperature": temperature,
                "messages": messages,
                "max_tokens": max_tokens,
            }
        )
        return "stub-answer"


def openrouter_complete(
    *,
    model: str,
    temperature: float,
    messages: list[dict[str, str]],
    max_tokens: int | None,
) -> str:
    if os.environ.get("CASK_ALLOW_NETWORK") != "1":
        raise RuntimeError(
            "Refusing to call OpenRouter. Export CASK_ALLOW_NETWORK=1 after you mean to spend API quota."
        )
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    import openai

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": messages,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    client = openai.OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def make_client(kind: str):
    if kind == "stub":
        return StubClient()
    if kind == "openrouter":
        raise RuntimeError(
            "Call openrouter_complete directly. cask smoke does not build a network client."
        )
    raise ValueError(f"unknown client kind {kind}")
