"""Chat model factory: OpenAI (default) or OpenRouter (USE_OPENROUTER=1)."""

from __future__ import annotations

import os
from typing import Any, Literal


def use_openrouter() -> bool:
    return os.getenv("USE_OPENROUTER", "").strip().lower() in ("1", "true", "yes", "on")


def init_project_llm(
    *,
    role: Literal["mini", "full"],
    temperature: float | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
):
    """
    ``mini`` — supervisor, researcher loop, webpage summarization.
    ``full`` — scoping, research compression, final report writer.

    OpenRouter model ids look like ``openai/gpt-4o-mini`` or ``anthropic/claude-3.5-sonnet``.
    Set ``OPENROUTER_MODEL_MINI`` / ``OPENROUTER_MODEL_FULL`` or rely on defaults.
    """
    if use_openrouter():
        from langchain_openrouter import ChatOpenRouter

        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "USE_OPENROUTER is enabled but OPENROUTER_API_KEY is not set."
            )
        if role == "mini":
            model = os.getenv("OPENROUTER_MODEL_MINI", "openai/gpt-4o-mini")
        else:
            model = os.getenv("OPENROUTER_MODEL_FULL", "openai/gpt-4o")
        cfg: dict[str, Any] = {"model": model, "api_key": key, **kwargs}
        if temperature is not None:
            cfg["temperature"] = temperature
        if max_tokens is not None:
            cfg["max_tokens"] = max_tokens
        referer = os.getenv("OPENROUTER_HTTP_REFERER")
        if referer:
            title = os.getenv("OPENROUTER_APP_TITLE", "Deep Research Agent")
            cfg["default_headers"] = {"HTTP-Referer": referer, "X-Title": title}
        return ChatOpenRouter(**cfg)

    from langchain.chat_models import init_chat_model

    spec = "openai:gpt-4.1-mini" if role == "mini" else "openai:gpt-4.1"
    cfg: dict[str, Any] = {"model": spec, "api_key": os.getenv("OPENAI_API_KEY"), **kwargs}
    if temperature is not None:
        cfg["temperature"] = temperature
    if max_tokens is not None:
        cfg["max_tokens"] = max_tokens
    return init_chat_model(**cfg)
