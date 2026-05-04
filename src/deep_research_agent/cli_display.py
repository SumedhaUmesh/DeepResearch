"""Format LangGraph / LangChain message lists for terminal output."""

from __future__ import annotations

from langchain_core.messages import BaseMessage


def format_messages(messages: list) -> None:
    """Print each message with a type label (CLI)."""
    for msg in messages:
        if isinstance(msg, str):
            print("[str]")
            print(msg)
            print("-" * 80)
            continue
        if isinstance(msg, BaseMessage):
            content = msg.content
            if not isinstance(content, str):
                content = repr(content)
            print(f"[{type(msg).__name__}]")
            print(content)
            print("-" * 80)
            continue
        print(f"[{type(msg).__name__}]")
        print(getattr(msg, "content", str(msg)))
        print("-" * 80)
