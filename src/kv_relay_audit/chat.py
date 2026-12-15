"""Chat turns shared by task and model adapters."""

from __future__ import annotations

ChatMessage = dict[str, str]
"""One chat turn, ``{"role": ..., "content": ...}``, as chat templates take it."""


def system_user_chat(system_message: str, content: str) -> list[ChatMessage]:
    return [{"role": "system", "content": system_message}, {"role": "user", "content": content}]
