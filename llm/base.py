"""Normalized interfaces and error types for streaming LLM backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Protocol

BackendName = Literal["ollama", "openrouter", "gemini"]


class LLMBackendError(RuntimeError):
    """Raised when an LLM backend fails to produce a valid completion."""


class LLMTimeoutError(LLMBackendError):
    """Raised when an LLM backend exceeds TTFT or total stream timeout."""


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class StreamEvent:
    kind: Literal["first_token", "text_delta", "tool_calls", "done"]
    text: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()


class LLMBackend(Protocol):
    name: BackendName
    model: str
    ttft_timeout_s: float

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]: ...

    async def close(self) -> None: ...
