"""OpenAI-compatible streaming client for Ollama and OpenRouter."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, AsyncIterator

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI

from config import AssistantConfig, get_openrouter_api_key
from llm.base import (
    BackendName,
    LLMBackendError,
    LLMTimeoutError,
    StreamEvent,
    ToolCallRequest,
)


@dataclass(frozen=True)
class BackendSet:
    """All configured LLM backends for a runtime session."""

    ollama: OpenAICompatBackend
    openrouter: OpenAICompatBackend | None
    gemini: Any | None


@dataclass
class _ToolCallAccumulator:
    id: str = ""
    name: str = ""
    arguments_parts: list[str] = field(default_factory=list)

    def build(self, index: int) -> ToolCallRequest:
        call_id = self.id or f"call_{index}"
        args = "".join(self.arguments_parts).strip() or "{}"
        return ToolCallRequest(id=call_id, name=self.name, arguments_json=args)


class OpenAICompatBackend:
    """Streaming tool-calling client using the OpenAI Python SDK."""

    def __init__(
        self,
        *,
        name: BackendName,
        base_url: str,
        api_key: str,
        model: str,
        ttft_timeout_s: float,
        total_timeout_s: float = 30.0,
        temperature: float = 0.2,
        extra_body: dict[str, Any] | None = None,
        default_headers: dict[str, str] | None = None,
        client: Any | None = None,
    ) -> None:
        self.name: BackendName = name
        self.base_url = base_url
        self.model = model
        self.ttft_timeout_s = ttft_timeout_s
        self.total_timeout_s = total_timeout_s
        self.temperature = temperature
        self._extra_body = extra_body
        self._owns_client = client is None
        self._client = client or AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=total_timeout_s,
            max_retries=0,
            default_headers=default_headers,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self._extra_body:
            kwargs["extra_body"] = self._extra_body

        start = time.perf_counter()
        ttft_deadline = start + self.ttft_timeout_s
        total_deadline = start + self.total_timeout_s
        first_token_seen = False
        tool_accumulators: dict[int, _ToolCallAccumulator] = {}

        stream = None
        try:
            remaining_ttft = max(0.001, ttft_deadline - time.perf_counter())
            stream = await asyncio.wait_for(
                self._client.chat.completions.create(**kwargs),
                timeout=remaining_ttft,
            )
            stream_iter = stream.__aiter__()

            while True:
                now = time.perf_counter()
                deadline = total_deadline if first_token_seen else ttft_deadline
                remaining = deadline - now
                if remaining <= 0:
                    if not first_token_seen:
                        raise LLMTimeoutError(
                            f"{self.name} ({self.model}) timed out waiting for first token "
                            f"after {self.ttft_timeout_s:.1f}s"
                        )
                    raise LLMTimeoutError(
                        f"{self.name} ({self.model}) exceeded total timeout of {self.total_timeout_s:.1f}s"
                    )

                try:
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as exc:
                    if not first_token_seen:
                        raise LLMTimeoutError(
                            f"{self.name} ({self.model}) timed out waiting for first token "
                            f"after {self.ttft_timeout_s:.1f}s"
                        ) from exc
                    raise LLMTimeoutError(
                        f"{self.name} ({self.model}) stream stalled after {self.total_timeout_s:.1f}s"
                    ) from exc

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue

                content = getattr(delta, "content", None)
                if content:
                    first_token_seen = True
                    yield StreamEvent(kind="text_delta", text=str(content))

                delta_tool_calls = getattr(delta, "tool_calls", None) or []
                if delta_tool_calls:
                    if not first_token_seen:
                        first_token_seen = True
                        yield StreamEvent(kind="first_token")
                    for tc in delta_tool_calls:
                        idx = int(getattr(tc, "index", 0) or 0)
                        acc = tool_accumulators.setdefault(idx, _ToolCallAccumulator())
                        tc_id = getattr(tc, "id", None)
                        if tc_id:
                            acc.id = str(tc_id)
                        fn = getattr(tc, "function", None)
                        if fn is not None:
                            fn_name = getattr(fn, "name", None)
                            if fn_name:
                                acc.name += str(fn_name)
                            fn_args = getattr(fn, "arguments", None)
                            if fn_args:
                                acc.arguments_parts.append(str(fn_args))

            if tool_accumulators:
                ordered = tuple(
                    tool_accumulators[idx].build(idx)
                    for idx in sorted(tool_accumulators)
                )
                yield StreamEvent(kind="tool_calls", tool_calls=ordered)
            yield StreamEvent(kind="done")

        except LLMTimeoutError:
            raise
        except asyncio.TimeoutError as exc:
            raise LLMTimeoutError(
                f"{self.name} ({self.model}) timed out before first token ({self.ttft_timeout_s:.1f}s)"
            ) from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError(f"{self.name} ({self.model}) request timed out: {exc}") from exc
        except (APIConnectionError, APIError) as exc:
            raise LLMBackendError(f"{self.name} ({self.model}) API error: {exc}") from exc
        except Exception as exc:
            if isinstance(exc, LLMBackendError):
                raise
            raise LLMBackendError(f"{self.name} ({self.model}) failed: {exc}") from exc
        finally:
            if stream is not None and hasattr(stream, "close"):
                try:
                    await stream.close()
                except Exception:
                    pass

    async def warm_up(self) -> None:
        """Best-effort warm-up call so local Ollama weights load before the first turn."""
        try:
            await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": "ok"}],
                    max_tokens=1,
                    stream=False,
                ),
                timeout=15.0,
            )
        except Exception:
            pass

    async def close(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            await self._client.close()


def build_backends_from_config(
    cfg: AssistantConfig,
    *,
    require_openrouter: bool = False,
) -> tuple[OpenAICompatBackend, OpenAICompatBackend | None]:
    """Constructs Ollama and OpenRouter backends from config and env vars."""
    ollama_cfg = cfg.llm.ollama
    ollama_extra = {"think": False} if not ollama_cfg.think else None
    ollama_backend = OpenAICompatBackend(
        name="ollama",
        base_url=ollama_cfg.base_url,
        api_key=ollama_cfg.api_key,
        model=ollama_cfg.model,
        ttft_timeout_s=ollama_cfg.ttft_timeout_s,
        total_timeout_s=ollama_cfg.total_timeout_s,
        temperature=ollama_cfg.temperature,
        extra_body=ollama_extra,
    )

    or_cfg = cfg.llm.openrouter
    or_key = get_openrouter_api_key(
        cfg,
        required=require_openrouter or cfg.llm.default_backend == "openrouter",
        load_dotenv_file=False,
    )
    openrouter_backend: OpenAICompatBackend | None = None
    if or_key is not None:
        openrouter_backend = OpenAICompatBackend(
            name="openrouter",
            base_url=or_cfg.base_url,
            api_key=or_key,
            model=or_cfg.model,
            ttft_timeout_s=or_cfg.ttft_timeout_s,
            total_timeout_s=or_cfg.total_timeout_s,
            temperature=or_cfg.temperature,
            default_headers={"X-Title": cfg.app.name},
        )

    return ollama_backend, openrouter_backend


def build_all_backends(
    cfg: AssistantConfig,
    *,
    require_openrouter: bool = False,
    require_gemini: bool = False,
) -> BackendSet:
    """Builds Ollama, OpenRouter, and direct Gemini backends when configured."""
    ollama_backend, openrouter_backend = build_backends_from_config(
        cfg,
        require_openrouter=require_openrouter,
    )

    from llm.gemini_backend import build_gemini_backend

    gemini_backend = build_gemini_backend(cfg, require_gemini=require_gemini)
    return BackendSet(
        ollama=ollama_backend,
        openrouter=openrouter_backend,
        gemini=gemini_backend,
    )
