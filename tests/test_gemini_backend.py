"""Unit tests for the direct Google Gemini streaming backend and message mapping."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types

from llm.base import LLMBackendError, LLMTimeoutError
from llm.gemini_backend import GeminiBackend, build_gemini_backend
from config import AssistantConfig, MissingApiKeyError


class _FakeAsyncStream:
    def __init__(
        self,
        chunks: list[Any],
        *,
        fail_exc: Exception | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self._fail_exc = fail_exc
        self.closed = False

    def __aiter__(self) -> _FakeAsyncStream:
        return self

    async def __anext__(self) -> Any:
        if self._fail_exc is not None:
            raise self._fail_exc
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    async def aclose(self) -> None:
        self.closed = True


class _FakeModels:
    def __init__(self, stream: _FakeAsyncStream, *, delay_s: float = 0.0) -> None:
        self.stream = stream
        self.delay_s = delay_s
        self.last_kwargs: dict[str, Any] = {}

    async def generate_content_stream(self, **kwargs: Any) -> _FakeAsyncStream:
        self.last_kwargs = kwargs
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self.stream


def _client(models: _FakeModels) -> Any:
    return SimpleNamespace(aio=SimpleNamespace(models=models))


def _chunk(parts: list[types.Part]) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts)
            )
        ]
    )


def _backend(models: _FakeModels, *, ttft_timeout_s: float = 2.0) -> GeminiBackend:
    return GeminiBackend(
        api_key="fake-key",
        model="gemini-2.5-flash",
        ttft_timeout_s=ttft_timeout_s,
        total_timeout_s=5.0,
        client=_client(models),
    )


async def test_gemini_streams_text_and_tool_calls_with_openai_message_mapping() -> None:
    chunks = [
        _chunk([types.Part(text="Hello ")]),
        _chunk([types.Part(text="there.")]),
        _chunk(
            [
                types.Part(
                    function_call=types.FunctionCall(
                        id="call_1", name="ping", args={"x": 1}
                    )
                )
            ]
        ),
    ]
    models = _FakeModels(_FakeAsyncStream(chunks))
    backend = _backend(models)

    messages = [
        {"role": "system", "content": "You are Nova."},
        {"role": "user", "content": "run ping"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "ping", "arguments": '{"a": true}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Ping a target",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {
                            "type": "number",
                            "minimum": 0,
                            "exclusiveMinimum": 0,
                        }
                    },
                    "required": ["count"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    events = [event async for event in backend.stream_chat(messages, tools=tools)]

    assert [e.text for e in events if e.kind == "text_delta"] == ["Hello ", "there."]
    tool_events = [e for e in events if e.kind == "tool_calls"]
    assert len(tool_events) == 1
    assert tool_events[0].tool_calls[0].id == "call_1"
    assert tool_events[0].tool_calls[0].name == "ping"
    assert tool_events[0].tool_calls[0].arguments_json == '{"x": 1}'
    assert events[-1].kind == "done"
    assert models.stream.closed is True

    kwargs = models.last_kwargs
    assert kwargs["model"] == "gemini-2.5-flash"
    assert kwargs["config"].system_instruction == "You are Nova."
    contents = kwargs["contents"]
    assert contents[0].role == "user"
    assert contents[1].role == "model"
    assert contents[1].parts[0].function_call.name == "ping"
    assert contents[2].role == "user"
    assert contents[2].parts[0].function_response.name == "ping"

    declaration = kwargs["config"].tools[0].function_declarations[0]
    assert declaration.name == "ping"
    # google-genai does not accept exclusiveMinimum, and the Gemini REST API
    # rejects additionalProperties in function declarations.
    assert declaration.parameters.properties["count"].minimum == 0
    assert declaration.parameters.additional_properties is None


async def test_gemini_replays_thought_signature_on_tool_follow_up() -> None:
    signature = b"encrypted-thought-signature"
    chunks = [
        _chunk(
            [
                types.Part(
                    function_call=types.FunctionCall(
                        id="call_sig", name="ping", args={"x": 1}
                    ),
                    thought_signature=signature,
                )
            ]
        )
    ]
    models = _FakeModels(_FakeAsyncStream(chunks))
    backend = _backend(models)

    first = [
        event
        async for event in backend.stream_chat(
            [{"role": "user", "content": "run ping"}]
        )
    ]
    assert [e.kind for e in first] == ["first_token", "tool_calls", "done"]
    assert backend._thought_signatures["call_sig"] == signature

    follow_up = [
        {"role": "user", "content": "run ping"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_sig",
                    "type": "function",
                    "function": {"name": "ping", "arguments": '{"x": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_sig", "content": "ok"},
    ]
    models.stream = _FakeAsyncStream([_chunk([types.Part(text="done")])])
    _events = [event async for event in backend.stream_chat(follow_up)]

    replayed = models.last_kwargs["contents"][1]
    assert replayed.role == "model"
    assert replayed.parts[0].thought_signature == signature


async def test_gemini_ttft_timeout_and_error_wrapping() -> None:
    models = _FakeModels(_FakeAsyncStream([]), delay_s=0.2)
    backend = _backend(models, ttft_timeout_s=0.05)
    with pytest.raises(LLMTimeoutError, match="waiting for first token"):
        async for _ in backend.stream_chat([{"role": "user", "content": "hi"}]):
            pass

    bad_models = _FakeModels(
        _FakeAsyncStream([], fail_exc=RuntimeError("sdk exploded"))
    )
    bad_backend = _backend(bad_models)
    with pytest.raises(LLMBackendError, match="sdk exploded"):
        async for _ in bad_backend.stream_chat([{"role": "user", "content": "hi"}]):
            pass
    assert bad_models.stream.closed is True


def test_build_gemini_backend_key_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AssistantConfig()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert build_gemini_backend(cfg) is None
    with pytest.raises(MissingApiKeyError, match="GEMINI_API_KEY"):
        build_gemini_backend(cfg, require_gemini=True)

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key-123456")
    backend = build_gemini_backend(cfg)
    assert backend is not None
    assert backend.model == cfg.llm.gemini.model


async def test_gemini_falls_back_to_alternate_model_on_503() -> None:
    attempted_models: list[str] = []

    class _FallbackModels:
        async def generate_content_stream(self, **kwargs: Any) -> _FakeAsyncStream:
            model = str(kwargs["model"])
            attempted_models.append(model)
            if model == "gemini-2.5-flash":
                return _FakeAsyncStream(
                    [], fail_exc=RuntimeError("503 UNAVAILABLE high demand")
                )
            return _FakeAsyncStream([_chunk([types.Part(text="Recovered ok.")])])

    backend = GeminiBackend(
        api_key="fake-key",
        model="gemini-2.5-flash",
        ttft_timeout_s=2.0,
        total_timeout_s=5.0,
        fallback_models=("gemini-3.5-flash-lite",),
        client=_client(_FallbackModels()),
    )
    events = [ev async for ev in backend.stream_chat([{"role": "user", "content": "hi"}])]
    assert attempted_models == ["gemini-2.5-flash", "gemini-3.5-flash-lite"]
    assert [e.text for e in events if e.kind == "text_delta"] == ["Recovered ok."]
