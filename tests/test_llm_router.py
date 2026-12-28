"""Unit tests for OpenAI-compatible streaming client and LLM router fallback."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from config import AssistantConfig, MissingApiKeyError
from llm.base import LLMBackendError, LLMTimeoutError
from llm.openai_compat import OpenAICompatBackend
from llm.router import LLMRouter


def _make_chunk(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class _FakeAsyncStream:
    def __init__(self, items: list[Any], *, delay_first_s: float = 0.0, fail_exc: Exception | None = None):
        self._items = list(items)
        self._delay_first_s = delay_first_s
        self._fail_exc = fail_exc
        self._index = 0
        self.closed = False

    def __aiter__(self) -> _FakeAsyncStream:
        return self

    async def __anext__(self) -> Any:
        if self._index == 0 and self._delay_first_s > 0:
            await asyncio.sleep(self._delay_first_s)
        if self._fail_exc is not None:
            raise self._fail_exc
        if self._index >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._index]
        self._index += 1
        return item

    async def close(self) -> None:
        self.closed = True


class _FakeCompletions:
    def __init__(self, stream: _FakeAsyncStream) -> None:
        self._stream = stream
        self.last_kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> _FakeAsyncStream:
        self.last_kwargs = kwargs
        return self._stream


def _fake_client(stream: _FakeAsyncStream) -> tuple[Any, _FakeCompletions]:
    completions = _FakeCompletions(stream)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


async def test_stream_text_and_tool_call_deltas() -> None:
    tc1_part1 = SimpleNamespace(
        index=0,
        id="call_1",
        function=SimpleNamespace(name="get_bat", arguments='{"detail":'),
    )
    tc1_part2 = SimpleNamespace(
        index=0,
        id=None,
        function=SimpleNamespace(name="tery", arguments=" true}"),
    )
    stream = _FakeAsyncStream(
        [
            _make_chunk(content=None),
            _make_chunk(content="Checking "),
            _make_chunk(content="now."),
            _make_chunk(tool_calls=[tc1_part1]),
            _make_chunk(tool_calls=[tc1_part2]),
        ]
    )
    client, completions = _fake_client(stream)
    backend = OpenAICompatBackend(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="qwen3:4b",
        ttft_timeout_s=2.0,
        extra_body={"think": False},
        client=client,
    )

    events = [ev async for ev in backend.stream_chat([{"role": "user", "content": "battery"}], tools=[{"type": "function"}])]

    assert [e.text for e in events if e.kind == "text_delta"] == ["Checking ", "now."]
    tc_events = [e for e in events if e.kind == "tool_calls"]
    assert len(tc_events) == 1
    assert tc_events[0].tool_calls[0].id == "call_1"
    assert tc_events[0].tool_calls[0].name == "get_battery"
    assert tc_events[0].tool_calls[0].arguments_json == '{"detail": true}'
    assert events[-1].kind == "done"
    assert completions.last_kwargs["extra_body"] == {"think": False}
    assert stream.closed is True


async def test_ttft_timeout_raises_llm_timeout_error() -> None:
    stream = _FakeAsyncStream([_make_chunk(content="late")], delay_first_s=0.3)
    client, _ = _fake_client(stream)
    backend = OpenAICompatBackend(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="qwen3:4b",
        ttft_timeout_s=0.05,
        client=client,
    )

    with pytest.raises(LLMTimeoutError, match="timed out waiting for first token"):
        async for _ in backend.stream_chat([{"role": "user", "content": "hi"}]):
            pass
    assert stream.closed is True


async def test_backend_error_wraps_runtime_failures() -> None:
    stream = _FakeAsyncStream([], fail_exc=ConnectionError("refused"))
    client, _ = _fake_client(stream)
    backend = OpenAICompatBackend(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="qwen3:4b",
        ttft_timeout_s=1.0,
        client=client,
    )
    with pytest.raises(LLMBackendError, match="refused"):
        async for _ in backend.stream_chat([{"role": "user", "content": "hi"}]):
            pass


def _dummy_backend(name: str, model: str) -> Any:
    return SimpleNamespace(name=name, model=model, ttft_timeout_s=3.0)


def test_router_explicit_switching_and_fallback() -> None:
    ollama = _dummy_backend("ollama", "qwen3:4b")
    openrouter = _dummy_backend("openrouter", "google/gemini-2.5-flash")
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=openrouter)

    sel1 = router.select_for_utterance("check battery")
    assert sel1.backend_name == "ollama"
    assert sel1.utterance == "check battery"

    sel2 = router.select_for_utterance("use gemini")
    assert sel2.backend_name == "openrouter"
    assert sel2.switch_only_message == "Switched to OpenRouter (google/gemini-2.5-flash)."
    assert router.active_backend == "openrouter"

    sel3 = router.select_for_utterance("what is the time")
    assert sel3.backend_name == "openrouter"

    sel4 = router.select_for_utterance("use local to open notepad")
    assert sel4.backend_name == "ollama"
    assert sel4.utterance == "open notepad"
    assert router.active_backend == "ollama"

    assert router.get_fallback("ollama") is openrouter
    assert router.get_fallback("openrouter") is None


def test_router_prefers_direct_gemini_and_chains_fallbacks() -> None:
    ollama = _dummy_backend("ollama", "qwen3:4b")
    openrouter = _dummy_backend("openrouter", "google/gemini-2.5-flash")
    gemini = _dummy_backend("gemini", "gemini-2.5-flash")
    router = LLMRouter(
        default_backend="ollama",
        ollama=ollama,
        openrouter=openrouter,
        gemini=gemini,
    )

    sel = router.select_for_utterance("use gemini")
    assert sel.backend_name == "gemini"
    assert sel.switch_only_message == "Switched to Gemini (gemini-2.5-flash)."
    assert router.active_backend == "gemini"

    sel2 = router.select_for_utterance("use gemini to check battery")
    assert sel2.backend_name == "gemini"
    assert sel2.utterance == "check battery"

    assert router.get_fallback("ollama") is gemini
    assert router.get_fallback("gemini") is openrouter
    assert router.get_fallback("openrouter") is gemini
    assert router.get_fallback("ollama", exclude={"gemini"}) is openrouter


def test_router_use_gemini_falls_back_to_openrouter_without_direct_key() -> None:
    ollama = _dummy_backend("ollama", "qwen3:4b")
    openrouter = _dummy_backend("openrouter", "google/gemini-2.5-flash")
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=openrouter)
    sel = router.select_for_utterance("use gemini")
    assert sel.backend_name == "openrouter"


def test_router_missing_openrouter_key_returns_clear_error() -> None:
    ollama = _dummy_backend("ollama", "qwen3:4b")
    cfg = AssistantConfig()
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None, cfg=cfg)

    sel = router.select_for_utterance("use gemini")
    assert sel.backend is None
    assert sel.error_message is not None
    assert "OPENROUTER_API_KEY" in sel.error_message
    assert router.get_fallback("ollama") is None
