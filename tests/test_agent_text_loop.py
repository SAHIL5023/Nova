"""Unit tests for AssistantAgent loop, fallback, loop bounds, and --text CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from agent import AssistantAgent
from assistant import async_main, run_text_loop
from config import AssistantConfig
from llm.base import BackendName, LLMBackendError, LLMTimeoutError, StreamEvent, ToolCallRequest
from llm.router import LLMRouter
from observability import AuditLogger


class _ScriptedBackend:
    def __init__(
        self,
        name: BackendName,
        model: str,
        turns: list[list[StreamEvent] | Exception],
    ) -> None:
        self.name: BackendName = name
        self.model = model
        self.ttft_timeout_s = 3.0
        self._turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(list(messages))
        item = self._turns.pop(0)
        if isinstance(item, Exception):
            raise item
        for ev in item:
            yield ev

    async def close(self) -> None:
        pass


class _DummyToolRunner:
    def __init__(self) -> None:
        self.executed: list[tuple[str, str]] = []

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": "ping", "parameters": {}}}]

    async def execute_tool_call(
        self,
        *,
        call_id: str,
        tool_name: str,
        arguments_json: str,
        turn_id: str,
        utterance: str,
        backend_name: str,
        model_name: str,
        cancel_event: asyncio.Event,
    ) -> tuple[str, bool]:
        self.executed.append((tool_name, arguments_json))
        return json.dumps({"ok": True, "n": len(self.executed)}), True


async def test_agent_falls_back_from_ollama_to_openrouter(tmp_path: Path) -> None:
    cfg = AssistantConfig()
    ollama = _ScriptedBackend(
        "ollama",
        "qwen3:4b",
        [LLMTimeoutError("timed out after 3.0s")],
    )
    openrouter = _ScriptedBackend(
        "openrouter",
        "google/gemini-2.5-flash",
        [[StreamEvent(kind="text_delta", text="Hello from Gemini."), StreamEvent(kind="done")]],
    )
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=openrouter)
    agent = AssistantAgent(
        cfg=cfg,
        router=router,
        audit_logger=AuditLogger(tmp_path / "audit.jsonl"),
    )

    result = await agent.handle_turn("say hello")
    assert result.reply == "Hello from Gemini."
    assert result.backend == "openrouter"
    assert result.metrics.fallback_reason is not None
    assert "3.0s" in result.metrics.fallback_reason


async def test_agent_stops_on_repeated_identical_tool_calls(tmp_path: Path) -> None:
    cfg = AssistantConfig()
    cfg.llm.max_identical_calls = 2
    tc = ToolCallRequest(id="c1", name="ping", arguments_json='{"x": 1}')
    ollama = _ScriptedBackend(
        "ollama",
        "qwen3:4b",
        [
            [StreamEvent(kind="tool_calls", tool_calls=(tc,)), StreamEvent(kind="done")],
            [StreamEvent(kind="tool_calls", tool_calls=(tc,)), StreamEvent(kind="done")],
        ],
    )
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    runner = _DummyToolRunner()
    audit_path = tmp_path / "audit.jsonl"
    agent = AssistantAgent(
        cfg=cfg,
        router=router,
        tool_runner=runner,
        audit_logger=AuditLogger(audit_path),
    )

    result = await agent.handle_turn("loop forever")
    assert "repeated identical tool call" in result.reply
    assert len(runner.executed) == 1
    assert audit_path.is_file()


async def test_agent_fast_routes_volume_and_bluetooth_without_llm() -> None:
    cfg = AssistantConfig()
    ollama = _ScriptedBackend("ollama", "qwen3:4b", [])
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    runner = _DummyToolRunner()
    agent = AssistantAgent(cfg=cfg, router=router, tool_runner=runner)

    result = await agent.handle_turn("volume up")
    assert result.reply == "Volume increased by 10 percent."
    tool_name, args_json = runner.executed[-1]
    assert tool_name == "adjust_volume"
    assert json.loads(args_json)["delta_percent"] == 10
    assert ollama.calls == []

    result = await agent.handle_turn("on the bluetooth")
    assert result.reply == "Bluetooth is now on."
    tool_name, args_json = runner.executed[-1]
    assert tool_name == "set_bluetooth"
    assert json.loads(args_json) == {"enabled": True}
    assert ollama.calls == []


async def test_agent_emits_tool_lifecycle_callbacks() -> None:
    cfg = AssistantConfig()
    tc = ToolCallRequest(id="c1", name="ping", arguments_json='{"x": 1}')
    ollama = _ScriptedBackend(
        "ollama",
        "qwen3:4b",
        [
            [StreamEvent(kind="tool_calls", tool_calls=(tc,)), StreamEvent(kind="done")],
            [StreamEvent(kind="text_delta", text="Done."), StreamEvent(kind="done")],
        ],
    )
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    agent = AssistantAgent(cfg=cfg, router=router, tool_runner=_DummyToolRunner())
    starts: list[tuple[str, str]] = []
    ends: list[tuple[str, bool]] = []

    async def on_start(name: str, args: str) -> None:
        starts.append((name, args))

    async def on_end(name: str, ok: bool) -> None:
        ends.append((name, ok))

    result = await agent.handle_turn(
        "ping",
        on_tool_start=on_start,
        on_tool_end=on_end,
    )
    assert result.reply == "Done."
    assert starts == [("ping", '{"x": 1}')]
    assert ends == [("ping", True)]


async def test_agent_caps_tool_iterations_at_8() -> None:
    cfg = AssistantConfig()
    turns = [
        [
            StreamEvent(
                kind="tool_calls",
                tool_calls=(ToolCallRequest(id=f"c{i}", name="ping", arguments_json=f'{{"step": {i}}}'),),
            ),
            StreamEvent(kind="done"),
        ]
        for i in range(10)
    ]
    ollama = _ScriptedBackend("ollama", "qwen3:4b", turns)
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    runner = _DummyToolRunner()
    agent = AssistantAgent(cfg=cfg, router=router, tool_runner=runner)

    result = await agent.handle_turn("do 10 steps")
    assert "8-step tool iteration limit" in result.reply
    assert len(runner.executed) == 8


async def test_stop_word_sets_cancel_event() -> None:
    cfg = AssistantConfig()
    ollama = _ScriptedBackend("ollama", "qwen3:4b", [])
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    agent = AssistantAgent(cfg=cfg, router=router)
    cancel = asyncio.Event()

    result = await agent.handle_turn("stop", cancel_event=cancel)
    assert cancel.is_set()
    assert result.cancelled is True
    assert result.reply == "Stopped."


async def test_run_text_loop_streams_and_exits(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = AssistantConfig()
    ollama = _ScriptedBackend(
        "ollama",
        "qwen3:4b",
        [[StreamEvent(kind="text_delta", text="Hi there!"), StreamEvent(kind="done")]],
    )
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    agent = AssistantAgent(cfg=cfg, router=router)

    inputs = iter(["hello", "exit"])
    outputs: list[str] = []

    code = await run_text_loop(
        agent,
        dry_run=True,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    captured = capsys.readouterr()
    assert code == 0
    assert any("[DRY-RUN]" in line for line in outputs)
    assert "Nova> Hi there!" in captured.out
    assert any("[Latency]" in line for line in outputs)


async def test_cli_openrouter_without_key_fails_clearly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code = await async_main(["--text", "--backend", "openrouter"])
    captured = capsys.readouterr()
    assert code == 1
    assert "OPENROUTER_API_KEY" in captured.err


async def test_agent_allows_non_consecutive_reinspection_between_actions() -> None:
    cfg = AssistantConfig()
    cfg.llm.max_identical_calls = 2
    tc_inspect = ToolCallRequest(id="c1", name="inspect_screen_ui", arguments_json='{"window_query": "Settings"}')
    tc_click = ToolCallRequest(id="c2", name="ui_click", arguments_json='{"name": "Personalization"}')
    tc_inspect_2 = ToolCallRequest(id="c3", name="inspect_screen_ui", arguments_json='{"window_query": "Settings"}')
    ollama = _ScriptedBackend(
        "ollama",
        "qwen3:4b",
        [
            [StreamEvent(kind="tool_calls", tool_calls=(tc_inspect,)), StreamEvent(kind="done")],
            [StreamEvent(kind="tool_calls", tool_calls=(tc_click,)), StreamEvent(kind="done")],
            [StreamEvent(kind="tool_calls", tool_calls=(tc_inspect_2,)), StreamEvent(kind="done")],
            [StreamEvent(kind="text_delta", text="Opened Personalization."), StreamEvent(kind="done")],
        ],
    )
    router = LLMRouter(default_backend="ollama", ollama=ollama, openrouter=None)
    runner = _DummyToolRunner()
    agent = AssistantAgent(cfg=cfg, router=router, tool_runner=runner)

    result = await agent.handle_turn("open settings and change wallpaper")
    assert result.reply == "Opened Personalization."
    assert [name for name, _ in runner.executed] == [
        "inspect_screen_ui",
        "ui_click",
        "inspect_screen_ui",
    ]
