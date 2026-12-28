"""Unit tests for contacts/memory, UI automation/WhatsApp, coding workspace, email, browser, and MCP."""

from __future__ import annotations

import asyncio
from email.message import EmailMessage
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator
from unittest.mock import patch

import pytest

from adapters.base import UIElementInfo
from agent import AssistantAgent
from config import AssistantConfig, MCPServerConfig
from llm.base import BackendName, StreamEvent
from llm.gemini_backend import _openai_tools_to_gemini
from llm.router import LLMRouter
from observability import SecretRedactor
from safety.gate import GatedToolExecutor, PermissionGate
from safety.tiers import ConfirmationOutcome, ConfirmationPrompt, PermissionTier
from storage.sqlite_store import SQLiteStore
from tools.browser_tools import _validate_browser_url, register_browser_tools
from tools.catalog import build_tool_registry
from tools.code_tools import register_code_tools, resolve_coding_path
from tools.email_tools import register_email_tools
from tools.mcp_tools import _build_mcp_tool_name, _resolve_mcp_server_tier
from tools.memory_tools import register_memory_tools
from tools.registry import ToolRegistry
from tools.ui_tools import register_ui_tools


class _ConfirmStub:
    def __init__(self, outcome: ConfirmationOutcome) -> None:
        self.outcome = outcome
        self.prompts: list[ConfirmationPrompt] = []

    async def request_confirmation(
        self, prompt: ConfirmationPrompt, cancel_event: asyncio.Event
    ) -> ConfirmationOutcome:
        self.prompts.append(prompt)
        return self.outcome


class _FakeUIAdapter:
    def __init__(self) -> None:
        self.secrets: dict[tuple[str, str], str] = {}
        self.whatsapp_calls: list[tuple[str, str, str]] = []
        self.clicks: list[dict[str, Any]] = []
        self.types: list[dict[str, Any]] = []
        self.hotkeys: list[list[str]] = []

    def inspect_ui(self, window_query: str | None = None, max_elements: int = 40) -> list[UIElementInfo]:
        return [
            UIElementInfo(name="Search", control_type="EditControl", automation_id="search_box"),
            UIElementInfo(name="Send", control_type="ButtonControl", automation_id="send_btn"),
        ]

    def ui_click(self, **kwargs: Any) -> str:
        self.clicks.append(kwargs)
        return f"Clicked {kwargs.get('name') or kwargs.get('x')}"

    def ui_type(self, text: str, **kwargs: Any) -> str:
        self.types.append({"text": text, **kwargs})
        return f"Typed {len(text)} chars"

    def send_hotkey(self, keys: list[str]) -> str:
        self.hotkeys.append(keys)
        return "+".join(keys)

    def whatsapp_send_message(self, recipient: str, message: str, *, phone: str = "") -> str:
        self.whatsapp_calls.append((recipient, message, phone))
        return f"Sent to {recipient}"

    def get_secret(self, service: str, key: str) -> str | None:
        return self.secrets.get((service, key))

    def set_secret(self, service: str, key: str, value: str) -> None:
        self.secrets[(service, key)] = value


async def test_contacts_memory_and_agent_context_injection(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "db.sqlite")
    try:
        reg = ToolRegistry()
        register_memory_tools(reg, store)
        confirm = _ConfirmStub("denied")
        executor = GatedToolExecutor(registry=reg, gate=PermissionGate(confirmation_provider=confirm))

        # Save two contacts and verify ambiguous delete fails closed.
        await executor.execute_tool_call(
            call_id="1",
            tool_name="save_contact",
            arguments_json='{"name": "ABC Sharma", "phone": "+919876543210", "email": "abc@example.com"}',
            turn_id="t1",
            utterance="save contact",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        await executor.execute_tool_call(
            call_id="2",
            tool_name="save_contact",
            arguments_json='{"name": "ABC Verma", "whatsapp": "ABC Verma"}',
            turn_id="t1",
            utterance="save contact 2",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        out_del, ok_del = await executor.execute_tool_call(
            call_id="3",
            tool_name="delete_contact",
            arguments_json='{"name": "ABC"}',
            turn_id="t1",
            utterance="delete abc",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        assert ok_del is False
        assert "ambiguous_candidates" in out_del
        assert confirm.prompts == []

        # Save memory and verify AssistantAgent includes it in system prompt.
        await executor.execute_tool_call(
            call_id="4",
            tool_name="save_memory",
            arguments_json='{"key": "repo_dir", "value": "C:/projects/myapp", "category": "coding"}',
            turn_id="t1",
            utterance="remember my repo",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )

        captured_msgs: list[list[dict[str, Any]]] = []

        class _Backend:
            name: BackendName = "ollama"
            model = "test"
            ttft_timeout_s = 3.0

            async def stream_chat(self, messages: list[dict[str, Any]], tools: Any = None) -> AsyncIterator[StreamEvent]:
                captured_msgs.append(messages)
                yield StreamEvent(kind="text_delta", text="Got it.")
                yield StreamEvent(kind="done")

            async def close(self) -> None:
                pass

        cfg = AssistantConfig()
        agent = AssistantAgent(
            cfg=cfg,
            router=LLMRouter(default_backend="ollama", ollama=_Backend(), openrouter=None),
            store=store,
        )
        res = await agent.handle_turn("where is my repo?")
        assert res.reply == "Got it."
        assert "C:/projects/myapp" in captured_msgs[0][0]["content"]
    finally:
        store.close()


async def test_ui_automation_and_whatsapp_confirmation_tiers(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "db.sqlite")
    try:
        store.upsert_contact("Alice", phone="+15551234567", whatsapp="Alice")
        adapter = _FakeUIAdapter()
        reg = ToolRegistry()
        register_ui_tools(reg, adapter, store=store)  # type: ignore[arg-type]

        # Denied confirmation blocks send_whatsapp_message, destructive Send click, and alt+f4.
        deny_stub = _ConfirmStub("denied")
        deny_exec = GatedToolExecutor(registry=reg, gate=PermissionGate(confirmation_provider=deny_stub))

        out_wa_deny, ok_wa_deny = await deny_exec.execute_tool_call(
            call_id="1",
            tool_name="send_whatsapp_message",
            arguments_json='{"recipient": "Alice", "message": "Hello there"}',
            turn_id="t1",
            utterance="send whatsapp to Alice",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        assert ok_wa_deny is False
        assert "Denied" in out_wa_deny
        assert adapter.whatsapp_calls == []
        assert len(deny_stub.prompts) == 1

        _out_click_deny, ok_click_deny = await deny_exec.execute_tool_call(
            call_id="2",
            tool_name="ui_click",
            arguments_json='{"name": "Send"}',
            turn_id="t1",
            utterance="click send",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        assert ok_click_deny is False
        assert adapter.clicks == []

        # Confirmed sends WhatsApp using resolved contact phone.
        allow_stub = _ConfirmStub("confirmed")
        allow_exec = GatedToolExecutor(registry=reg, gate=PermissionGate(confirmation_provider=allow_stub))
        _out_wa_ok, ok_wa_ok = await allow_exec.execute_tool_call(
            call_id="3",
            tool_name="send_whatsapp_message",
            arguments_json='{"recipient": "Alice", "message": "On my way"}',
            turn_id="t2",
            utterance="send whatsapp to Alice",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        assert ok_wa_ok is True
        assert adapter.whatsapp_calls == [("Alice", "On my way", "+15551234567")]
    finally:
        store.close()


async def test_coding_workspace_tools_and_sandboxing(tmp_path: Path) -> None:
    proj = tmp_path / "projects"
    proj.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")

    cfg = AssistantConfig()
    cfg.coding.workspace_roots = [str(proj)]

    with pytest.raises(PermissionError):
        resolve_coding_path(cfg, str(outside))

    reg = ToolRegistry()
    register_code_tools(reg, cfg)
    confirm = _ConfirmStub("denied")
    executor = GatedToolExecutor(registry=reg, gate=PermissionGate(confirmation_provider=confirm))

    # Create new file (WRITE -> auto approved).
    _out_c, ok_c = await executor.execute_tool_call(
        call_id="1",
        tool_name="create_code_file",
        arguments_json=json.dumps({"path": "app.py", "content": "def greet():\n    return 'hi'\n"}),
        turn_id="t1",
        utterance="create app.py",
        backend_name="gemini",
        model_name="gemini-2.5-flash",
        cancel_event=asyncio.Event(),
    )
    assert ok_c is True

    # Edit file surgically.
    _out_e, ok_e = await executor.execute_tool_call(
        call_id="2",
        tool_name="edit_code_file",
        arguments_json=json.dumps({"path": "app.py", "old_text": "return 'hi'", "new_text": "return 'hello'"}),
        turn_id="t1",
        utterance="update greet",
        backend_name="gemini",
        model_name="gemini-2.5-flash",
        cancel_event=asyncio.Event(),
    )
    assert ok_e is True
    assert "return 'hello'" in (proj / "app.py").read_text(encoding="utf-8")

    # Search code finds updated line.
    out_s, ok_s = await executor.execute_tool_call(
        call_id="3",
        tool_name="search_code",
        arguments_json=json.dumps({"pattern": "hello", "directory": str(proj)}),
        turn_id="t1",
        utterance="search hello",
        backend_name="gemini",
        model_name="gemini-2.5-flash",
        cancel_event=asyncio.Event(),
    )
    assert ok_s is True
    assert "app.py" in out_s

    # Overwriting existing code file dynamically escalates to DESTRUCTIVE.
    out_ow, ok_ow = await executor.execute_tool_call(
        call_id="4",
        tool_name="create_code_file",
        arguments_json=json.dumps({"path": "app.py", "content": "x = 1\n"}),
        turn_id="t1",
        utterance="overwrite app.py",
        backend_name="gemini",
        model_name="gemini-2.5-flash",
        cancel_event=asyncio.Event(),
    )
    assert ok_ow is False
    assert "Denied" in out_ow

    # Shell metacharacters are rejected preflight; git push escalates to DESTRUCTIVE.
    out_meta, ok_meta = await executor.execute_tool_call(
        call_id="5",
        tool_name="run_dev_command",
        arguments_json=json.dumps({"command": "git status && del app.py", "cwd": str(proj)}),
        turn_id="t1",
        utterance="bad cmd",
        backend_name="gemini",
        model_name="gemini-2.5-flash",
        cancel_event=asyncio.Event(),
    )
    assert ok_meta is False
    assert "metacharacters" in out_meta

    out_push, ok_push = await executor.execute_tool_call(
        call_id="6",
        tool_name="run_dev_command",
        arguments_json=json.dumps({"command": "git push origin main", "cwd": str(proj)}),
        turn_id="t1",
        utterance="push code",
        backend_name="gemini",
        model_name="gemini-2.5-flash",
        cancel_event=asyncio.Event(),
    )
    assert ok_push is False
    assert "Denied" in out_push


async def test_email_tools_configure_read_and_confirmed_send(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "db.sqlite")
    try:
        store.upsert_contact("Boss", email="boss@example.com")
        cfg = AssistantConfig()
        adapter = _FakeUIAdapter()
        redactor = SecretRedactor()
        reg = ToolRegistry()
        register_email_tools(reg, cfg, adapter, store=store, redactor=redactor)  # type: ignore[arg-type]

        confirm = _ConfirmStub("confirmed")
        executor = GatedToolExecutor(registry=reg, gate=PermissionGate(confirmation_provider=confirm))

        _out_cfg, ok_cfg = await executor.execute_tool_call(
            call_id="1",
            tool_name="configure_email_account",
            arguments_json='{"address": "me@example.com", "password": "super-secret-app-pw"}',
            turn_id="t1",
            utterance="setup email",
            backend_name="gemini",
            model_name="gemini-2.5-flash",
            cancel_event=asyncio.Event(),
        )
        assert ok_cfg is True
        assert "[REDACTED]" in redactor.scrub_text("pw=super-secret-app-pw")

        sample_msg = EmailMessage()
        sample_msg["From"] = "boss@example.com"
        sample_msg["To"] = "me@example.com"
        sample_msg["Subject"] = "Status Update"
        sample_msg.set_content("Please share today's progress.")

        class _FakeIMAP:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                pass

            def __enter__(self) -> "_FakeIMAP":
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def login(self, *_a: Any) -> tuple[str, list[bytes]]:
                return "OK", []

            def select(self, *_a: Any, **_kw: Any) -> tuple[str, list[bytes]]:
                return "OK", [b"1"]

            def uid(self, cmd: str, *args: Any) -> tuple[str, list[Any]]:
                if cmd == "search":
                    return "OK", [b"42"]
                return "OK", [(b"42 (RFC822)", sample_msg.as_bytes())]

        sent_messages: list[EmailMessage] = []

        class _FakeSMTP:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                pass

            def __enter__(self) -> "_FakeSMTP":
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def login(self, *_a: Any) -> None:
                pass

            def send_message(self, msg: EmailMessage) -> None:
                sent_messages.append(msg)

        with (
            patch("tools.email_tools.imaplib.IMAP4_SSL", _FakeIMAP),
            patch("tools.email_tools.smtplib.SMTP_SSL", _FakeSMTP),
        ):
            out_list, ok_list = await executor.execute_tool_call(
                call_id="2",
                tool_name="list_emails",
                arguments_json='{"limit": 5}',
                turn_id="t1",
                utterance="check emails",
                backend_name="gemini",
                model_name="gemini-2.5-flash",
                cancel_event=asyncio.Event(),
            )
            assert ok_list is True
            assert "Status Update" in out_list

            out_send, ok_send = await executor.execute_tool_call(
                call_id="3",
                tool_name="send_email",
                arguments_json='{"to": "Boss", "subject": "Re: Status", "body": "All tests pass."}',
                turn_id="t1",
                utterance="reply to boss",
                backend_name="gemini",
                model_name="gemini-2.5-flash",
                cancel_event=asyncio.Event(),
            )
            assert ok_send is True
            assert len(confirm.prompts) == 1
            assert sent_messages[0]["To"] == "boss@example.com"
            assert "sent" in out_send
    finally:
        store.close()


def test_browser_mcp_and_full_gemini_schema_compatibility(tmp_path: Path) -> None:
    assert _validate_browser_url("github.com") == "https://github.com"
    with pytest.raises(ValueError):
        _validate_browser_url("file:///C:/Windows/System32")

    cfg = AssistantConfig()
    reg = ToolRegistry()
    mgr = register_browser_tools(reg, cfg)
    assert mgr is not None
    assert reg.get("browser_click").resolve_tier({"target": "Pay Now"}) == PermissionTier.DESTRUCTIVE  # type: ignore[union-attr]
    assert reg.get("browser_type").resolve_tier({"target": "Search", "text": "x", "press_enter": True}) == PermissionTier.DESTRUCTIVE  # type: ignore[union-attr]

    srv = MCPServerConfig(command="npx", args=["-y", "server"], default_tier="READ", destructive_tools=["delete_issue"])
    assert _build_mcp_tool_name("GitHub-Server", "listIssues") == "mcp_github_server_listissues"
    assert _resolve_mcp_server_tier(srv, "list_issues") == PermissionTier.READ
    assert _resolve_mcp_server_tier(srv, "delete_issue") == PermissionTier.DESTRUCTIVE

    store = SQLiteStore(tmp_path / "full.db")
    try:
        full_reg = build_tool_registry(cfg=cfg, adapter=_FakeUIAdapter(), store=store)  # type: ignore[arg-type]
        gemini_tools = _openai_tools_to_gemini(full_reg.openai_schemas())
        assert gemini_tools
        decls = gemini_tools[0].function_declarations
        assert decls is not None
        names = {d.name for d in decls}
        assert {"send_whatsapp_message", "edit_code_file", "run_dev_command", "send_email", "browser_open", "save_contact", "save_memory"}.issubset(names)
    finally:
        store.close()
