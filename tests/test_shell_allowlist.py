"""Unit tests for PowerShell allowlist validation and safe argv invocation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from config import AssistantConfig, load_config
from safety.gate import GatedToolExecutor, PermissionGate
from safety.tiers import ConfirmationOutcome, ConfirmationPrompt, PermissionTier
from tools.registry import ToolRegistry
from tools.shell_tools import register_shell_tools, validate_shell_invocation


class _FakeAdapter:
    def __init__(self) -> None:
        self.invocations: list[tuple[str, list[str], float]] = []

    def run_powershell(
        self, script_body: str, args: list[str], timeout_s: float
    ) -> tuple[int, str, str]:
        self.invocations.append((script_body, list(args), timeout_s))
        return 0, '{"ok": true}', ""


class _ConfirmStub:
    def __init__(self, outcome: ConfirmationOutcome) -> None:
        self.outcome = outcome
        self.prompts: list[ConfirmationPrompt] = []

    async def request_confirmation(
        self, prompt: ConfirmationPrompt, cancel_event: asyncio.Event
    ) -> ConfirmationOutcome:
        self.prompts.append(prompt)
        return self.outcome


def test_shell_allowlist_accepts_valid_and_rejects_injections() -> None:
    cfg = load_config("config.yaml")

    entry, ordered, err = validate_shell_invocation(cfg, "list_services", {"Name": "Spooler"})
    assert err is None
    assert entry is not None
    assert entry.tier == "READ"
    assert ordered == ["Spooler"]

    # Unknown command rejected
    _, _, err_unknown = validate_shell_invocation(cfg, "Invoke-Expression", {})
    assert err_unknown is not None and "not in the allowlist" in err_unknown

    # Metacharacter / injection patterns rejected
    for bad in ("Spooler; calc.exe", "Spooler | whoami", "Spooler`ncalc", "$(calc)", "a b"):
        _, _, err_bad = validate_shell_invocation(cfg, "list_services", {"Name": bad})
        assert err_bad is not None


async def test_shell_tool_enforces_tier_and_static_script() -> None:
    cfg = load_config("config.yaml")
    adapter = _FakeAdapter()
    reg = ToolRegistry()
    register_shell_tools(reg, adapter, cfg)  # type: ignore[arg-type]

    confirm = _ConfirmStub("denied")
    executor = GatedToolExecutor(
        registry=reg,
        gate=PermissionGate(confirmation_provider=confirm),
    )

    # READ entry runs without confirmation and passes static config script + validated arg.
    _out_read, ok_read = await executor.execute_tool_call(
        call_id="1",
        tool_name="run_allowed_shell",
        arguments_json='{"command_id": "list_services", "args": {"Name": "Spooler"}}',
        turn_id="t1",
        utterance="check spooler service",
        backend_name="ollama",
        model_name="llama3.2:latest",
        cancel_event=asyncio.Event(),
    )
    assert ok_read is True
    assert confirm.prompts == []
    assert len(adapter.invocations) == 1
    assert adapter.invocations[0][0] == cfg.shell.allowlist["list_services"].script
    assert adapter.invocations[0][1] == ["Spooler"]

    # DESTRUCTIVE entry (restart_service) requires confirmation and is denied here.
    out_dest, ok_dest = await executor.execute_tool_call(
        call_id="2",
        tool_name="run_allowed_shell",
        arguments_json='{"command_id": "restart_service", "args": {"Name": "Spooler"}}',
        turn_id="t1",
        utterance="restart spooler",
        backend_name="ollama",
        model_name="llama3.2:latest",
        cancel_event=asyncio.Event(),
    )
    assert ok_dest is False
    assert "Denied" in out_dest
    assert len(confirm.prompts) == 1
    assert confirm.prompts[0].targets == ("Name=Spooler",)
    assert len(adapter.invocations) == 1
