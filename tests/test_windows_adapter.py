"""Unit tests for WindowsDesktopAdapter (mocked OS APIs), app ambiguity, and web SSRF guard."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from adapters.base import AppMatch
from adapters.windows import WindowsDesktopAdapter
from config import AssistantConfig
from safety.gate import GatedToolExecutor, PermissionGate
from safety.tiers import ConfirmationOutcome
from tools.app_tools import register_app_tools
from tools.registry import ToolRegistry
from tools.web_tools import _validate_public_http_url, register_web_tools


class _ConfirmStub:
    def __init__(self, outcome: ConfirmationOutcome) -> None:
        self.outcome = outcome
        self.called = 0

    async def request_confirmation(self, prompt: object, cancel_event: asyncio.Event) -> ConfirmationOutcome:
        self.called += 1
        return self.outcome


def test_windows_adapter_launch_powershell_and_file_search_fallback(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    sample = docs / "meeting_notes.txt"
    sample.write_text("Action item: review budget\n", encoding="utf-8")

    with patch.object(WindowsDesktopAdapter, "refresh_app_index", return_value=0):
        adapter = WindowsDesktopAdapter(
            allowed_roots=(docs,),
            ripgrep_bin="nonexistent_rg_binary_for_test",
        )

    # Python search fallback finds filename and content matches.
    name_hits = adapter.search_files("meeting", content_search=False)
    assert len(name_hits) == 1
    assert name_hits[0].path == sample.resolve()

    content_hits = adapter.search_files("budget", content_search=True)
    assert len(content_hits) == 1
    assert content_hits[0].line_number == 1
    assert "budget" in (content_hits[0].snippet or "")

    # run_powershell always uses -NoProfile -NonInteractive argv list without shell=True.
    with patch("adapters.windows.subprocess.run") as mock_run:
        mock_run.return_value = SimpleNamespace(returncode=0, stdout="ok", stderr="")
        code, out, _ = adapter.run_powershell("param([string]$N) Write-Output $N", ["Spooler"], 5.0)
        assert code == 0
        assert out == "ok"
        argv = mock_run.call_args[0][0]
        assert argv[0] == "powershell.exe"
        assert "-NoProfile" in argv
        assert "-NonInteractive" in argv
        assert argv[-1] == "Spooler"

    # lock_workstation & sleep_workstation invoke rundll32 with argv lists.
    with patch("adapters.windows.subprocess.run") as mock_run:
        mock_run.return_value = SimpleNamespace(returncode=0, stdout="", stderr="")
        adapter.lock_workstation()
        assert mock_run.call_args[0][0] == ["rundll32.exe", "user32.dll,LockWorkStation"]
        adapter.sleep_workstation()
        assert mock_run.call_args[0][0] == ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"]


def test_windows_adapter_battery_and_real_powershell_echo(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    with patch.object(WindowsDesktopAdapter, "refresh_app_index", return_value=0):
        adapter = WindowsDesktopAdapter(allowed_roots=(docs,))

    with patch("adapters.windows.psutil.sensors_battery", return_value=SimpleNamespace(percent=82.4, power_plugged=False, secsleft=3600)):
        bat = adapter.get_battery()
        assert bat.percent == 82
        assert bat.plugged_in is False
        assert bat.time_remaining_s == 3600

    # Real PowerShell smoke test (read-only Write-Output)
    code, out, err = adapter.run_powershell("Write-Output 'nova-ps-ok'", [], timeout_s=5.0)
    assert code == 0, err
    assert out == "nova-ps-ok"


def test_find_app_corrects_misheard_names(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    with patch.object(WindowsDesktopAdapter, "refresh_app_index", return_value=0):
        adapter = WindowsDesktopAdapter(allowed_roots=(docs,))

    adapter._app_index["google chrome"] = AppMatch(
        name="Google Chrome",
        launch_argv=(r"C:\Program Files\Google\Chrome\Application\chrome.exe",),
        source="start_menu",
    )
    adapter._app_index["notepad"] = AppMatch(
        name="Notepad", launch_argv=("notepad.exe",), source="known"
    )

    with patch("adapters.windows.shutil.which", return_value=None):
        match, candidates = adapter.find_app("crome")
        assert match is not None
        assert match.name == "Google Chrome"
        assert candidates == [match]

        match, _ = adapter.find_app("notpad")
        assert match is not None
        assert match.name == "Notepad"


async def test_app_tools_fail_closed_on_ambiguous_window(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    with patch.object(WindowsDesktopAdapter, "refresh_app_index", return_value=0):
        adapter = WindowsDesktopAdapter(allowed_roots=(docs,))

    fake_wins = [
        SimpleNamespace(hwnd=101, pid=10, process_name="notepad.exe", title="a.txt - Notepad"),
        SimpleNamespace(hwnd=102, pid=11, process_name="notepad.exe", title="b.txt - Notepad"),
    ]
    reg = ToolRegistry()
    register_app_tools(reg, adapter)
    confirm = _ConfirmStub("confirmed")
    executor = GatedToolExecutor(
        registry=reg,
        gate=PermissionGate(confirmation_provider=confirm),
    )

    with patch.object(adapter, "list_windows", return_value=fake_wins):
        out, ok = await executor.execute_tool_call(
            call_id="1",
            tool_name="close_window",
            arguments_json='{"query": "Notepad"}',
            turn_id="t1",
            utterance="close notepad",
            backend_name="ollama",
            model_name="llama3.2:latest",
            cancel_event=asyncio.Event(),
        )
    assert ok is False
    assert "ambiguous_candidates" in out
    assert confirm.called == 0


async def test_web_fetch_blocks_ssrf_local_targets() -> None:
    assert _validate_public_http_url("http://127.0.0.1:11434/v1") is not None
    assert _validate_public_http_url("http://localhost:8080") is not None
    assert _validate_public_http_url("http://169.254.169.254/latest/meta-data") is not None
    assert _validate_public_http_url("file:///C:/Windows/win.ini") is not None

    cfg = AssistantConfig()
    reg = ToolRegistry()
    register_web_tools(reg, cfg)
    executor = GatedToolExecutor(registry=reg, gate=PermissionGate())

    out, ok = await executor.execute_tool_call(
        call_id="1",
        tool_name="web_fetch",
        arguments_json='{"url": "http://127.0.0.1:8000/secret"}',
        turn_id="t1",
        utterance="fetch localhost",
        backend_name="ollama",
        model_name="llama3.2:latest",
        cancel_event=asyncio.Event(),
    )
    assert ok is False
    assert "Blocked" in out
