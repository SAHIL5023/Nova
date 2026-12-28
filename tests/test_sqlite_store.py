"""Unit tests for SQLite store (calendar, reminders, timers, notes) and TimerWatcher."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

from config import AssistantConfig
from safety.gate import GatedToolExecutor, PermissionGate
from safety.tiers import ConfirmationOutcome, ConfirmationPrompt
from storage.sqlite_store import SQLiteStore, TimerWatcher
from tools.productivity_tools import register_productivity_tools
from tools.registry import ToolRegistry


class _ConfirmStub:
    def __init__(self, outcome: ConfirmationOutcome) -> None:
        self.outcome = outcome
        self.prompts: list[ConfirmationPrompt] = []

    async def request_confirmation(
        self, prompt: ConfirmationPrompt, cancel_event: asyncio.Event
    ) -> ConfirmationOutcome:
        self.prompts.append(prompt)
        return self.outcome


def test_sqlite_crud_and_timer_watcher(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "assistant.db")
    try:
        ev = store.add_event("Standup", "2026-12-09 10:00", "Zoom")
        assert len(store.list_events()) == 1
        assert store.delete_event(ev.id) is True

        rem = store.add_reminder("Buy coffee", "17:00")
        assert len(store.list_reminders()) == 1
        assert store.complete_reminder(rem.id) is True
        assert store.list_reminders(include_completed=False) == []
        assert len(store.list_reminders(include_completed=True)) == 1

        note = store.create_note("Ideas", "Line 1")
        assert note.content == "Line 1"
        note2 = store.append_note("Ideas", "Line 2")
        assert "Line 1\nLine 2" == note2.content
        assert store.delete_note("Ideas") is True

        toasts: list[tuple[str, str]] = []
        timer = store.start_timer(duration_s=0.1, label="Tea")
        watcher = TimerWatcher(
            store=store,
            on_toast=lambda title, msg: toasts.append((title, msg)),
        )
        fired = watcher.check_once(now_epoch=timer.fire_at_epoch + 1.0)
        assert len(fired) == 1
        assert fired[0].label == "Tea"
        assert len(toasts) == 1
        assert "Tea" in toasts[0][0]
        # Second check should not double-fire.
        assert watcher.check_once(now_epoch=timer.fire_at_epoch + 2.0) == []
    finally:
        store.close()


async def test_productivity_tools_ambiguous_delete_and_note_overwrite(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "assistant.db")
    try:
        store.add_reminder("Call Alice")
        store.add_reminder("Call Bob")
        store.create_note("Project", "v1")

        reg = ToolRegistry()
        register_productivity_tools(reg, store)
        confirm = _ConfirmStub("denied")
        executor = GatedToolExecutor(
            registry=reg,
            gate=PermissionGate(confirmation_provider=confirm),
        )

        # Ambiguous delete fails closed BEFORE asking confirmation.
        out_ambig, ok_ambig = await executor.execute_tool_call(
            call_id="1",
            tool_name="delete_reminder",
            arguments_json='{"identifier": "Call"}',
            turn_id="t1",
            utterance="delete call reminder",
            backend_name="ollama",
            model_name="llama3.2:latest",
            cancel_event=asyncio.Event(),
        )
        assert ok_ambig is False
        assert "ambiguous_candidates" in out_ambig
        assert confirm.prompts == []

        # Overwriting an existing note dynamically escalates to DESTRUCTIVE.
        out_ow, ok_ow = await executor.execute_tool_call(
            call_id="2",
            tool_name="create_note",
            arguments_json='{"title": "Project", "content": "v2"}',
            turn_id="t1",
            utterance="overwrite project note",
            backend_name="ollama",
            model_name="llama3.2:latest",
            cancel_event=asyncio.Event(),
        )
        assert ok_ow is False
        assert "Denied" in out_ow
        assert len(confirm.prompts) == 1
        assert store.read_note("Project").content == "v1"  # type: ignore[union-attr]
    finally:
        store.close()
