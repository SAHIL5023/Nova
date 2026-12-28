"""Local SQLite tools for calendar events, reminders, timers, and notes."""

from __future__ import annotations

from typing import Any

from safety.tiers import PermissionTier
from storage.sqlite_store import SQLiteStore
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def register_productivity_tools(registry: ToolRegistry, store: SQLiteStore) -> None:
    # ------------------------------------------------------------------
    # Calendar
    # ------------------------------------------------------------------
    async def _add_event(args: dict[str, Any]) -> ToolResult:
        ev = store.add_event(
            title=str(args["title"]),
            starts_at=str(args["starts_at"]),
            notes=str(args.get("notes") or ""),
        )
        return ToolResult(
            ok=True,
            data={"id": ev.id, "title": ev.title, "starts_at": ev.starts_at},
        )

    async def _list_events(args: dict[str, Any]) -> ToolResult:
        events = store.list_events(str(args.get("query") or ""))
        return ToolResult(
            ok=True,
            data=[
                {"id": e.id, "title": e.title, "starts_at": e.starts_at, "notes": e.notes}
                for e in events
            ],
        )

    def _preflight_delete_event(args: dict[str, Any]) -> ToolResult | None:
        ident = str(args["identifier"])
        matches = store.find_events(ident)
        if not matches:
            return ToolResult(ok=False, data=None, error=f"No calendar event matching '{ident}'.")
        if len(matches) > 1:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Multiple calendar events match '{ident}'.",
                ambiguous_candidates=tuple(f"#{e.id}: {e.title} ({e.starts_at})" for e in matches[:10]),
            )
        return None

    def _describe_delete_event(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        matches = store.find_events(str(args["identifier"]))
        if len(matches) == 1:
            e = matches[0]
            return "delete calendar event", (f"#{e.id} {e.title} ({e.starts_at})",)
        return "delete calendar event", (str(args["identifier"]),)

    async def _delete_event(args: dict[str, Any]) -> ToolResult:
        matches = store.find_events(str(args["identifier"]))
        if len(matches) != 1:
            return ToolResult(ok=False, data=None, error="Event not uniquely identified.")
        ok = store.delete_event(matches[0].id)
        return ToolResult(ok=ok, data={"deleted_id": matches[0].id, "title": matches[0].title})

    # ------------------------------------------------------------------
    # Reminders
    # ------------------------------------------------------------------
    async def _add_reminder(args: dict[str, Any]) -> ToolResult:
        item = store.add_reminder(
            title=str(args["title"]),
            due_at=str(args.get("due_at") or ""),
        )
        return ToolResult(
            ok=True,
            data={"id": item.id, "title": item.title, "due_at": item.due_at},
        )

    async def _list_reminders(args: dict[str, Any]) -> ToolResult:
        items = store.list_reminders(include_completed=bool(args.get("include_completed", False)))
        return ToolResult(
            ok=True,
            data=[
                {
                    "id": r.id,
                    "title": r.title,
                    "due_at": r.due_at,
                    "completed": r.completed,
                }
                for r in items
            ],
        )

    def _preflight_reminder(args: dict[str, Any]) -> ToolResult | None:
        ident = str(args["identifier"])
        matches = store.find_reminders(ident)
        if not matches:
            return ToolResult(ok=False, data=None, error=f"No reminder matching '{ident}'.")
        if len(matches) > 1:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Multiple reminders match '{ident}'.",
                ambiguous_candidates=tuple(f"#{r.id}: {r.title}" for r in matches[:10]),
            )
        return None

    async def _complete_reminder(args: dict[str, Any]) -> ToolResult:
        matches = store.find_reminders(str(args["identifier"]))
        if len(matches) != 1:
            return ToolResult(ok=False, data=None, error="Reminder not uniquely identified.")
        ok = store.complete_reminder(matches[0].id)
        return ToolResult(ok=ok, data={"completed_id": matches[0].id, "title": matches[0].title})

    def _describe_delete_reminder(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        matches = store.find_reminders(str(args["identifier"]))
        if len(matches) == 1:
            return "delete reminder", (f"#{matches[0].id} {matches[0].title}",)
        return "delete reminder", (str(args["identifier"]),)

    async def _delete_reminder(args: dict[str, Any]) -> ToolResult:
        matches = store.find_reminders(str(args["identifier"]))
        if len(matches) != 1:
            return ToolResult(ok=False, data=None, error="Reminder not uniquely identified.")
        ok = store.delete_reminder(matches[0].id)
        return ToolResult(ok=ok, data={"deleted_id": matches[0].id, "title": matches[0].title})

    # ------------------------------------------------------------------
    # Timers
    # ------------------------------------------------------------------
    async def _start_timer(args: dict[str, Any]) -> ToolResult:
        seconds = float(args["duration_seconds"])
        if seconds <= 0:
            return ToolResult(ok=False, data=None, error="duration_seconds must be positive.")
        label = str(args.get("label") or "Timer")
        t = store.start_timer(seconds, label=label)
        return ToolResult(
            ok=True,
            data={"id": t.id, "label": t.label, "duration_seconds": t.duration_s},
        )

    async def _list_timers(_args: dict[str, Any]) -> ToolResult:
        items = store.list_timers(active_only=True)
        return ToolResult(
            ok=True,
            data=[
                {"id": t.id, "label": t.label, "duration_seconds": t.duration_s, "status": t.status}
                for t in items
            ],
        )

    def _preflight_cancel_timer(args: dict[str, Any]) -> ToolResult | None:
        ident = str(args["identifier"])
        matches = store.find_timers(ident)
        if not matches:
            return ToolResult(ok=False, data=None, error=f"No active timer matching '{ident}'.")
        if len(matches) > 1:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Multiple active timers match '{ident}'.",
                ambiguous_candidates=tuple(f"#{t.id}: {t.label}" for t in matches[:10]),
            )
        return None

    def _describe_cancel_timer(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        matches = store.find_timers(str(args["identifier"]))
        if len(matches) == 1:
            return "cancel timer", (f"#{matches[0].id} {matches[0].label}",)
        return "cancel timer", (str(args["identifier"]),)

    async def _cancel_timer(args: dict[str, Any]) -> ToolResult:
        matches = store.find_timers(str(args["identifier"]))
        if len(matches) != 1:
            return ToolResult(ok=False, data=None, error="Timer not uniquely identified.")
        ok = store.cancel_timer(matches[0].id)
        return ToolResult(ok=ok, data={"cancelled_id": matches[0].id, "label": matches[0].label})

    # ------------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------------
    async def _create_note(args: dict[str, Any]) -> ToolResult:
        note = store.create_note(str(args["title"]), str(args["content"]))
        return ToolResult(ok=True, data={"id": note.id, "title": note.title})

    async def _append_note(args: dict[str, Any]) -> ToolResult:
        note = store.append_note(str(args["title"]), str(args["content"]))
        return ToolResult(ok=True, data={"id": note.id, "title": note.title})

    async def _read_note(args: dict[str, Any]) -> ToolResult:
        note = store.read_note(str(args["title"]))
        if note is None:
            return ToolResult(ok=False, data=None, error=f"Note '{args['title']}' not found.")
        return ToolResult(
            ok=True,
            data={"id": note.id, "title": note.title, "content": note.content, "updated_at": note.updated_at},
        )

    async def _search_notes(args: dict[str, Any]) -> ToolResult:
        notes = store.search_notes(str(args.get("query") or ""))
        return ToolResult(
            ok=True,
            data=[{"id": n.id, "title": n.title, "updated_at": n.updated_at} for n in notes],
        )

    def _preflight_delete_note(args: dict[str, Any]) -> ToolResult | None:
        title = str(args["title"])
        if not store.note_exists(title):
            return ToolResult(ok=False, data=None, error=f"Note '{title}' not found.")
        return None

    async def _delete_note(args: dict[str, Any]) -> ToolResult:
        title = str(args["title"])
        ok = store.delete_note(title)
        return ToolResult(ok=ok, data={"deleted_title": title})

    # Registration
    registry.register(
        ToolSpec(
            name="add_event",
            description="Add a calendar event to local storage.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "starts_at": {"type": "string", "description": "Date/time string, e.g. '2026-12-09 14:00'."},
                    "notes": {"type": "string"},
                },
                "required": ["title", "starts_at"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_add_event,
        )
    )
    registry.register(
        ToolSpec(
            name="list_events",
            description="List calendar events from local storage.",
            parameters_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            handler=_list_events,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_event",
            description="Delete a calendar event by ID or title (DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {"identifier": {"type": "string"}},
                "required": ["identifier"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_delete_event,
            describe_action=_describe_delete_event,
            handler=_delete_event,
        )
    )
    registry.register(
        ToolSpec(
            name="add_reminder",
            description="Add a reminder to local storage.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "due_at": {"type": "string"},
                },
                "required": ["title"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_add_reminder,
        )
    )
    registry.register(
        ToolSpec(
            name="list_reminders",
            description="List reminders from local storage.",
            parameters_schema={
                "type": "object",
                "properties": {"include_completed": {"type": "boolean"}},
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            handler=_list_reminders,
        )
    )
    registry.register(
        ToolSpec(
            name="complete_reminder",
            description="Mark a single reminder as completed.",
            parameters_schema={
                "type": "object",
                "properties": {"identifier": {"type": "string"}},
                "required": ["identifier"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            preflight=_preflight_reminder,
            handler=_complete_reminder,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_reminder",
            description="Delete a reminder by ID or title (DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {"identifier": {"type": "string"}},
                "required": ["identifier"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_reminder,
            describe_action=_describe_delete_reminder,
            handler=_delete_reminder,
        )
    )
    registry.register(
        ToolSpec(
            name="start_timer",
            description="Start a countdown timer in seconds that sends a Windows toast notification when done.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "duration_seconds": {"type": "number", "exclusiveMinimum": 0},
                    "label": {"type": "string"},
                },
                "required": ["duration_seconds"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_start_timer,
        )
    )
    registry.register(
        ToolSpec(
            name="list_timers",
            description="List active timers.",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.READ,
            handler=_list_timers,
        )
    )
    registry.register(
        ToolSpec(
            name="cancel_timer",
            description="Cancel an active timer by ID or label (DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {"identifier": {"type": "string"}},
                "required": ["identifier"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_cancel_timer,
            describe_action=_describe_cancel_timer,
            handler=_cancel_timer,
        )
    )
    registry.register(
        ToolSpec(
            name="create_note",
            description="Create a note by title (overwriting an existing note is DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["title", "content"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=lambda a: (
                PermissionTier.DESTRUCTIVE if store.note_exists(str(a.get("title") or "")) else PermissionTier.WRITE
            ),
            describe_action=lambda a: ("overwrite existing note", (str(a["title"]),)),
            handler=_create_note,
        )
    )
    registry.register(
        ToolSpec(
            name="append_note",
            description="Append text to a note (creates it if missing).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["title", "content"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_append_note,
        )
    )
    registry.register(
        ToolSpec(
            name="read_note",
            description="Read a note by exact title.",
            parameters_schema={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            handler=_read_note,
        )
    )
    registry.register(
        ToolSpec(
            name="search_notes",
            description="Search notes by keyword or list all notes.",
            parameters_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            handler=_search_notes,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_note",
            description="Delete a note by title (DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_delete_note,
            describe_action=lambda a: ("delete note", (str(a["title"]),)),
            handler=_delete_note,
        )
    )
