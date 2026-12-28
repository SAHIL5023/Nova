"""SQLite store for calendar events, reminders, timers, and notes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class CalendarEvent:
    id: int
    title: str
    starts_at: str
    notes: str
    created_at: str


@dataclass(frozen=True)
class ReminderItem:
    id: int
    title: str
    due_at: str
    completed: bool
    created_at: str


@dataclass(frozen=True)
class TimerItem:
    id: int
    label: str
    fire_at_epoch: float
    duration_s: float
    status: str
    created_at: str


@dataclass(frozen=True)
class NoteEntry:
    id: int
    title: str
    content: str
    updated_at: str


@dataclass(frozen=True)
class ContactEntry:
    id: int
    name: str
    phone: str
    email: str
    whatsapp: str
    notes: str
    updated_at: str


@dataclass(frozen=True)
class MemoryEntry:
    id: int
    key: str
    value: str
    category: str
    updated_at: str


class SQLiteStore:
    """Thread-safe local SQLite store for assistant productivity state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    starts_at TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_at TEXT NOT NULL DEFAULT '',
                    completed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS timers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    fire_at_epoch REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    phone TEXT NOT NULL DEFAULT '',
                    email TEXT NOT NULL DEFAULT '',
                    whatsapp TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Calendar events
    # ------------------------------------------------------------------
    def add_event(self, title: str, starts_at: str, notes: str = "") -> CalendarEvent:
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events (title, starts_at, notes, created_at) VALUES (?, ?, ?, ?)",
                (title.strip(), starts_at.strip(), notes.strip(), now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM events WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        assert row is not None
        return CalendarEvent(
            id=int(row["id"]),
            title=str(row["title"]),
            starts_at=str(row["starts_at"]),
            notes=str(row["notes"]),
            created_at=str(row["created_at"]),
        )

    def list_events(self, query: str = "") -> list[CalendarEvent]:
        q = f"%{query.strip()}%"
        with self._lock:
            if query.strip():
                rows = self._conn.execute(
                    "SELECT * FROM events WHERE title LIKE ? OR starts_at LIKE ? ORDER BY starts_at ASC, id ASC",
                    (q, q),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM events ORDER BY starts_at ASC, id ASC"
                ).fetchall()
        return [
            CalendarEvent(
                id=int(r["id"]),
                title=str(r["title"]),
                starts_at=str(r["starts_at"]),
                notes=str(r["notes"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def find_events(self, identifier: str) -> list[CalendarEvent]:
        ident = identifier.strip()
        with self._lock:
            if ident.isdigit():
                rows = self._conn.execute(
                    "SELECT * FROM events WHERE id = ?", (int(ident),)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM events WHERE title LIKE ? ORDER BY id ASC",
                    (f"%{ident}%",),
                ).fetchall()
        return [
            CalendarEvent(
                id=int(r["id"]),
                title=str(r["title"]),
                starts_at=str(r["starts_at"]),
                notes=str(r["notes"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def delete_event(self, event_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Reminders
    # ------------------------------------------------------------------
    def add_reminder(self, title: str, due_at: str = "") -> ReminderItem:
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reminders (title, due_at, completed, created_at) VALUES (?, ?, 0, ?)",
                (title.strip(), due_at.strip(), now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        assert row is not None
        return ReminderItem(
            id=int(row["id"]),
            title=str(row["title"]),
            due_at=str(row["due_at"]),
            completed=bool(row["completed"]),
            created_at=str(row["created_at"]),
        )

    def list_reminders(self, include_completed: bool = False) -> list[ReminderItem]:
        with self._lock:
            if include_completed:
                rows = self._conn.execute(
                    "SELECT * FROM reminders ORDER BY completed ASC, id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE completed = 0 ORDER BY id ASC"
                ).fetchall()
        return [
            ReminderItem(
                id=int(r["id"]),
                title=str(r["title"]),
                due_at=str(r["due_at"]),
                completed=bool(r["completed"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def find_reminders(self, identifier: str) -> list[ReminderItem]:
        ident = identifier.strip()
        with self._lock:
            if ident.isdigit():
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE id = ?", (int(ident),)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE title LIKE ? ORDER BY id ASC",
                    (f"%{ident}%",),
                ).fetchall()
        return [
            ReminderItem(
                id=int(r["id"]),
                title=str(r["title"]),
                due_at=str(r["due_at"]),
                completed=bool(r["completed"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def complete_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE reminders SET completed = 1 WHERE id = ?", (reminder_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Timers
    # ------------------------------------------------------------------
    def start_timer(self, duration_s: float, label: str = "Timer") -> TimerItem:
        if duration_s <= 0:
            raise ValueError("Timer duration must be positive.")
        now_iso = _utc_now_iso()
        fire_at = time.time() + float(duration_s)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO timers (label, fire_at_epoch, duration_s, status, created_at) VALUES (?, ?, ?, 'active', ?)",
                (label.strip() or "Timer", fire_at, float(duration_s), now_iso),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM timers WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        assert row is not None
        return TimerItem(
            id=int(row["id"]),
            label=str(row["label"]),
            fire_at_epoch=float(row["fire_at_epoch"]),
            duration_s=float(row["duration_s"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
        )

    def list_timers(self, active_only: bool = True) -> list[TimerItem]:
        with self._lock:
            if active_only:
                rows = self._conn.execute(
                    "SELECT * FROM timers WHERE status = 'active' ORDER BY fire_at_epoch ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM timers ORDER BY id DESC LIMIT 20"
                ).fetchall()
        return [
            TimerItem(
                id=int(r["id"]),
                label=str(r["label"]),
                fire_at_epoch=float(r["fire_at_epoch"]),
                duration_s=float(r["duration_s"]),
                status=str(r["status"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def find_timers(self, identifier: str) -> list[TimerItem]:
        ident = identifier.strip()
        with self._lock:
            if ident.isdigit():
                rows = self._conn.execute(
                    "SELECT * FROM timers WHERE id = ? AND status = 'active'", (int(ident),)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM timers WHERE status = 'active' AND label LIKE ? ORDER BY id ASC",
                    (f"%{ident}%",),
                ).fetchall()
        return [
            TimerItem(
                id=int(r["id"]),
                label=str(r["label"]),
                fire_at_epoch=float(r["fire_at_epoch"]),
                duration_s=float(r["duration_s"]),
                status=str(r["status"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def cancel_timer(self, timer_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE timers SET status = 'cancelled' WHERE id = ? AND status = 'active'",
                (timer_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def pop_due_timers(self, now_epoch: float | None = None) -> list[TimerItem]:
        ts = now_epoch if now_epoch is not None else time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM timers WHERE status = 'active' AND fire_at_epoch <= ?",
                (ts,),
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"UPDATE timers SET status = 'fired' WHERE id IN ({placeholders})",
                ids,
            )
            self._conn.commit()
        return [
            TimerItem(
                id=int(r["id"]),
                label=str(r["label"]),
                fire_at_epoch=float(r["fire_at_epoch"]),
                duration_s=float(r["duration_s"]),
                status="fired",
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------------
    def note_exists(self, title: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM notes WHERE title = ?", (title.strip(),)
            ).fetchone()
            return row is not None

    def create_note(self, title: str, content: str) -> NoteEntry:
        clean_title = title.strip()
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO notes (title, content, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(title) DO UPDATE SET content = excluded.content, updated_at = excluded.updated_at
                """,
                (clean_title, content, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM notes WHERE title = ?", (clean_title,)
            ).fetchone()
        assert row is not None
        return NoteEntry(
            id=int(row["id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            updated_at=str(row["updated_at"]),
        )

    def append_note(self, title: str, content: str) -> NoteEntry:
        clean_title = title.strip()
        now = _utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notes WHERE title = ?", (clean_title,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO notes (title, content, updated_at) VALUES (?, ?, ?)",
                    (clean_title, content, now),
                )
            else:
                prev = str(row["content"])
                joined = f"{prev}\n{content}" if prev and content else (prev or content)
                self._conn.execute(
                    "UPDATE notes SET content = ?, updated_at = ? WHERE id = ?",
                    (joined, now, int(row["id"])),
                )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM notes WHERE title = ?", (clean_title,)
            ).fetchone()
        assert updated is not None
        return NoteEntry(
            id=int(updated["id"]),
            title=str(updated["title"]),
            content=str(updated["content"]),
            updated_at=str(updated["updated_at"]),
        )

    def read_note(self, title: str) -> NoteEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notes WHERE title = ?", (title.strip(),)
            ).fetchone()
        if row is None:
            return None
        return NoteEntry(
            id=int(row["id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            updated_at=str(row["updated_at"]),
        )

    def search_notes(self, query: str = "") -> list[NoteEntry]:
        with self._lock:
            if query.strip():
                q = f"%{query.strip()}%"
                rows = self._conn.execute(
                    "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? ORDER BY updated_at DESC",
                    (q, q),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM notes ORDER BY updated_at DESC"
                ).fetchall()
        return [
            NoteEntry(
                id=int(r["id"]),
                title=str(r["title"]),
                content=str(r["content"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_note(self, title: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM notes WHERE title = ?", (title.strip(),))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Contacts
    # ------------------------------------------------------------------
    def _row_to_contact(self, row: sqlite3.Row) -> ContactEntry:
        return ContactEntry(
            id=int(row["id"]),
            name=str(row["name"]),
            phone=str(row["phone"]),
            email=str(row["email"]),
            whatsapp=str(row["whatsapp"]),
            notes=str(row["notes"]),
            updated_at=str(row["updated_at"]),
        )

    def contact_exists(self, name: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM contacts WHERE name = ?", (name.strip(),)
            ).fetchone()
            return row is not None

    def upsert_contact(
        self,
        name: str,
        *,
        phone: str = "",
        email: str = "",
        whatsapp: str = "",
        notes: str = "",
    ) -> ContactEntry:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Contact name must not be empty.")
        now = _utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM contacts WHERE name = ?", (clean_name,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO contacts (name, phone, email, whatsapp, notes, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_name,
                        phone.strip(),
                        email.strip(),
                        whatsapp.strip(),
                        notes.strip(),
                        now,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE contacts
                    SET phone = ?, email = ?, whatsapp = ?, notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        phone.strip() or str(existing["phone"]),
                        email.strip() or str(existing["email"]),
                        whatsapp.strip() or str(existing["whatsapp"]),
                        notes.strip() or str(existing["notes"]),
                        now,
                        int(existing["id"]),
                    ),
                )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM contacts WHERE name = ?", (clean_name,)
            ).fetchone()
        assert row is not None
        return self._row_to_contact(row)

    def find_contacts(self, query: str) -> list[ContactEntry]:
        q = query.strip()
        with self._lock:
            if not q:
                rows = self._conn.execute(
                    "SELECT * FROM contacts ORDER BY name ASC"
                ).fetchall()
            else:
                exact = self._conn.execute(
                    "SELECT * FROM contacts WHERE name = ?", (q,)
                ).fetchall()
                if exact:
                    rows = exact
                else:
                    like = f"%{q}%"
                    rows = self._conn.execute(
                        """
                        SELECT * FROM contacts
                        WHERE name LIKE ? OR phone LIKE ? OR email LIKE ? OR whatsapp LIKE ?
                        ORDER BY name ASC
                        """,
                        (like, like, like, like),
                    ).fetchall()
        return [self._row_to_contact(r) for r in rows]

    def delete_contact(self, name: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM contacts WHERE name = ?", (name.strip(),)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Long-term memories / preferences
    # ------------------------------------------------------------------
    def _row_to_memory(self, row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=int(row["id"]),
            key=str(row["key"]),
            value=str(row["value"]),
            category=str(row["category"]),
            updated_at=str(row["updated_at"]),
        )

    def save_memory(
        self, key: str, value: str, category: str = "general"
    ) -> MemoryEntry:
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("Memory key must not be empty.")
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (key, value, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (clean_key, value.strip(), category.strip() or "general", now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM memories WHERE key = ?", (clean_key,)
            ).fetchone()
        assert row is not None
        return self._row_to_memory(row)

    def get_memory(self, key: str) -> MemoryEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE key = ?", (key.strip(),)
            ).fetchone()
        return self._row_to_memory(row) if row is not None else None

    def search_memories(
        self, query: str = "", category: str = ""
    ) -> list[MemoryEntry]:
        q = query.strip()
        cat = category.strip()
        with self._lock:
            if q and cat:
                like = f"%{q}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE category = ? AND (key LIKE ? OR value LIKE ?)
                    ORDER BY updated_at DESC
                    """,
                    (cat, like, like),
                ).fetchall()
            elif q:
                like = f"%{q}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE key LIKE ? OR value LIKE ? OR category LIKE ?
                    ORDER BY updated_at DESC
                    """,
                    (like, like, like),
                ).fetchall()
            elif cat:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE category = ? ORDER BY updated_at DESC",
                    (cat,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories ORDER BY updated_at DESC"
                ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def delete_memory(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE key = ?", (key.strip(),)
            )
            self._conn.commit()
            return cur.rowcount > 0


class TimerWatcher:
    """Background watcher that fires Windows toast notifications when timers expire."""

    def __init__(
        self,
        *,
        store: SQLiteStore,
        on_toast: Callable[[str, str], None],
        on_timer_fired: Callable[[TimerItem], None] | None = None,
        poll_interval_s: float = 0.5,
    ) -> None:
        self.store = store
        self._on_toast = on_toast
        self._on_timer_fired = on_timer_fired
        self._poll_interval_s = poll_interval_s
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run(), name="nova-timer-watcher")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def check_once(self, now_epoch: float | None = None) -> list[TimerItem]:
        due = self.store.pop_due_timers(now_epoch=now_epoch)
        for timer in due:
            try:
                self._on_toast(
                    f"Timer finished: {timer.label}",
                    f"Your {int(timer.duration_s)}s timer '{timer.label}' is done.",
                )
            except Exception:
                pass
            if self._on_timer_fired is not None:
                try:
                    self._on_timer_fired(timer)
                except Exception:
                    pass
        return due

    async def _run(self) -> None:
        while not self._stop_event.is_set():
            self.check_once()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval_s)
            except asyncio.TimeoutError:
                continue
