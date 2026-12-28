"""Global hotkey kill switch (Ctrl+Alt+Shift+K) and voice stop coordinator."""

from __future__ import annotations

import asyncio
import sys
import threading
from typing import Callable


class KillSwitch:
    """Coordinates global hotkey and voice 'stop' cancellation across turns."""

    def __init__(
        self,
        *,
        hotkey: str = "<ctrl>+<alt>+<shift>+k",
        backend: str = "pynput",
        on_trigger: Callable[[str], None] | None = None,
    ) -> None:
        self.hotkey = hotkey
        self.backend = backend
        self._on_trigger = on_trigger
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_cancel_event: asyncio.Event | None = None
        self._listener: object | None = None
        self._started = False

    def bind_turn(self, loop: asyncio.AbstractEventLoop, cancel_event: asyncio.Event) -> None:
        with self._lock:
            self._loop = loop
            self._active_cancel_event = cancel_event

    def clear_turn(self) -> None:
        with self._lock:
            self._active_cancel_event = None

    def trigger(self, reason: str = "hotkey") -> None:
        with self._lock:
            loop = self._loop
            ev = self._active_cancel_event
        if ev is not None and loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(ev.set)
        elif ev is not None:
            ev.set()
        if self._on_trigger is not None:
            try:
                self._on_trigger(reason)
            except Exception:
                pass

    def start(self) -> bool:
        if self._started:
            return True
        if self.backend == "keyboard":
            try:
                import keyboard  # type: ignore[import-not-found]

                combo = self.hotkey.replace("<", "").replace(">", "")
                keyboard.add_hotkey(combo, lambda: self.trigger("hotkey:keyboard"))
                self._listener = keyboard
                self._started = True
                return True
            except Exception as exc:
                print(
                    f"[Warning] 'keyboard' kill switch unavailable (may require admin shell): {exc}",
                    file=sys.stderr,
                )
                return False

        try:
            from pynput import keyboard as pynput_keyboard  # type: ignore[import-not-found]

            hotkeys = pynput_keyboard.GlobalHotKeys(
                {self.hotkey: lambda: self.trigger("hotkey:pynput")}
            )
            hotkeys.daemon = True
            hotkeys.start()
            self._listener = hotkeys
            self._started = True
            return True
        except Exception as exc:
            print(
                f"[Warning] Global hotkey listener disabled ({exc}). Voice 'stop' remains active.",
                file=sys.stderr,
            )
            return False

    def stop(self) -> None:
        if not self._started:
            return
        listener = self._listener
        self._listener = None
        self._started = False
        if listener is None:
            return
        try:
            if hasattr(listener, "stop"):
                listener.stop()  # type: ignore[attr-defined]
            elif hasattr(listener, "unhook_all_hotkeys"):
                listener.unhook_all_hotkeys()  # type: ignore[attr-defined]
        except Exception:
            pass
