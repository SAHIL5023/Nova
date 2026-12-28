"""Abstract interface and data models for OS desktop operations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


class PathAccessError(PermissionError):
    """Raised when a path escapes configured sandbox roots."""


@dataclass(frozen=True)
class AppMatch:
    name: str
    launch_argv: tuple[str, ...]
    source: Literal["known", "app_paths", "start_menu"]


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    process_name: str
    title: str


@dataclass(frozen=True)
class BatteryStatus:
    percent: int | None
    plugged_in: bool
    time_remaining_s: int | None


@dataclass(frozen=True)
class FileSearchHit:
    path: Path
    line_number: int | None = None
    snippet: str | None = None


@dataclass(frozen=True)
class UIElementInfo:
    name: str
    control_type: str
    automation_id: str = ""
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    value: str = ""


class DesktopAdapter(Protocol):
    # --- Apps & Windows ---
    def refresh_app_index(self) -> int: ...
    def find_app(self, query: str) -> tuple[AppMatch | None, list[AppMatch]]: ...
    def launch_argv(self, argv: list[str]) -> int: ...
    def list_windows(self, query: str | None = None) -> list[WindowInfo]: ...
    def focus_window(self, hwnd: int) -> bool: ...
    def close_window(self, hwnd: int) -> bool: ...

    # --- Sandboxed Filesystem ---
    def allowed_roots(self) -> tuple[Path, ...]: ...
    def resolve_sandboxed_path(self, raw_path: str) -> Path: ...
    def path_exists(self, resolved_path: Path) -> bool: ...
    def list_dir(self, resolved_path: Path) -> list[tuple[str, bool]]: ...
    def search_files(
        self, query: str, root: Path | None = None, content_search: bool = False
    ) -> list[FileSearchHit]: ...
    def read_file(self, resolved_path: Path, max_chars: int) -> str: ...
    def write_file(self, resolved_path: Path, content: str, append: bool = False) -> None: ...
    def delete_file(self, resolved_path: Path) -> None: ...
    def open_with_default_app(self, resolved_path: Path) -> None: ...

    # --- System Controls ---
    def get_volume(self) -> tuple[int, bool]: ...
    def set_volume(self, percent: int | None = None, mute: bool | None = None) -> tuple[int, bool]: ...
    def get_brightness(self) -> int: ...
    def set_brightness(self, percent: int) -> int: ...
    def get_battery(self) -> BatteryStatus: ...
    def lock_workstation(self) -> None: ...
    def sleep_workstation(self) -> None: ...
    def set_wifi(self, enabled: bool) -> str: ...
    def set_bluetooth(self, enabled: bool) -> str: ...

    # --- Allowlisted PowerShell ---
    def run_powershell(self, script_body: str, args: list[str], timeout_s: float) -> tuple[int, str, str]: ...

    # --- Clipboard, Notifications & Secrets ---
    def read_clipboard(self) -> str: ...
    def write_clipboard(self, text: str) -> None: ...
    def send_toast(self, title: str, message: str) -> None: ...
    def get_secret(self, service: str, key: str) -> str | None: ...
    def set_secret(self, service: str, key: str, value: str) -> None: ...
    def delete_secret(self, service: str, key: str) -> bool: ...

    # --- UI Automation & Desktop Messaging ---
    def inspect_ui(
        self, window_query: str | None = None, max_elements: int = 40
    ) -> list[UIElementInfo]: ...
    def ui_click(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        window_query: str | None = None,
        x: int | None = None,
        y: int | None = None,
        double_click: bool = False,
    ) -> str: ...
    def ui_type(
        self,
        text: str,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        window_query: str | None = None,
        press_enter: bool = False,
        clear_first: bool = False,
    ) -> str: ...
    def send_hotkey(self, keys: list[str]) -> str: ...
    def whatsapp_send_message(
        self, recipient: str, message: str, *, phone: str = ""
    ) -> str: ...
