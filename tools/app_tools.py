"""Application launch and Win32 window management tools."""

from __future__ import annotations

from typing import Any

from adapters.base import DesktopAdapter, WindowInfo
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def _resolve_single_window(
    adapter: DesktopAdapter, query: str
) -> tuple[WindowInfo | None, ToolResult | None]:
    matches = adapter.list_windows(query)
    if not matches:
        return None, ToolResult(
            ok=False, data=None, error=f"No open window matches '{query}'."
        )
    if len(matches) > 1:
        # Check for an exact case-insensitive title or process match before failing closed.
        q = query.strip().lower()
        exact = [
            w
            for w in matches
            if w.title.lower() == q or w.process_name.lower() in {q, f"{q}.exe"}
        ]
        if len(exact) == 1:
            return exact[0], None
        candidates = tuple(
            f"{w.title} ({w.process_name}, hwnd={w.hwnd})" for w in matches[:10]
        )
        return None, ToolResult(
            ok=False,
            data=None,
            error=f"Multiple windows match '{query}'. Ask the user which one they mean.",
            ambiguous_candidates=candidates,
        )
    return matches[0], None


def register_app_tools(registry: ToolRegistry, adapter: DesktopAdapter) -> None:
    def _preflight_launch(args: dict[str, Any]) -> ToolResult | None:
        query = str(args["app_name"]).strip()
        match, candidates = adapter.find_app(query)
        if match is not None:
            return None
        if candidates:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Multiple installed apps match '{query}'.",
                ambiguous_candidates=tuple(c.name for c in candidates[:10]),
            )
        return ToolResult(
            ok=False, data=None, error=f"Application '{query}' not found."
        )

    async def _launch_app(args: dict[str, Any]) -> ToolResult:
        query = str(args["app_name"]).strip()
        match, _ = adapter.find_app(query)
        if match is None:
            return ToolResult(ok=False, data=None, error=f"Application '{query}' not found.")
        pid = adapter.launch_argv(list(match.launch_argv))
        return ToolResult(
            ok=True,
            data={"launched": match.name, "pid": pid, "source": match.source},
        )

    async def _list_windows(args: dict[str, Any]) -> ToolResult:
        query = args.get("query")
        wins = adapter.list_windows(str(query) if query else None)
        return ToolResult(
            ok=True,
            data=[
                {
                    "hwnd": w.hwnd,
                    "title": w.title,
                    "process": w.process_name,
                    "pid": w.pid,
                }
                for w in wins[:30]
            ],
        )

    def _preflight_window(args: dict[str, Any]) -> ToolResult | None:
        _win, err = _resolve_single_window(adapter, str(args["query"]))
        return err

    async def _focus_window(args: dict[str, Any]) -> ToolResult:
        win, err = _resolve_single_window(adapter, str(args["query"]))
        if err is not None or win is None:
            return err or ToolResult(ok=False, data=None, error="Window not found.")
        ok = adapter.focus_window(win.hwnd)
        return ToolResult(
            ok=ok,
            data={"focused": win.title, "process": win.process_name, "hwnd": win.hwnd},
            error=None if ok else f"Could not focus window '{win.title}'.",
        )

    def _describe_close_window(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        win, _ = _resolve_single_window(adapter, str(args["query"]))
        if win is not None:
            return "close window", (f"{win.title} ({win.process_name})",)
        return "close window", (str(args["query"]),)

    async def _close_window(args: dict[str, Any]) -> ToolResult:
        win, err = _resolve_single_window(adapter, str(args["query"]))
        if err is not None or win is None:
            return err or ToolResult(ok=False, data=None, error="Window not found.")
        ok = adapter.close_window(win.hwnd)
        return ToolResult(
            ok=ok,
            data={"closed": win.title, "process": win.process_name, "hwnd": win.hwnd},
            error=None if ok else f"Could not close window '{win.title}'.",
        )

    registry.register(
        ToolSpec(
            name="launch_app",
            description="Launch a Windows application by name using Start Menu/App Paths index.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "app_name": {"type": "string", "description": "App name, e.g. 'Notepad' or 'Calculator'."}
                },
                "required": ["app_name"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            preflight=_preflight_launch,
            handler=_launch_app,
        )
    )
    registry.register(
        ToolSpec(
            name="list_windows",
            description="List currently visible open Windows desktop windows.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional title or process filter."}
                },
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            handler=_list_windows,
        )
    )
    registry.register(
        ToolSpec(
            name="focus_window",
            description="Bring a single open window matching title or process name to the foreground.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Window title or process name."}
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            preflight=_preflight_window,
            handler=_focus_window,
        )
    )
    registry.register(
        ToolSpec(
            name="close_window",
            description="Gracefully close a single open window (DESTRUCTIVE: requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Window title or process name to close."}
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_window,
            describe_action=_describe_close_window,
            handler=_close_window,
        )
    )
