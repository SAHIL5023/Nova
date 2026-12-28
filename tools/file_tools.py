"""Sandboxed file search, read, write, open, and delete tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adapters.base import DesktopAdapter, PathAccessError
from config import AssistantConfig
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def register_file_tools(
    registry: ToolRegistry, adapter: DesktopAdapter, cfg: AssistantConfig
) -> None:
    def _preflight_path(raw: str) -> tuple[Path | None, ToolResult | None]:
        try:
            resolved = adapter.resolve_sandboxed_path(raw)
            return resolved, None
        except PathAccessError as exc:
            return None, ToolResult(ok=False, data=None, error=str(exc))

    async def _list_files(args: dict[str, Any]) -> ToolResult:
        raw_path = str(args.get("path") or "Documents")
        resolved, err = _preflight_path(raw_path)
        if err is not None or resolved is None:
            return err or ToolResult(ok=False, data=None, error="Invalid path.")
        entries = adapter.list_dir(resolved)
        return ToolResult(
            ok=True,
            data={
                "directory": str(resolved),
                "entries": [
                    {"name": name, "type": "dir" if is_dir else "file"}
                    for name, is_dir in entries[:100]
                ],
            },
        )

    async def _search_files(args: dict[str, Any]) -> ToolResult:
        query = str(args["query"])
        raw_root = str(args.get("path") or "").strip()
        root_path: Path | None = None
        if raw_root:
            root_path, err = _preflight_path(raw_root)
            if err is not None:
                return err
        content_search = bool(args.get("content_search", False))
        hits = adapter.search_files(query, root=root_path, content_search=content_search)
        return ToolResult(
            ok=True,
            data=[
                {
                    "path": str(h.path),
                    "line": h.line_number,
                    "snippet": h.snippet,
                }
                for h in hits
            ],
        )

    async def _read_file(args: dict[str, Any]) -> ToolResult:
        resolved, err = _preflight_path(str(args["path"]))
        if err is not None or resolved is None:
            return err or ToolResult(ok=False, data=None, error="Invalid path.")
        content = adapter.read_file(resolved, max_chars=cfg.paths.max_read_chars)
        return ToolResult(ok=True, data={"path": str(resolved), "content": content})

    async def _open_file(args: dict[str, Any]) -> ToolResult:
        resolved, err = _preflight_path(str(args["path"]))
        if err is not None or resolved is None:
            return err or ToolResult(ok=False, data=None, error="Invalid path.")
        adapter.open_with_default_app(resolved)
        return ToolResult(ok=True, data={"opened": str(resolved)})

    def _preflight_write(args: dict[str, Any]) -> ToolResult | None:
        _resolved, err = _preflight_path(str(args["path"]))
        return err

    def _resolve_write_tier(args: dict[str, Any]) -> PermissionTier:
        if bool(args.get("append", False)):
            return PermissionTier.WRITE
        try:
            resolved = adapter.resolve_sandboxed_path(str(args["path"]))
            if adapter.path_exists(resolved):
                return PermissionTier.DESTRUCTIVE
        except PathAccessError:
            pass
        return PermissionTier.WRITE

    def _describe_write(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        try:
            resolved = str(adapter.resolve_sandboxed_path(str(args["path"])))
        except PathAccessError:
            resolved = str(args["path"])
        return "overwrite existing file", (resolved,)

    async def _write_file(args: dict[str, Any]) -> ToolResult:
        resolved, err = _preflight_path(str(args["path"]))
        if err is not None or resolved is None:
            return err or ToolResult(ok=False, data=None, error="Invalid path.")
        append = bool(args.get("append", False))
        adapter.write_file(resolved, str(args["content"]), append=append)
        return ToolResult(
            ok=True,
            data={"path": str(resolved), "mode": "append" if append else "write"},
        )

    def _preflight_delete(args: dict[str, Any]) -> ToolResult | None:
        resolved, err = _preflight_path(str(args["path"]))
        if err is not None or resolved is None:
            return err
        if not adapter.path_exists(resolved):
            return ToolResult(ok=False, data=None, error=f"File not found: '{resolved}'.")
        return None

    def _describe_delete(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        try:
            resolved = str(adapter.resolve_sandboxed_path(str(args["path"])))
        except PathAccessError:
            resolved = str(args["path"])
        return "delete file", (resolved,)

    async def _delete_file(args: dict[str, Any]) -> ToolResult:
        resolved, err = _preflight_path(str(args["path"]))
        if err is not None or resolved is None:
            return err or ToolResult(ok=False, data=None, error="Invalid path.")
        adapter.delete_file(resolved)
        return ToolResult(ok=True, data={"deleted": str(resolved)})

    registry.register(
        ToolSpec(
            name="list_files",
            description="List files and subdirectories inside an allowed root (Documents, Downloads, Desktop).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory inside Documents, Downloads, or Desktop."}
                },
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            preflight=lambda a: _preflight_path(str(a.get("path") or "Documents"))[1],
            handler=_list_files,
        )
    )
    registry.register(
        ToolSpec(
            name="search_files",
            description="Search filenames or file contents inside allowed sandbox roots.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text or filename substring."},
                    "path": {"type": "string", "description": "Optional root folder inside sandbox."},
                    "content_search": {"type": "boolean", "description": "True to search inside file contents."},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            preflight=lambda a: (
                _preflight_path(str(a["path"]))[1] if str(a.get("path") or "").strip() else None
            ),
            handler=_search_files,
        )
    )
    registry.register(
        ToolSpec(
            name="read_file",
            description="Read UTF-8 text from a file inside allowed sandbox roots.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside Documents, Downloads, or Desktop."}
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            preflight=lambda a: _preflight_path(str(a["path"]))[1],
            handler=_read_file,
        )
    )
    registry.register(
        ToolSpec(
            name="open_file",
            description="Open a file inside allowed sandbox roots with its default Windows application.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside Documents, Downloads, or Desktop."}
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            preflight=lambda a: _preflight_path(str(a["path"]))[1],
            handler=_open_file,
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Create or append to a file inside allowed roots (overwriting an existing file is DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_write_tier,
            describe_action=_describe_write,
            preflight=_preflight_write,
            handler=_write_file,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_file",
            description="Delete a file inside allowed sandbox roots (DESTRUCTIVE: requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_delete,
            describe_action=_describe_delete,
            handler=_delete_file,
        )
    )
