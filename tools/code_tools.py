"""Developer workspace tools: surgical code editing, search, and scoped dev commands."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any

from adapters.base import PathAccessError
from config import AssistantConfig, expand_path
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec

_FORBIDDEN_DEV_METACHARS = re.compile(r"[;&|`$><\r\n\x00]")
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"})


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _has_reparse_ancestor(path: Path, root: Path) -> bool:
    try:
        from adapters.windows import _is_reparse_or_junction  # type: ignore[import-not-found]
    except Exception:
        return False
    cur = path
    while True:
        if cur.exists() and (cur.is_symlink() or _is_reparse_or_junction(cur)):
            return True
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    return False


def resolve_coding_path(cfg: AssistantConfig, raw_path: str) -> Path:
    """Resolves a path strictly inside configured coding workspace roots."""
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned:
        raise PathAccessError("Invalid or empty coding path.")

    roots = cfg.resolved_coding_roots()
    if not roots:
        raise PathAccessError("No coding workspace roots are configured.")

    expanded = os.path.expandvars(cleaned)
    raw_obj = Path(expanded).expanduser()

    candidates: list[Path] = []
    if raw_obj.is_absolute():
        candidates.append(raw_obj)
    else:
        for root in roots:
            candidates.append(root / raw_obj)

    # First prefer existing paths inside any root.
    for cand in candidates:
        resolved = cand.resolve(strict=False)
        for root in roots:
            if _is_within_root(resolved, root):
                if _has_reparse_ancestor(cand, root):
                    raise PathAccessError(f"Symlink/junction escape blocked: {raw_path}")
                if resolved.exists():
                    return resolved

    # Otherwise allow creating inside the first matching root.
    for cand in candidates:
        resolved = cand.resolve(strict=False)
        for root in roots:
            if _is_within_root(resolved, root):
                if _has_reparse_ancestor(cand, root):
                    raise PathAccessError(f"Symlink/junction escape blocked: {raw_path}")
                return resolved

    allowed_str = ", ".join(str(r) for r in roots)
    raise PathAccessError(
        f"Path '{raw_path}' is outside allowed coding workspace roots ({allowed_str})."
    )


def _parse_dev_command(
    cfg: AssistantConfig, command: str
) -> tuple[list[str], bool, str | None]:
    raw = str(command or "").strip()
    if not raw:
        return [], False, "Command cannot be empty."
    if _FORBIDDEN_DEV_METACHARS.search(raw):
        return [], False, "Shell chaining/redirection metacharacters are not allowed in dev commands."
    try:
        argv = shlex.split(raw, posix=(os.name != "nt"))
    except ValueError as exc:
        return [], False, f"Could not parse command: {exc}"
    if not argv:
        return [], False, "Command cannot be empty."

    # Strip wrapping quotes on Windows shlex tokens.
    argv = [tok.strip('"') for tok in argv if tok.strip('"')]
    if not argv:
        return [], False, "Command cannot be empty."

    exe_stem = Path(argv[0]).stem.lower()
    allowed = {c.strip().lower() for c in cfg.coding.allowed_commands}
    if exe_stem not in allowed:
        return (
            [],
            False,
            f"Executable '{exe_stem}' is not in coding.allowed_commands ({', '.join(sorted(allowed))}).",
        )

    destructive_tokens = {t.strip().lower() for t in cfg.coding.destructive_subcommands}
    is_destructive = any(tok.lower() in destructive_tokens for tok in argv[1:])
    if exe_stem == "python" and any(tok in {"-c", "-m"} and i + 1 < len(argv) and argv[i + 1] == "pip" for i, tok in enumerate(argv)):
        if any(tok.lower() in destructive_tokens for tok in argv[1:]):
            is_destructive = True
    if exe_stem == "python" and "-c" in argv[1:]:
        is_destructive = True

    return argv, is_destructive, None


def register_code_tools(registry: ToolRegistry, cfg: AssistantConfig) -> None:
    if not cfg.coding.enabled:
        return

    async def _read_code_file(args: dict[str, Any]) -> ToolResult:
        try:
            target = resolve_coding_path(cfg, str(args["path"]))
        except PathAccessError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))
        if not target.is_file():
            return ToolResult(ok=False, data=None, error=f"File not found: {target}")

        start_line = max(1, int(args.get("start_line") or 1))
        end_line = int(args.get("end_line") or (start_line + 249))
        if end_line < start_line:
            end_line = start_line

        def _read() -> dict[str, Any]:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            total = len(lines)
            slice_lines = lines[start_line - 1 : end_line]
            numbered = "\n".join(
                f"{start_line + idx}: {line}" for idx, line in enumerate(slice_lines)
            )
            if len(numbered) > cfg.paths.max_read_chars:
                numbered = numbered[: cfg.paths.max_read_chars] + "\n...[truncated]"
            return {
                "path": str(target),
                "total_lines": total,
                "start_line": start_line,
                "end_line": min(end_line, total),
                "content": numbered,
            }

        data = await asyncio.to_thread(_read)
        return ToolResult(ok=True, data=data)

    registry.register(
        ToolSpec(
            name="read_code_file",
            description="Reads a source code file with line numbers inside coding workspace roots.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
            base_tier=PermissionTier.READ,
            handler=_read_code_file,
        )
    )

    def _preflight_edit(args: dict[str, Any]) -> ToolResult | None:
        try:
            target = resolve_coding_path(cfg, str(args.get("path") or ""))
        except PathAccessError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))
        if not target.is_file():
            return ToolResult(ok=False, data=None, error=f"File does not exist: {target}")
        if target.stat().st_size > cfg.coding.max_edit_bytes:
            return ToolResult(ok=False, data=None, error=f"File exceeds max_edit_bytes ({cfg.coding.max_edit_bytes}).")
        return None

    async def _edit_code_file(args: dict[str, Any]) -> ToolResult:
        try:
            target = resolve_coding_path(cfg, str(args["path"]))
        except PathAccessError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        replace_all = bool(args.get("replace_all", False))
        if not old_text:
            return ToolResult(ok=False, data=None, error="old_text must not be empty.")

        def _apply() -> ToolResult:
            text = target.read_text(encoding="utf-8")
            count = text.count(old_text)
            if count == 0:
                return ToolResult(
                    ok=False,
                    data=None,
                    error=f"old_text was not found in {target}. Read the file first to match exact text.",
                )
            if count > 1 and not replace_all:
                return ToolResult(
                    ok=False,
                    data=None,
                    error=(
                        f"old_text matched {count} times in {target}. "
                        "Provide more surrounding context or set replace_all=true."
                    ),
                )
            updated = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            return ToolResult(
                ok=True,
                data={"path": str(target), "replacements": count if replace_all else 1},
            )

        return await asyncio.to_thread(_apply)

    registry.register(
        ToolSpec(
            name="edit_code_file",
            description=(
                "Performs a surgical search-and-replace edit on a code file inside coding workspace roots."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            base_tier=PermissionTier.WRITE,
            preflight=_preflight_edit,
            handler=_edit_code_file,
        )
    )

    def _resolve_create_tier(args: dict[str, Any]) -> PermissionTier:
        try:
            target = resolve_coding_path(cfg, str(args.get("path") or ""))
            if target.exists():
                return PermissionTier.DESTRUCTIVE
        except PathAccessError:
            pass
        return PermissionTier.WRITE

    async def _create_code_file(args: dict[str, Any]) -> ToolResult:
        try:
            target = resolve_coding_path(cfg, str(args["path"]))
        except PathAccessError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))
        content = str(args["content"])
        await asyncio.to_thread(
            lambda: (target.parent.mkdir(parents=True, exist_ok=True), target.write_text(content, encoding="utf-8"))
        )
        return ToolResult(ok=True, data={"path": str(target), "bytes": len(content)})

    registry.register(
        ToolSpec(
            name="create_code_file",
            description=(
                "Creates a new code file (or overwrites an existing one after confirmation) "
                "inside coding workspace roots."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_create_tier,
            describe_action=lambda args: ("overwrite existing code file", (str(args.get("path", "")),)),
            handler=_create_code_file,
        )
    )

    async def _search_code(args: dict[str, Any]) -> ToolResult:
        pattern = str(args["pattern"]).strip()
        if not pattern:
            return ToolResult(ok=False, data=None, error="Search pattern cannot be empty.")
        raw_root = str(args.get("directory") or "").strip()
        try:
            root = (
                resolve_coding_path(cfg, raw_root)
                if raw_root
                else cfg.resolved_coding_roots()[0]
            )
        except (PathAccessError, IndexError) as exc:
            return ToolResult(ok=False, data=None, error=str(exc))
        if not root.is_dir():
            return ToolResult(ok=False, data=None, error=f"Directory not found: {root}")

        max_hits = min(int(args.get("max_results") or 30), cfg.paths.max_search_results)

        def _run_search() -> list[dict[str, Any]]:
            rg_bin = shutil.which(cfg.paths.ripgrep_bin)
            if rg_bin:
                res = subprocess.run(
                    [rg_bin, "-n", "--no-heading", "--max-count", "5", pattern, str(root)],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                hits: list[dict[str, Any]] = []
                for line in res.stdout.splitlines():
                    parts = line.split(":", 2)
                    if len(parts) == 3:
                        hits.append(
                            {"path": parts[0], "line": int(parts[1]) if parts[1].isdigit() else None, "text": parts[2][:200]}
                        )
                    if len(hits) >= max_hits:
                        break
                return hits

            regex = re.compile(pattern, re.IGNORECASE)
            hits = []
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for fname in filenames:
                    p = Path(dirpath) / fname
                    try:
                        if p.stat().st_size > 256_000:
                            continue
                        for lineno, line in enumerate(
                            p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
                        ):
                            if regex.search(line):
                                hits.append({"path": str(p), "line": lineno, "text": line[:200]})
                                if len(hits) >= max_hits:
                                    return hits
                    except OSError:
                        continue
            return hits

        hits = await asyncio.to_thread(_run_search)
        return ToolResult(ok=True, data={"count": len(hits), "hits": hits})

    registry.register(
        ToolSpec(
            name="search_code",
            description="Searches code inside a project directory within coding workspace roots.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Text or regex pattern"},
                    "directory": {"type": "string", "description": "Project directory inside coding roots"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["pattern"],
            },
            base_tier=PermissionTier.READ,
            handler=_search_code,
        )
    )

    def _preflight_dev_cmd(args: dict[str, Any]) -> ToolResult | None:
        _argv, _destr, err = _parse_dev_command(cfg, str(args.get("command") or ""))
        if err is not None:
            return ToolResult(ok=False, data=None, error=err)
        raw_cwd = str(args.get("cwd") or "").strip()
        if raw_cwd:
            try:
                cwd = resolve_coding_path(cfg, raw_cwd)
            except PathAccessError as exc:
                return ToolResult(ok=False, data=None, error=str(exc))
            if not cwd.is_dir():
                return ToolResult(ok=False, data=None, error=f"Working directory not found: {cwd}")
        return None

    def _resolve_dev_cmd_tier(args: dict[str, Any]) -> PermissionTier:
        _argv, is_destructive, err = _parse_dev_command(cfg, str(args.get("command") or ""))
        if err is not None or is_destructive:
            return PermissionTier.DESTRUCTIVE
        return PermissionTier.WRITE

    async def _run_dev_command(args: dict[str, Any]) -> ToolResult:
        argv, _destr, err = _parse_dev_command(cfg, str(args["command"]))
        if err is not None:
            return ToolResult(ok=False, data=None, error=err)

        raw_cwd = str(args.get("cwd") or "").strip()
        try:
            cwd = (
                resolve_coding_path(cfg, raw_cwd)
                if raw_cwd
                else cfg.resolved_coding_roots()[0]
            )
        except (PathAccessError, IndexError) as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

        def _exec() -> tuple[int, str, str]:
            res = subprocess.run(
                argv,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=cfg.coding.command_timeout_s,
                check=False,
            )
            return int(res.returncode), res.stdout[-8000:], res.stderr[-2000:]

        try:
            code, out, err_txt = await asyncio.to_thread(_exec)
            return ToolResult(
                ok=(code == 0),
                data={"cwd": str(cwd), "argv": argv, "returncode": code, "stdout": out, "stderr": err_txt},
                error=err_txt[:500] if code != 0 else None,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Command timed out after {cfg.coding.command_timeout_s:.0f}s.",
            )
        except OSError as exc:
            return ToolResult(ok=False, data=None, error=f"Failed to run command: {exc}")

    registry.register(
        ToolSpec(
            name="run_dev_command",
            description=(
                "Runs an allowlisted developer CLI command (e.g. pytest, git status, git diff, python, npm test, ruff) "
                "inside a project folder. Destructive subcommands (push, reset, install, python -c) require confirmation."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command string without shell chaining"},
                    "cwd": {"type": "string", "description": "Project directory inside coding roots"},
                },
                "required": ["command"],
            },
            base_tier=PermissionTier.WRITE,
            preflight=_preflight_dev_cmd,
            resolve_tier=_resolve_dev_cmd_tier,
            describe_action=lambda args: (
                "run developer command",
                (str(args.get("command", "")), str(args.get("cwd", ""))),
            ),
            handler=_run_dev_command,
        )
    )
