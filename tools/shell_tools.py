"""Allowlisted PowerShell execution tool (never builds commands from model strings)."""

from __future__ import annotations

import re
from typing import Any

from adapters.base import DesktopAdapter
from config import AssistantConfig, ShellAllowlistEntry
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec

_SHELL_METACHAR_RE = re.compile(r"[;&|`$<>\"'\r\n\x00]")


def validate_shell_invocation(
    cfg: AssistantConfig, command_id: str, raw_args: dict[str, Any] | None
) -> tuple[ShellAllowlistEntry | None, list[str], str | None]:
    entry = cfg.shell.allowlist.get(command_id)
    if entry is None:
        allowed = ", ".join(sorted(cfg.shell.allowlist))
        return None, [], f"Shell command '{command_id}' is not in the allowlist ({allowed})."

    provided = raw_args if raw_args is not None else {}
    if not isinstance(provided, dict):
        return None, [], "Shell 'args' must be a JSON object."

    unexpected = set(provided.keys()) - set(entry.args.keys())
    if unexpected:
        return None, [], f"Unexpected shell argument(s) for '{command_id}': {', '.join(sorted(unexpected))}."

    missing = set(entry.args.keys()) - set(provided.keys())
    if missing:
        return None, [], f"Missing shell argument(s) for '{command_id}': {', '.join(sorted(missing))}."

    ordered_values: list[str] = []
    for arg_name, pattern in entry.args.items():
        val = provided.get(arg_name)
        if not isinstance(val, str):
            return None, [], f"Shell argument '{arg_name}' must be a string."
        if _SHELL_METACHAR_RE.search(val):
            return None, [], f"Shell argument '{arg_name}' contains forbidden characters."
        if not re.fullmatch(pattern, val):
            return None, [], f"Shell argument '{arg_name}' does not match allowed pattern '{pattern}'."
        ordered_values.append(val)

    return entry, ordered_values, None


def register_shell_tools(
    registry: ToolRegistry, adapter: DesktopAdapter, cfg: AssistantConfig
) -> None:
    allowed_ids = sorted(cfg.shell.allowlist.keys())

    def _preflight_shell(args: dict[str, Any]) -> ToolResult | None:
        cmd_id = str(args.get("command_id") or "")
        raw_subargs = args.get("args")
        _entry, _ordered, err = validate_shell_invocation(cfg, cmd_id, raw_subargs)
        if err is not None:
            return ToolResult(ok=False, data=None, error=err)
        return None

    def _resolve_shell_tier(args: dict[str, Any]) -> PermissionTier:
        cmd_id = str(args.get("command_id") or "")
        entry = cfg.shell.allowlist.get(cmd_id)
        if entry is None:
            return PermissionTier.DESTRUCTIVE
        return PermissionTier(entry.tier)

    def _describe_shell(args: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        cmd_id = str(args.get("command_id") or "")
        subargs = args.get("args") or {}
        targets = tuple(f"{k}={v}" for k, v in sorted(subargs.items())) or (cmd_id,)
        return f"run allowlisted PowerShell command '{cmd_id}'", targets

    async def _run_allowed_shell(args: dict[str, Any]) -> ToolResult:
        cmd_id = str(args["command_id"])
        raw_subargs = args.get("args")
        entry, ordered_args, err = validate_shell_invocation(cfg, cmd_id, raw_subargs)
        if err is not None or entry is None:
            return ToolResult(ok=False, data=None, error=err or "Invalid shell command.")

        code, stdout, stderr = adapter.run_powershell(
            entry.script, ordered_args, timeout_s=cfg.shell.timeout_s
        )
        return ToolResult(
            ok=(code == 0),
            data={
                "command_id": cmd_id,
                "returncode": code,
                "stdout": stdout[:8000],
                "stderr": stderr[:2000],
            },
            error=stderr[:500] if code != 0 else None,
        )

    registry.register(
        ToolSpec(
            name="run_allowed_shell",
            description=(
                "Run an allowlisted PowerShell system diagnostic or admin command by command_id: "
                "list_processes (top CPU processes), list_services (check a service by args.Name), "
                "disk_usage (drive free/used space), network_adapters (NIC list/status), "
                "flush_dns (clear DNS cache), restart_service (restart service by args.Name)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "command_id": {
                        "type": "string",
                        "enum": allowed_ids,
                        "description": "Allowlisted PowerShell command ID.",
                    },
                    "args": {
                        "type": "object",
                        "description": "Validated named parameters for the command.",
                    },
                },
                "required": ["command_id"],
                "additionalProperties": False,
            },
            # Default READ; dynamically elevated to DESTRUCTIVE by _resolve_shell_tier for side-effect entries.
            base_tier=PermissionTier.READ,
            resolve_tier=_resolve_shell_tier,
            describe_action=_describe_shell,
            preflight=_preflight_shell,
            handler=_run_allowed_shell,
        )
    )
