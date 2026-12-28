"""Model Context Protocol (MCP) stdio client bridge for external tool servers."""

from __future__ import annotations

from contextlib import AsyncExitStack
import os
import re
from typing import Any

from config import AssistantConfig, MCPServerConfig
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def _safe_identifier(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower() or "tool"


class MCPToolManager:
    """Connects configured stdio MCP servers and exposes their tools in ToolRegistry."""

    def __init__(self, cfg: AssistantConfig) -> None:
        self.cfg = cfg
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}

    async def connect_and_register(self, registry: ToolRegistry) -> list[str]:
        if not self.cfg.mcp.enabled or not self.cfg.mcp.servers:
            return []

        from mcp import ClientSession, StdioServerParameters  # type: ignore[import-not-found]
        from mcp.client.stdio import stdio_client  # type: ignore[import-not-found]

        registered: list[str] = []
        for server_name, srv_cfg in self.cfg.mcp.servers.items():
            if not srv_cfg.enabled:
                continue
            merged_env = dict(os.environ)
            merged_env.update(srv_cfg.env)
            params = StdioServerParameters(
                command=srv_cfg.command,
                args=srv_cfg.args,
                env=merged_env,
            )
            read_stream, write_stream = await self._stack.enter_async_context(
                stdio_client(params)
            )
            session = await self._stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            self._sessions[server_name] = session

            tools_resp = await session.list_tools()
            for mcp_tool in getattr(tools_resp, "tools", []) or []:
                tool_name = _build_mcp_tool_name(server_name, mcp_tool.name)
                tier = _resolve_mcp_server_tier(srv_cfg, mcp_tool.name)
                schema = dict(getattr(mcp_tool, "inputSchema", None) or {"type": "object", "properties": {}})
                desc = str(getattr(mcp_tool, "description", "") or f"MCP tool {mcp_tool.name} on {server_name}")
                remote_name = mcp_tool.name

                async def _handler(
                    args: dict[str, Any],
                    _sess: Any = session,
                    _remote: str = remote_name,
                ) -> ToolResult:
                    try:
                        res = await _sess.call_tool(_remote, arguments=args)
                        is_err = bool(getattr(res, "isError", False))
                        content_items = []
                        for item in getattr(res, "content", []) or []:
                            txt = getattr(item, "text", None)
                            if txt is not None:
                                content_items.append(txt)
                            else:
                                content_items.append(str(item))
                        text_out = "\n".join(content_items)
                        return ToolResult(
                            ok=not is_err,
                            data={"server": server_name, "tool": _remote, "output": text_out},
                            error=text_out[:500] if is_err else None,
                        )
                    except Exception as exc:
                        return ToolResult(ok=False, data=None, error=f"MCP call failed: {exc}")

                registry.register(
                    ToolSpec(
                        name=tool_name,
                        description=desc,
                        parameters_schema=schema,
                        base_tier=tier,
                        describe_action=(
                            lambda a, _sn=server_name, _rn=remote_name: (
                                f"run MCP tool {_sn}.{_rn}",
                                tuple(f"{k}={v}" for k, v in a.items())[:4],
                            )
                        ),
                        handler=_handler,
                    )
                )
                registered.append(tool_name)
        return registered

    async def close(self) -> None:
        self._sessions.clear()
        await self._stack.aclose()


def _build_mcp_tool_name(server_name: str, remote_tool_name: str) -> str:
    return f"mcp_{_safe_identifier(server_name)}_{_safe_identifier(remote_tool_name)}"


def _resolve_mcp_server_tier(srv_cfg: MCPServerConfig, remote_tool_name: str) -> PermissionTier:
    if remote_tool_name in set(srv_cfg.destructive_tools):
        return PermissionTier.DESTRUCTIVE
    return PermissionTier(srv_cfg.default_tier)
