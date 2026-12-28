"""Builds the complete default tool registry for Nova."""

from __future__ import annotations

from typing import Awaitable, Callable

from adapters.base import DesktopAdapter
from config import AssistantConfig
from observability import SecretRedactor
from storage.sqlite_store import SQLiteStore
from tools.app_tools import register_app_tools
from tools.browser_tools import register_browser_tools
from tools.code_tools import register_code_tools
from tools.email_tools import register_email_tools
from tools.file_tools import register_file_tools
from tools.memory_tools import register_memory_tools
from tools.productivity_tools import register_productivity_tools
from tools.registry import ToolRegistry
from tools.shell_tools import register_shell_tools
from tools.system_tools import register_system_tools
from tools.ui_tools import register_ui_tools
from tools.web_tools import register_web_tools


def build_tool_registry(
    *,
    cfg: AssistantConfig,
    adapter: DesktopAdapter,
    store: SQLiteStore,
    redactor: SecretRedactor | None = None,
    cleanup_callbacks: list[Callable[[], Awaitable[None]]] | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    register_app_tools(registry, adapter)
    register_file_tools(registry, adapter, cfg)
    register_system_tools(registry, adapter, redactor=redactor)
    register_shell_tools(registry, adapter, cfg)
    register_productivity_tools(registry, store)
    register_web_tools(registry, cfg, adapter=adapter)
    register_memory_tools(registry, store)
    register_ui_tools(registry, adapter, cfg=cfg, store=store)
    register_code_tools(registry, cfg)
    register_email_tools(registry, cfg, adapter, store=store, redactor=redactor)
    browser_mgr = register_browser_tools(registry, cfg)
    if browser_mgr is not None and cleanup_callbacks is not None:
        cleanup_callbacks.append(browser_mgr.close)
    return registry
