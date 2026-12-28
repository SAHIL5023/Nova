"""Persistent Playwright browser automation tools for web apps and daily workflows."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from config import AssistantConfig
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec

_DESTRUCTIVE_WEB_WORDS = frozenset(
    {"send", "submit", "pay", "checkout", "purchase", "delete", "remove", "confirm", "order", "post"}
)


def _validate_browser_url(raw_url: str) -> str:
    url = raw_url.strip()
    if "://" not in url:
        url = f"https://{url}"
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid browser URL: {raw_url}")
    return url


class BrowserManager:
    """Lazy persistent-profile Playwright browser session."""

    def __init__(self, cfg: AssistantConfig) -> None:
        self.cfg = cfg
        self._pw: Any | None = None
        self._context: Any | None = None
        self._page: Any | None = None
        self._lock = asyncio.Lock()

    async def _ensure_page(self) -> Any:
        async with self._lock:
            if self._page is not None and not self._page.is_closed():
                return self._page
            from playwright.async_api import async_playwright  # type: ignore[import-not-found]

            if self._pw is None:
                self._pw = await async_playwright().start()

            profile_dir: Path = self.cfg.resolved_browser_profile_dir()
            profile_dir.mkdir(parents=True, exist_ok=True)
            launch_kwargs: dict[str, Any] = {
                "user_data_dir": str(profile_dir),
                "headless": self.cfg.browser.headless,
            }
            if self.cfg.browser.channel in {"chrome", "msedge"}:
                launch_kwargs["channel"] = self.cfg.browser.channel

            try:
                self._context = await self._pw.chromium.launch_persistent_context(**launch_kwargs)
            except Exception:
                # Fallback to bundled chromium or msedge if configured channel is unavailable.
                launch_kwargs.pop("channel", None)
                self._context = await self._pw.chromium.launch_persistent_context(**launch_kwargs)

            pages = self._context.pages
            self._page = pages[0] if pages else await self._context.new_page()
            self._page.set_default_timeout(self.cfg.browser.timeout_s * 1000.0)
            return self._page

    async def open_url(self, url: str) -> dict[str, Any]:
        page = await self._ensure_page()
        await page.goto(url, wait_until="domcontentloaded")
        return {"url": page.url, "title": await page.title()}

    async def snapshot(self) -> dict[str, Any]:
        page = await self._ensure_page()
        title = await page.title()
        text = await page.evaluate(
            """() => (document.body ? document.body.innerText : '').slice(0, 6000)"""
        )
        controls = await page.evaluate(
            """() => {
                const items = [];
                const els = document.querySelectorAll('a, button, input, textarea, select, [role="button"], [role="textbox"]');
                for (const el of els) {
                    if (items.length >= 40) break;
                    const rect = el.getBoundingClientRect();
                    if (rect.width <= 0 || rect.height <= 0) continue;
                    const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('name') || '').trim().slice(0, 80);
                    if (!label && el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA') continue;
                    items.push({
                        tag: el.tagName.toLowerCase(),
                        type: el.getAttribute('type') || el.getAttribute('role') || '',
                        label: label,
                    });
                }
                return items;
            }"""
        )
        max_chars = self.cfg.browser.max_snapshot_chars
        return {
            "url": page.url,
            "title": title,
            "text": str(text or "")[:max_chars],
            "controls": controls,
        }

    async def click(self, target: str) -> dict[str, Any]:
        page = await self._ensure_page()
        clean = target.strip()
        loc = page.get_by_role("button", name=clean).first
        if await loc.count() == 0:
            loc = page.get_by_role("link", name=clean).first
        if await loc.count() == 0:
            loc = page.get_by_text(clean, exact=False).first
        if await loc.count() == 0:
            loc = page.locator(clean).first
        await loc.click()
        return {"clicked": clean, "url": page.url, "title": await page.title()}

    async def fill(self, target: str, text: str, *, press_enter: bool = False) -> dict[str, Any]:
        page = await self._ensure_page()
        clean = target.strip()
        loc = page.get_by_label(clean, exact=False).first
        if await loc.count() == 0:
            loc = page.get_by_placeholder(clean, exact=False).first
        if await loc.count() == 0:
            loc = page.get_by_role("textbox", name=clean).first
        if await loc.count() == 0:
            loc = page.locator(clean).first
        await loc.fill(text)
        if press_enter:
            await loc.press("Enter")
        return {"filled": clean, "chars": len(text), "pressed_enter": press_enter, "url": page.url}

    async def close(self) -> None:
        async with self._lock:
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
                self._context = None
                self._page = None
            if self._pw is not None:
                try:
                    await self._pw.stop()
                except Exception:
                    pass
                self._pw = None


def register_browser_tools(
    registry: ToolRegistry, cfg: AssistantConfig
) -> BrowserManager | None:
    if not cfg.browser.enabled:
        return None

    manager = BrowserManager(cfg)

    async def _browser_open(args: dict[str, Any]) -> ToolResult:
        try:
            url = _validate_browser_url(str(args["url"]))
            info = await manager.open_url(url)
            return ToolResult(ok=True, data=info)
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="browser_open",
            description="Opens a URL in Nova's persistent Chrome/Edge browser session.",
            parameters_schema={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            base_tier=PermissionTier.WRITE,
            handler=_browser_open,
        )
    )

    async def _browser_snapshot(args: dict[str, Any]) -> ToolResult:
        try:
            snap = await manager.snapshot()
            return ToolResult(ok=True, data=snap)
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="browser_snapshot",
            description="Reads the current browser page URL, title, text, and interactive controls.",
            parameters_schema={"type": "object", "properties": {}},
            base_tier=PermissionTier.READ,
            handler=_browser_snapshot,
        )
    )

    def _resolve_browser_click_tier(args: dict[str, Any]) -> PermissionTier:
        target = str(args.get("target") or "").lower()
        if any(w in target for w in _DESTRUCTIVE_WEB_WORDS):
            return PermissionTier.DESTRUCTIVE
        return PermissionTier.WRITE

    async def _browser_click(args: dict[str, Any]) -> ToolResult:
        try:
            res = await manager.click(str(args["target"]))
            return ToolResult(ok=True, data=res)
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="browser_click",
            description="Clicks a button, link, or selector on the current browser page.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Visible button/link text or CSS selector"}
                },
                "required": ["target"],
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_browser_click_tier,
            describe_action=lambda args: ("click browser control", (str(args.get("target", "")),)),
            handler=_browser_click,
        )
    )

    def _resolve_browser_type_tier(args: dict[str, Any]) -> PermissionTier:
        if bool(args.get("press_enter", False)):
            return PermissionTier.DESTRUCTIVE
        return PermissionTier.WRITE

    async def _browser_type(args: dict[str, Any]) -> ToolResult:
        try:
            res = await manager.fill(
                str(args["target"]),
                str(args["text"]),
                press_enter=bool(args.get("press_enter", False)),
            )
            return ToolResult(ok=True, data=res)
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="browser_type",
            description="Fills a browser input field by label, placeholder, role name, or CSS selector.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "text": {"type": "string"},
                    "press_enter": {"type": "boolean"},
                },
                "required": ["target", "text"],
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_browser_type_tier,
            describe_action=lambda args: (
                "fill and submit browser form",
                (str(args.get("target", "")), str(args.get("text", ""))[:80]),
            ),
            handler=_browser_type,
        )
    )

    async def _browser_close(args: dict[str, Any]) -> ToolResult:
        await manager.close()
        return ToolResult(ok=True, data={"closed": True})

    registry.register(
        ToolSpec(
            name="browser_close",
            description="Closes Nova's automated browser session.",
            parameters_schema={"type": "object", "properties": {}},
            base_tier=PermissionTier.WRITE,
            handler=_browser_close,
        )
    )

    return manager
