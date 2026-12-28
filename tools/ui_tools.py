"""Windows UI Automation, keyboard/mouse control, WhatsApp, and screen vision tools."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from io import BytesIO
import os
from typing import Any

from adapters.base import DesktopAdapter
from config import AssistantConfig, get_gemini_api_key
from safety.tiers import PermissionTier
from storage.sqlite_store import SQLiteStore
from tools.registry import ToolRegistry, ToolResult, ToolSpec

_DESTRUCTIVE_CLICK_WORDS = frozenset(
    {"send", "delete", "remove", "pay", "checkout", "purchase", "confirm", "submit", "wipe", "uninstall"}
)
_DESTRUCTIVE_HOTKEYS = frozenset({"f4", "del", "delete", "w", "q", "enter", "return"})


def register_ui_tools(
    registry: ToolRegistry,
    adapter: DesktopAdapter,
    *,
    cfg: AssistantConfig | None = None,
    store: SQLiteStore | None = None,
) -> None:
    async def _inspect_screen_ui(args: dict[str, Any]) -> ToolResult:
        window_query = str(args.get("window_query") or "").strip() or None
        max_elements = int(args.get("max_elements") or 40)
        try:
            elements = await asyncio.to_thread(
                adapter.inspect_ui, window_query, max_elements
            )
            return ToolResult(
                ok=True,
                data={
                    "count": len(elements),
                    "elements": [asdict(el) for el in elements],
                },
            )
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="inspect_screen_ui",
            description=(
                "Lists interactive UI controls (buttons, text boxes, list items) in the active "
                "or named Windows application."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "window_query": {"type": "string", "description": "Optional window title/process substring"},
                    "max_elements": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            base_tier=PermissionTier.READ,
            handler=_inspect_screen_ui,
        )
    )

    def _resolve_click_tier(args: dict[str, Any]) -> PermissionTier:
        label = f"{args.get('name') or ''} {args.get('automation_id') or ''}".lower()
        if any(word in label for word in _DESTRUCTIVE_CLICK_WORDS):
            return PermissionTier.DESTRUCTIVE
        return PermissionTier.WRITE

    async def _ui_click(args: dict[str, Any]) -> ToolResult:
        try:
            msg = await asyncio.to_thread(
                adapter.ui_click,
                name=str(args.get("name") or "").strip() or None,
                automation_id=str(args.get("automation_id") or "").strip() or None,
                window_query=str(args.get("window_query") or "").strip() or None,
                x=int(args["x"]) if args.get("x") is not None else None,
                y=int(args["y"]) if args.get("y") is not None else None,
                double_click=bool(args.get("double_click", False)),
            )
            return ToolResult(ok=True, data={"message": msg})
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="ui_click",
            description="Clicks a UI control by name/automation_id or screen (x, y) coordinates.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "automation_id": {"type": "string"},
                    "window_query": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "double_click": {"type": "boolean"},
                },
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_click_tier,
            describe_action=lambda args: (
                "click UI element",
                (str(args.get("name") or args.get("automation_id") or f"({args.get('x')},{args.get('y')})"),),
            ),
            handler=_ui_click,
        )
    )

    def _resolve_type_tier(args: dict[str, Any]) -> PermissionTier:
        if bool(args.get("press_enter", False)):
            return PermissionTier.DESTRUCTIVE
        return PermissionTier.WRITE

    async def _ui_type(args: dict[str, Any]) -> ToolResult:
        try:
            msg = await asyncio.to_thread(
                adapter.ui_type,
                str(args["text"]),
                name=str(args.get("name") or "").strip() or None,
                automation_id=str(args.get("automation_id") or "").strip() or None,
                window_query=str(args.get("window_query") or "").strip() or None,
                press_enter=bool(args.get("press_enter", False)),
                clear_first=bool(args.get("clear_first", False)),
            )
            return ToolResult(ok=True, data={"message": msg})
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="ui_type",
            description="Types text into the focused field or named UI input box.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "name": {"type": "string"},
                    "automation_id": {"type": "string"},
                    "window_query": {"type": "string"},
                    "press_enter": {"type": "boolean"},
                    "clear_first": {"type": "boolean"},
                },
                "required": ["text"],
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_type_tier,
            describe_action=lambda args: (
                "type and submit text",
                (str(args.get("text", ""))[:80],),
            ),
            handler=_ui_type,
        )
    )

    def _resolve_hotkey_tier(args: dict[str, Any]) -> PermissionTier:
        keys = [str(k).strip().lower() for k in (args.get("keys") or [])]
        if any(k in _DESTRUCTIVE_HOTKEYS for k in keys):
            return PermissionTier.DESTRUCTIVE
        return PermissionTier.WRITE

    async def _send_hotkey(args: dict[str, Any]) -> ToolResult:
        keys = [str(k).strip() for k in (args.get("keys") or []) if str(k).strip()]
        if not keys:
            return ToolResult(ok=False, data=None, error="Provide at least one key.")
        try:
            msg = await asyncio.to_thread(adapter.send_hotkey, keys)
            return ToolResult(ok=True, data={"message": msg})
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="send_hotkey",
            description="Sends a keyboard shortcut such as ['ctrl', 'c'] or ['alt', 'tab'].",
            parameters_schema={
                "type": "object",
                "properties": {
                    "keys": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["keys"],
            },
            base_tier=PermissionTier.WRITE,
            resolve_tier=_resolve_hotkey_tier,
            describe_action=lambda args: (
                "send keyboard shortcut",
                ("+".join(str(k) for k in (args.get("keys") or [])),),
            ),
            handler=_send_hotkey,
        )
    )

    def _resolve_whatsapp_target(recipient_raw: str, phone_raw: str) -> tuple[str, str]:
        recipient = recipient_raw.strip()
        phone = phone_raw.strip()
        if store is not None and not phone:
            matches = store.find_contacts(recipient)
            if len(matches) == 1:
                c = matches[0]
                return (c.whatsapp or c.name), (c.phone or "")
            exact = [m for m in matches if m.name.lower() == recipient.lower()]
            if len(exact) == 1:
                c = exact[0]
                return (c.whatsapp or c.name), (c.phone or "")
        return recipient, phone

    def _preflight_whatsapp(args: dict[str, Any]) -> ToolResult | None:
        recipient = str(args.get("recipient") or "").strip()
        message = str(args.get("message") or "").strip()
        if not recipient or not message:
            return ToolResult(
                ok=False,
                data=None,
                error="Both recipient and message are required to send a WhatsApp message.",
            )
        if store is not None and not str(args.get("phone") or "").strip():
            matches = store.find_contacts(recipient)
            exact = [m for m in matches if m.name.lower() == recipient.lower()]
            if not exact and len(matches) > 1:
                return ToolResult(
                    ok=False,
                    data=None,
                    error=f"Multiple contacts match '{recipient}'. Clarify which person you mean.",
                    ambiguous_candidates=tuple(m.name for m in matches),
                )
        return None

    async def _send_whatsapp_message(args: dict[str, Any]) -> ToolResult:
        recipient, phone = _resolve_whatsapp_target(
            str(args["recipient"]), str(args.get("phone") or "")
        )
        message = str(args["message"]).strip()
        try:
            msg = await asyncio.to_thread(
                adapter.whatsapp_send_message,
                recipient,
                message,
                phone=phone,
            )
            return ToolResult(
                ok=True,
                data={"recipient": recipient, "phone": phone, "message": message, "status": msg},
            )
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

    registry.register(
        ToolSpec(
            name="send_whatsapp_message",
            description=(
                "Opens WhatsApp Desktop, locates the recipient (resolving saved contacts when available), "
                "and sends a WhatsApp message. Always asks user confirmation first."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "recipient": {"type": "string", "description": "Contact name or phone number"},
                    "message": {"type": "string", "description": "Exact message text to send"},
                    "phone": {"type": "string", "description": "Optional phone number with country code"},
                },
                "required": ["recipient", "message"],
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_whatsapp,
            describe_action=lambda args: (
                "send WhatsApp message",
                (
                    f"to={args.get('recipient', '')}",
                    f"message={str(args.get('message', ''))[:100]}",
                ),
            ),
            handler=_send_whatsapp_message,
        )
    )

    async def _analyze_screen(args: dict[str, Any]) -> ToolResult:
        question = str(args.get("question") or "Describe what is currently visible on the screen.").strip()
        try:
            from PIL import ImageGrab  # type: ignore[import-not-found]
        except ImportError as exc:
            return ToolResult(ok=False, data=None, error=f"Pillow ImageGrab unavailable: {exc}")

        def _capture_png() -> bytes:
            img = ImageGrab.grab(all_screens=False)
            buf = BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        png_bytes = await asyncio.to_thread(_capture_png)

        api_key = (
            get_gemini_api_key(cfg, required=False, load_dotenv_file=False)
            if cfg is not None
            else (os.environ.get("GEMINI_API_KEY", "").strip() or None)
        )
        if not api_key:
            # Fallback to UI tree inspection when no vision API key is configured.
            try:
                elements = await asyncio.to_thread(adapter.inspect_ui, None, 35)
                return ToolResult(
                    ok=True,
                    data={
                        "mode": "uia_fallback",
                        "elements": [asdict(e) for e in elements],
                    },
                )
            except Exception as exc:
                return ToolResult(ok=False, data=None, error=str(exc))

        def _ask_gemini() -> str:
            from google import genai
            from google.genai import types

            model = cfg.llm.gemini.model if cfg is not None else "gemini-2.5-flash"
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                    question,
                ],
            )
            return str(getattr(resp, "text", "") or "").strip()

        try:
            analysis = await asyncio.to_thread(_ask_gemini)
            return ToolResult(ok=True, data={"mode": "vision", "analysis": analysis})
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=f"Screen analysis failed: {exc}")

    registry.register(
        ToolSpec(
            name="analyze_screen",
            description=(
                "Captures the current screen and answers a question about what is visible "
                "using multimodal vision (with UI-tree fallback)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "What to inspect or read on screen"},
                },
            },
            base_tier=PermissionTier.READ,
            handler=_analyze_screen,
        )
    )
