"""Windows system controls (volume, brightness, battery, power, radios, clipboard, secrets)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from adapters.base import DesktopAdapter
from observability import SecretRedactor
from safety.tiers import PermissionTier
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def _screenshot_directory() -> Path:
    return Path.home() / "Pictures" / "Screenshots"


def register_system_tools(
    registry: ToolRegistry,
    adapter: DesktopAdapter,
    *,
    redactor: SecretRedactor | None = None,
) -> None:
    async def _get_volume(_args: dict[str, Any]) -> ToolResult:
        pct, muted = adapter.get_volume()
        return ToolResult(ok=True, data={"volume_percent": pct, "muted": muted})

    async def _set_volume(args: dict[str, Any]) -> ToolResult:
        raw_pct = args.get("percent")
        pct = int(raw_pct) if raw_pct is not None else None
        raw_mute = args.get("mute")
        mute = bool(raw_mute) if raw_mute is not None else None
        new_pct, new_muted = adapter.set_volume(percent=pct, mute=mute)
        return ToolResult(ok=True, data={"volume_percent": new_pct, "muted": new_muted})

    async def _adjust_volume(args: dict[str, Any]) -> ToolResult:
        delta = int(args["delta_percent"])
        if delta == 0:
            return ToolResult(ok=False, data=None, error="Volume change must be non-zero.")
        current_pct, _muted = adapter.get_volume()
        target = max(0, min(100, current_pct + delta))
        unmute = bool(args.get("unmute", True))
        new_pct, new_muted = adapter.set_volume(
            percent=target, mute=False if unmute else None
        )
        return ToolResult(
            ok=True,
            data={
                "previous_percent": current_pct,
                "volume_percent": new_pct,
                "delta_percent": new_pct - current_pct,
                "muted": new_muted,
            },
        )

    async def _take_screenshot(_args: dict[str, Any]) -> ToolResult:
        try:
            from PIL import ImageGrab  # type: ignore[import-not-found]

            target_dir = _screenshot_directory()
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"Nova_{datetime.now():%Y%m%d_%H%M%S}.png"
            image = ImageGrab.grab(all_screens=True)
            image.save(target, "PNG")
            width, height = image.size
            return ToolResult(
                ok=True,
                data={
                    "path": str(target),
                    "width": int(width),
                    "height": int(height),
                },
            )
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=f"Screenshot failed: {exc}")

    async def _get_brightness(_args: dict[str, Any]) -> ToolResult:
        level = adapter.get_brightness()
        return ToolResult(ok=True, data={"brightness_percent": level})

    async def _set_brightness(args: dict[str, Any]) -> ToolResult:
        level = adapter.set_brightness(int(args["percent"]))
        return ToolResult(ok=True, data={"brightness_percent": level})

    async def _get_battery(_args: dict[str, Any]) -> ToolResult:
        status = adapter.get_battery()
        return ToolResult(
            ok=True,
            data={
                "percent": status.percent,
                "plugged_in": status.plugged_in,
                "time_remaining_s": status.time_remaining_s,
            },
        )

    async def _lock_workstation(_args: dict[str, Any]) -> ToolResult:
        adapter.lock_workstation()
        return ToolResult(ok=True, data={"locked": True})

    async def _sleep_workstation(_args: dict[str, Any]) -> ToolResult:
        adapter.sleep_workstation()
        return ToolResult(ok=True, data={"sleeping": True})

    async def _set_wifi(args: dict[str, Any]) -> ToolResult:
        enabled = bool(args["enabled"])
        msg = adapter.set_wifi(enabled)
        return ToolResult(ok=True, data={"wifi_enabled": enabled, "detail": msg})

    async def _set_bluetooth(args: dict[str, Any]) -> ToolResult:
        enabled = bool(args["enabled"])
        msg = adapter.set_bluetooth(enabled)
        return ToolResult(ok=True, data={"bluetooth_enabled": enabled, "detail": msg})

    async def _clipboard_read(_args: dict[str, Any]) -> ToolResult:
        text = adapter.read_clipboard()
        return ToolResult(ok=True, data={"text": text})

    async def _clipboard_write(args: dict[str, Any]) -> ToolResult:
        text = str(args["text"])
        adapter.write_clipboard(text)
        return ToolResult(ok=True, data={"copied_chars": len(text)})

    async def _has_secret(args: dict[str, Any]) -> ToolResult:
        service = str(args.get("service") or "nova")
        key = str(args["key"])
        val = adapter.get_secret(service, key)
        if val and redactor is not None:
            redactor.register_secret(val)
        return ToolResult(ok=True, data={"service": service, "key": key, "present": bool(val)})

    async def _store_secret(args: dict[str, Any]) -> ToolResult:
        service = str(args.get("service") or "nova")
        key = str(args["key"])
        value = str(args["value"])
        if redactor is not None:
            redactor.register_secret(value)
        adapter.set_secret(service, key, value)
        return ToolResult(ok=True, data={"service": service, "key": key, "stored": True})

    async def _delete_secret(args: dict[str, Any]) -> ToolResult:
        service = str(args.get("service") or "nova")
        key = str(args["key"])
        deleted = adapter.delete_secret(service, key)
        return ToolResult(ok=deleted, data={"service": service, "key": key, "deleted": deleted})

    registry.register(
        ToolSpec(
            name="get_volume",
            description="Get current Windows master speaker volume percentage and mute state.",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.READ,
            handler=_get_volume,
        )
    )
    registry.register(
        ToolSpec(
            name="set_volume",
            description=(
                "Set Windows master speaker volume to an absolute percentage (0-100) "
                "and/or mute state. Use adjust_volume for 'volume up/down', 'louder', or 'quieter'."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "percent": {"type": "integer", "minimum": 0, "maximum": 100},
                    "mute": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_set_volume,
        )
    )
    registry.register(
        ToolSpec(
            name="adjust_volume",
            description=(
                "Increase or decrease Windows master speaker volume by a relative amount. "
                "Use +10/-10 for 'volume up'/'volume down', or +20/-20 for 'louder'/'quieter'."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "delta_percent": {
                        "type": "integer",
                        "minimum": -100,
                        "maximum": 100,
                        "description": "Relative change, e.g. +10 for volume up or -10 for volume down.",
                    },
                    "unmute": {
                        "type": "boolean",
                        "description": "Unmute when adjusting volume (default true).",
                    },
                },
                "required": ["delta_percent"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_adjust_volume,
        )
    )
    registry.register(
        ToolSpec(
            name="take_screenshot",
            description="Capture all monitors and save a PNG to the user's Pictures/Screenshots folder.",
            parameters_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_take_screenshot,
        )
    )
    registry.register(
        ToolSpec(
            name="get_brightness",
            description="Get current display brightness percentage via WMI.",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.READ,
            handler=_get_brightness,
        )
    )
    registry.register(
        ToolSpec(
            name="set_brightness",
            description="Set display brightness percentage (0-100) via WMI.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "percent": {"type": "integer", "minimum": 0, "maximum": 100}
                },
                "required": ["percent"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_set_brightness,
        )
    )
    registry.register(
        ToolSpec(
            name="get_battery",
            description="Get current battery percentage, charging status, and remaining time.",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.READ,
            handler=_get_battery,
        )
    )
    registry.register(
        ToolSpec(
            name="lock_workstation",
            description="Lock the Windows 11 workstation (DESTRUCTIVE: requires confirmation).",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.DESTRUCTIVE,
            describe_action=lambda _a: ("lock the Windows workstation", ("PC screen",)),
            handler=_lock_workstation,
        )
    )
    registry.register(
        ToolSpec(
            name="sleep_workstation",
            description="Put the Windows 11 PC to sleep (DESTRUCTIVE: requires confirmation).",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.DESTRUCTIVE,
            describe_action=lambda _a: ("put the PC to sleep", ("PC power state",)),
            handler=_sleep_workstation,
        )
    )
    registry.register(
        ToolSpec(
            name="set_wifi",
            description="Enable or disable the Windows Wi-Fi adapter (DESTRUCTIVE: requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {"enabled": {"type": "boolean"}},
                "required": ["enabled"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            describe_action=lambda a: (
                f"turn Wi-Fi {'on' if a.get('enabled') else 'off'}",
                ("Wi-Fi adapter",),
            ),
            handler=_set_wifi,
        )
    )
    registry.register(
        ToolSpec(
            name="set_bluetooth",
            description="Enable or disable Windows Bluetooth radio/devices (DESTRUCTIVE: requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {"enabled": {"type": "boolean"}},
                "required": ["enabled"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            describe_action=lambda a: (
                f"turn Bluetooth {'on' if a.get('enabled') else 'off'}",
                ("Bluetooth adapter",),
            ),
            handler=_set_bluetooth,
        )
    )
    registry.register(
        ToolSpec(
            name="clipboard_read",
            description="Read current plain text from the Windows clipboard.",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            base_tier=PermissionTier.READ,
            handler=_clipboard_read,
        )
    )
    registry.register(
        ToolSpec(
            name="clipboard_write",
            description="Copy text onto the Windows clipboard.",
            parameters_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.WRITE,
            handler=_clipboard_write,
        )
    )
    registry.register(
        ToolSpec(
            name="has_secret",
            description="Check whether a named secret exists in Windows Credential Manager (never returns the value).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "key": {"type": "string"},
                },
                "required": ["key"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.READ,
            handler=_has_secret,
        )
    )
    registry.register(
        ToolSpec(
            name="store_secret",
            description="Store or overwrite a named secret in Windows Credential Manager (DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            describe_action=lambda a: (
                "store credential in Windows Credential Manager",
                (f"{a.get('service') or 'nova'}:{a['key']}",),
            ),
            handler=_store_secret,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_secret",
            description="Delete a named secret from Windows Credential Manager (DESTRUCTIVE).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "key": {"type": "string"},
                },
                "required": ["key"],
                "additionalProperties": False,
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            describe_action=lambda a: (
                "delete credential from Windows Credential Manager",
                (f"{a.get('service') or 'nova'}:{a['key']}",),
            ),
            handler=_delete_secret,
        )
    )
