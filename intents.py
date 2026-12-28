"""Deterministic routing for high-frequency, ambiguity-prone system commands.

The LLM remains the planner for general requests. These patterns exist because
short commands such as "volume up" and "on the bluetooth" are easy for a model
to map to absolute values (100/0) or to the opposite boolean state.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class CommandIntent:
    """A tool call that can be executed without an LLM planning round-trip."""

    tool_name: str
    arguments: dict[str, Any]
    success_reply: str
    failure_reply: str


_VOLUME_UP = re.compile(
    r"(?:"
    r"\b(?:volume|sound)\s+(?:up|higher)\b|"
    r"\b(?:turn|bring|put)\s+up\s+(?:the\s+)?(?:volume|sound)\b|"
    r"\b(?:turn|bring|put|turn\s+it|turn\s+the\s+volume)\s+up\b|"
    r"\b(?:turn\s+it|turn\s+the\s+volume|turn\s+the\s+sound)\s+up\b|"
    r"\b(?:louder|increase\s+(?:the\s+)?(?:volume|sound)|raise\s+(?:the\s+)?(?:volume|sound)|volume\s+plus)\b"
    r")"
)
_VOLUME_DOWN = re.compile(
    r"(?:"
    r"\b(?:volume|sound)\s+(?:down|lower)\b|"
    r"\b(?:turn|bring|put)\s+down\s+(?:the\s+)?(?:volume|sound)\b|"
    r"\b(?:turn|bring|put|turn\s+it|turn\s+the\s+volume)\s+down\b|"
    r"\b(?:turn\s+it|turn\s+the\s+volume|turn\s+the\s+sound)\s+down\b|"
    r"\b(?:quieter|decrease\s+(?:the\s+)?(?:volume|sound)|lower\s+(?:the\s+)?(?:volume|sound)|volume\s+minus)\b"
    r")"
)
_VOLUME_ABSOLUTE = re.compile(
    r"\b(?:set|change|put|make)\s+(?:the\s+)?(?:volume|sound)\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?\b"
    r"|\b(?:volume|sound)\s+(?:to\s+|at\s+)?(\d{1,3})\s*(?:%|percent)\b"
)
_UNMUTE = re.compile(r"\b(?:unmute|un-mute)\b")
_MUTE = re.compile(r"\b(?:mute|silence)\b")

_BLUETOOTH_OFF = re.compile(
    r"(?:"
    r"\b(?:turn\s+off|switch\s+off|shut\s+off|disable|deactivate)\s+(?:the\s+)?bluetooth\b|"
    r"\bbluetooth\s+(?:off|disabled|disable)\b|"
    r"\boff\s+(?:the\s+)?bluetooth\b"
    r")"
)
_BLUETOOTH_ON = re.compile(
    r"(?:"
    r"\b(?:turn\s+on|switch\s+on|enable|activate)\s+(?:the\s+)?bluetooth\b|"
    r"\bbluetooth\s+(?:on|enabled|enable)\b|"
    r"\bon\s+(?:the\s+)?bluetooth\b"
    r")"
)
_WIFI_OFF = re.compile(
    r"(?:"
    r"\b(?:turn\s+off|switch\s+off|shut\s+off|disable|deactivate)\s+(?:the\s+)?(?:wi-?fi|wifi|wireless)\b|"
    r"\b(?:wi-?fi|wifi|wireless)\s+(?:off|disabled|disable)\b|"
    r"\boff\s+(?:the\s+)?(?:wi-?fi|wifi|wireless)\b"
    r")"
)
_WIFI_ON = re.compile(
    r"(?:"
    r"\b(?:turn\s+on|switch\s+on|enable|activate)\s+(?:the\s+)?(?:wi-?fi|wifi|wireless)\b|"
    r"\b(?:wi-?fi|wifi|wireless)\s+(?:on|enabled|enable)\b|"
    r"\bon\s+(?:the\s+)?(?:wi-?fi|wifi|wireless)\b"
    r")"
)


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split()).strip(" \t\r\n.,!?\"'")


def match_command_intent(text: str) -> CommandIntent | None:
    """Returns a deterministic tool call for a small set of system commands."""
    norm = _normalize(text)
    if not norm:
        return None

    # Volume: relative commands must win before absolute/mute checks.
    if _VOLUME_UP.search(norm):
        return CommandIntent(
            tool_name="adjust_volume",
            arguments={"delta_percent": 10, "unmute": True},
            success_reply="Volume increased by 10 percent.",
            failure_reply="I could not increase the volume.",
        )
    if _VOLUME_DOWN.search(norm):
        return CommandIntent(
            tool_name="adjust_volume",
            arguments={"delta_percent": -10, "unmute": True},
            success_reply="Volume decreased by 10 percent.",
            failure_reply="I could not decrease the volume.",
        )

    absolute = _VOLUME_ABSOLUTE.search(norm)
    if absolute:
        raw = absolute.group(1) or absolute.group(2)
        if raw is not None:
            level = max(0, min(100, int(raw)))
            return CommandIntent(
                tool_name="set_volume",
                arguments={"percent": level},
                success_reply=f"Volume set to {level} percent.",
                failure_reply="I could not change the volume.",
            )

    if _UNMUTE.search(norm):
        return CommandIntent(
            tool_name="set_volume",
            arguments={"mute": False},
            success_reply="Audio unmuted.",
            failure_reply="I could not unmute the audio.",
        )
    if _MUTE.search(norm):
        return CommandIntent(
            tool_name="set_volume",
            arguments={"mute": True},
            success_reply="Audio muted.",
            failure_reply="I could not mute the audio.",
        )

    # Bluetooth: check "off" first so "turn off" never matches the "on" pattern.
    if _BLUETOOTH_OFF.search(norm):
        return CommandIntent(
            tool_name="set_bluetooth",
            arguments={"enabled": False},
            success_reply="Bluetooth is now off.",
            failure_reply="I could not turn Bluetooth off.",
        )
    if _BLUETOOTH_ON.search(norm):
        return CommandIntent(
            tool_name="set_bluetooth",
            arguments={"enabled": True},
            success_reply="Bluetooth is now on.",
            failure_reply="I could not turn Bluetooth on.",
        )

    if _WIFI_OFF.search(norm):
        return CommandIntent(
            tool_name="set_wifi",
            arguments={"enabled": False},
            success_reply="Wi-Fi is now off.",
            failure_reply="I could not turn Wi-Fi off.",
        )
    if _WIFI_ON.search(norm):
        return CommandIntent(
            tool_name="set_wifi",
            arguments={"enabled": True},
            success_reply="Wi-Fi is now on.",
            failure_reply="I could not turn Wi-Fi on.",
        )

    return None
