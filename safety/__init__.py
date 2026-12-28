"""Permission tiers, confirmation state machine, kill switch, and gated execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from safety.gate import GatedToolExecutor, PermissionGate
    from safety.kill_switch import KillSwitch
    from safety.tiers import (
        ConfirmationOutcome,
        ConfirmationPrompt,
        ConfirmationProvider,
        ConfirmationState,
        ConfirmationStateMachine,
        PermissionTier,
        TextConfirmationProvider,
        tier_rank,
    )

__all__ = [
    "ConfirmationOutcome",
    "ConfirmationPrompt",
    "ConfirmationProvider",
    "ConfirmationState",
    "ConfirmationStateMachine",
    "GatedToolExecutor",
    "KillSwitch",
    "PermissionGate",
    "PermissionTier",
    "TextConfirmationProvider",
    "tier_rank",
]


def __getattr__(name: str) -> Any:
    if name in {
        "ConfirmationOutcome",
        "ConfirmationPrompt",
        "ConfirmationProvider",
        "ConfirmationState",
        "ConfirmationStateMachine",
        "PermissionTier",
        "TextConfirmationProvider",
        "tier_rank",
    }:
        from safety import tiers

        return getattr(tiers, name)
    if name in {"GatedToolExecutor", "PermissionGate"}:
        from safety import gate

        return getattr(gate, name)
    if name == "KillSwitch":
        from safety import kill_switch

        return kill_switch.KillSwitch
    raise AttributeError(f"module 'safety' has no attribute {name!r}")
