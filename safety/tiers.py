"""Permission tiers and deterministic 15s confirmation state machine."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
import re
import time
from typing import Callable, Literal, Protocol

ConfirmationOutcome = Literal["confirmed", "denied", "timeout", "cancelled"]

_AFFIRMATIVE_PHRASES = frozenset(
    {
        "yes",
        "y",
        "yeah",
        "yep",
        "confirm",
        "confirmed",
        "proceed",
        "do it",
        "go ahead",
        "ok",
        "okay",
        "approve",
        "approved",
    }
)
_NEGATIVE_PHRASES = frozenset(
    {
        "no",
        "n",
        "nope",
        "cancel",
        "abort",
        "stop",
        "deny",
        "denied",
        "dont",
        "do not",
        "never mind",
        "nevermind",
    }
)


class PermissionTier(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    DESTRUCTIVE = "DESTRUCTIVE"


def tier_rank(tier: PermissionTier) -> int:
    return {
        PermissionTier.READ: 0,
        PermissionTier.WRITE: 1,
        PermissionTier.DESTRUCTIVE: 2,
    }[tier]


def max_tier(a: PermissionTier, b: PermissionTier) -> PermissionTier:
    return a if tier_rank(a) >= tier_rank(b) else b


class ConfirmationState(str, Enum):
    IDLE = "IDLE"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    CONFIRMED = "CONFIRMED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class ConfirmationPrompt:
    action_summary: str
    tool_name: str
    targets: tuple[str, ...]
    timeout_s: float = 15.0

    def format_spoken_prompt(self) -> str:
        target_part = f" on {', '.join(self.targets)}" if self.targets else ""
        return (
            f"Confirm destructive action: {self.action_summary}{target_part}. "
            f"Say yes or confirm within {int(self.timeout_s)} seconds to proceed, or no to cancel."
        )


class ConfirmationStateMachine:
    """Explicit state machine enforcing 15s timeout and exact confirmation phrases."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.state: ConfirmationState = ConfirmationState.IDLE
        self.prompt: ConfirmationPrompt | None = None
        self.expires_at: float | None = None

    def begin(self, prompt: ConfirmationPrompt) -> None:
        self.prompt = prompt
        self.state = ConfirmationState.AWAITING_CONFIRMATION
        self.expires_at = self._clock() + prompt.timeout_s

    def remaining_seconds(self) -> float:
        if self.expires_at is None:
            return 0.0
        return max(0.0, self.expires_at - self._clock())

    def check_timeout(self) -> bool:
        if (
            self.state == ConfirmationState.AWAITING_CONFIRMATION
            and self.expires_at is not None
            and self._clock() >= self.expires_at
        ):
            self.state = ConfirmationState.EXPIRED
            return True
        return self.state == ConfirmationState.EXPIRED

    def cancel(self) -> None:
        if self.state == ConfirmationState.AWAITING_CONFIRMATION:
            self.state = ConfirmationState.CANCELLED

    def handle_utterance(
        self, raw_text: str
    ) -> Literal["confirmed", "denied", "timeout", "cancelled", "ambiguous"]:
        if self.state == ConfirmationState.CANCELLED:
            return "cancelled"
        if self.check_timeout():
            return "timeout"
        if self.state != ConfirmationState.AWAITING_CONFIRMATION:
            return "denied"

        normalized = re.sub(r"[^\w\s]", "", raw_text.lower()).strip()
        normalized = " ".join(normalized.split())

        if normalized in _AFFIRMATIVE_PHRASES:
            self.state = ConfirmationState.CONFIRMED
            return "confirmed"
        if normalized in _NEGATIVE_PHRASES:
            self.state = ConfirmationState.DENIED
            return "denied"
        return "ambiguous"


class ConfirmationProvider(Protocol):
    async def request_confirmation(
        self,
        prompt: ConfirmationPrompt,
        cancel_event: asyncio.Event,
    ) -> ConfirmationOutcome: ...


class TextConfirmationProvider:
    """Interactive stdin/stdout confirmation provider for --text mode."""

    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._input_fn = input_fn
        self._output_fn = output_fn
        self._clock = clock

    async def request_confirmation(
        self,
        prompt: ConfirmationPrompt,
        cancel_event: asyncio.Event,
    ) -> ConfirmationOutcome:
        if cancel_event.is_set():
            return "cancelled"

        sm = ConfirmationStateMachine(clock=self._clock)
        sm.begin(prompt)
        self._output_fn(f"[CONFIRMATION REQUIRED] {prompt.format_spoken_prompt()}")

        while sm.state == ConfirmationState.AWAITING_CONFIRMATION:
            if cancel_event.is_set():
                sm.cancel()
                return "cancelled"
            remaining = sm.remaining_seconds()
            if remaining <= 0:
                sm.check_timeout()
                self._output_fn("[CONFIRMATION TIMEOUT] No answer within 15s; cancelled.")
                return "timeout"

            input_task = asyncio.create_task(asyncio.to_thread(self._input_fn, "Confirm [yes/no]> "))
            cancel_task = asyncio.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {input_task, cancel_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()

            if cancel_event.is_set() or cancel_task in done:
                sm.cancel()
                return "cancelled"
            if input_task not in done:
                sm.check_timeout()
                self._output_fn("[CONFIRMATION TIMEOUT] Timed out; action cancelled.")
                return "timeout"

            try:
                answer = input_task.result()
            except (EOFError, KeyboardInterrupt):
                sm.cancel()
                return "cancelled"

            outcome = sm.handle_utterance(answer)
            if outcome in {"confirmed", "denied", "timeout", "cancelled"}:
                return outcome
            self._output_fn("Please answer 'yes'/'confirm' or 'no'/'cancel'.")

        return "denied"
