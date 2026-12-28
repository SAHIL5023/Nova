"""Unit tests for the 15s confirmation state machine and kill switch."""

from __future__ import annotations

import asyncio

from safety.kill_switch import KillSwitch
from safety.tiers import (
    ConfirmationPrompt,
    ConfirmationState,
    ConfirmationStateMachine,
    TextConfirmationProvider,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_confirmation_sm_affirmative_negative_and_ambiguous() -> None:
    clock = _FakeClock()
    prompt = ConfirmationPrompt(
        action_summary="toggle wifi off",
        tool_name="set_wifi",
        targets=("Wi-Fi",),
        timeout_s=15.0,
    )

    sm = ConfirmationStateMachine(clock=clock)
    sm.begin(prompt)
    assert sm.state == ConfirmationState.AWAITING_CONFIRMATION
    assert sm.handle_utterance("maybe later") == "ambiguous"
    assert sm.state == ConfirmationState.AWAITING_CONFIRMATION
    clock.advance(5.0)
    assert sm.handle_utterance("Yes, confirm" if False else "confirm") == "confirmed"
    assert sm.state == ConfirmationState.CONFIRMED

    sm2 = ConfirmationStateMachine(clock=clock)
    sm2.begin(prompt)
    assert sm2.handle_utterance("no") == "denied"
    assert sm2.state == ConfirmationState.DENIED


def test_confirmation_sm_expires_after_15_seconds() -> None:
    clock = _FakeClock()
    prompt = ConfirmationPrompt(
        action_summary="delete file",
        tool_name="delete_file",
        targets=("draft.txt",),
        timeout_s=15.0,
    )
    sm = ConfirmationStateMachine(clock=clock)
    sm.begin(prompt)
    clock.advance(15.01)
    assert sm.handle_utterance("yes") == "timeout"
    assert sm.state == ConfirmationState.EXPIRED


async def test_text_confirmation_provider_timeout_and_kill_switch() -> None:
    prompt = ConfirmationPrompt(
        action_summary="sleep workstation",
        tool_name="sleep_workstation",
        targets=("PC",),
        timeout_s=0.05,
    )
    outputs: list[str] = []

    def _slow_input(_prompt: str) -> str:
        import time

        time.sleep(0.25)
        return "yes"

    provider = TextConfirmationProvider(input_fn=_slow_input, output_fn=outputs.append)
    outcome = await provider.request_confirmation(prompt, asyncio.Event())
    assert outcome == "timeout"

    # Now test kill switch cancellation during confirmation.
    cancel = asyncio.Event()
    ks = KillSwitch()
    ks.bind_turn(asyncio.get_running_loop(), cancel)
    long_prompt = ConfirmationPrompt(
        action_summary="lock workstation",
        tool_name="lock_workstation",
        targets=("PC",),
        timeout_s=5.0,
    )
    task = asyncio.create_task(provider.request_confirmation(long_prompt, cancel))
    await asyncio.sleep(0.02)
    ks.trigger("hotkey:pynput")
    outcome_cancelled = await task
    assert outcome_cancelled == "cancelled"
