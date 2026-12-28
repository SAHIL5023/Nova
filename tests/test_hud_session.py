"""Unit tests for HUD bridge messaging, confirmations, and CLI flags (no Tk window)."""

from __future__ import annotations

import asyncio

from assistant import parse_args
from hud import HudBridge
from hud_session import HudConfirmationProvider
from safety.tiers import ConfirmationPrompt


def test_parse_args_supports_gui_text_and_gemini_backend() -> None:
    args = parse_args(["--gui", "--text", "--backend", "gemini", "--dry-run"])
    assert args.gui is True
    assert args.text is True
    assert args.backend == "gemini"
    assert args.dry_run is True


def test_parse_args_supports_no_wake() -> None:
    assert parse_args(["--no-wake"]).no_wake is True


def test_hud_bridge_events_commands_and_mute_sentinels() -> None:
    bridge = HudBridge()
    bridge.set_state("LISTENING", "ready")
    bridge.log("YOU", "hello", "user")
    bridge.set_active_tool("launch_app", "notepad", "RUNNING")

    events = bridge.drain()
    assert events[0] == ("state", ("LISTENING", "ready"))
    assert ("log", ("YOU", "hello", "user")) in events
    assert ("tool", ("launch_app", "notepad", "RUNNING")) in events

    loop = asyncio.new_event_loop()
    commands: asyncio.Queue[str] = asyncio.Queue()
    try:
        bridge.bind_asyncio(loop, commands)
        bridge.submit_text_command("  check battery  ")
        assert loop.run_until_complete(asyncio.wait_for(commands.get(), 1.0)) == "check battery"

        bridge.set_muted(False)
        assert loop.run_until_complete(asyncio.wait_for(commands.get(), 1.0)) == "__RESUME__"
    finally:
        loop.close()


async def test_hud_confirmation_provider_confirm_timeout_and_cancel() -> None:
    bridge = HudBridge()
    bridge.bind_asyncio(asyncio.get_running_loop(), asyncio.Queue())
    provider = HudConfirmationProvider(bridge)

    prompt = ConfirmationPrompt(
        action_summary="delete a file",
        tool_name="delete_file",
        targets=("Desktop/old.txt",),
        timeout_s=1.0,
    )
    task = asyncio.create_task(provider.request_confirmation(prompt, asyncio.Event()))
    await asyncio.sleep(0)
    events = bridge.drain()
    assert events and events[0][0] == "confirm"
    _message, future, _timeout = events[0][1]
    future.set_result(True)
    assert await task == "confirmed"

    short_prompt = ConfirmationPrompt(
        action_summary="delete a file",
        tool_name="delete_file",
        targets=("Desktop/old.txt",),
        timeout_s=0.05,
    )
    assert await provider.request_confirmation(short_prompt, asyncio.Event()) == "timeout"

    cancelled = asyncio.Event()
    cancelled.set()
    assert (
        await provider.request_confirmation(prompt, cancelled) == "cancelled"
    )
