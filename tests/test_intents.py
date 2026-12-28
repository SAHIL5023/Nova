"""Unit tests for deterministic system-command intent routing."""

from __future__ import annotations

from intents import match_command_intent


def test_volume_up_and_down_use_relative_adjustments() -> None:
    up = match_command_intent("volume up")
    assert up is not None
    assert up.tool_name == "adjust_volume"
    assert up.arguments == {"delta_percent": 10, "unmute": True}

    down = match_command_intent("turn it down")
    assert down is not None
    assert down.tool_name == "adjust_volume"
    assert down.arguments["delta_percent"] == -10

    louder = match_command_intent("make it louder")
    assert louder is not None
    assert louder.arguments["delta_percent"] == 10


def test_absolute_volume_mute_and_unmute() -> None:
    absolute = match_command_intent("set the volume to 40 percent")
    assert absolute is not None
    assert absolute.tool_name == "set_volume"
    assert absolute.arguments == {"percent": 40}

    mute = match_command_intent("mute the audio")
    assert mute is not None
    assert mute.arguments == {"mute": True}

    unmute = match_command_intent("unmute the speaker")
    assert unmute is not None
    assert unmute.arguments == {"mute": False}


def test_bluetooth_on_phrases_enable_not_disable() -> None:
    for phrase in (
        "on the bluetooth",
        "turn on the bluetooth",
        "enable Bluetooth",
        "bluetooth on",
    ):
        intent = match_command_intent(phrase)
        assert intent is not None, phrase
        assert intent.tool_name == "set_bluetooth", phrase
        assert intent.arguments == {"enabled": True}, phrase

    for phrase in (
        "off the bluetooth",
        "turn off the bluetooth",
        "disable Bluetooth",
        "bluetooth off",
    ):
        intent = match_command_intent(phrase)
        assert intent is not None, phrase
        assert intent.tool_name == "set_bluetooth", phrase
        assert intent.arguments == {"enabled": False}, phrase


def test_wifi_on_off_phrases() -> None:
    on = match_command_intent("turn on Wi-Fi")
    assert on is not None
    assert (on.tool_name, on.arguments) == ("set_wifi", {"enabled": True})

    off = match_command_intent("turn off the wifi")
    assert off is not None
    assert (off.tool_name, off.arguments) == ("set_wifi", {"enabled": False})


def test_non_system_commands_are_not_fast_routed() -> None:
    assert match_command_intent("open chrome") is None
    assert match_command_intent("what is the weather today") is None
