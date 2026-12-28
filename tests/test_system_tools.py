"""Unit tests for relative volume adjustment and system tool registration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools


class _VolumeAdapter:
    def __init__(self, percent: int = 50, muted: bool = True) -> None:
        self.percent = percent
        self.muted = muted
        self.calls: list[tuple[int | None, bool | None]] = []

    def get_volume(self) -> tuple[int, bool]:
        return self.percent, self.muted

    def set_volume(
        self, percent: int | None = None, mute: bool | None = None
    ) -> tuple[int, bool]:
        self.calls.append((percent, mute))
        if percent is not None:
            self.percent = max(0, min(100, percent))
        if mute is not None:
            self.muted = mute
        return self.percent, self.muted


async def test_adjust_volume_uses_relative_delta_and_unmutes() -> None:
    adapter = _VolumeAdapter(percent=50, muted=True)
    registry = ToolRegistry()
    register_system_tools(registry, adapter)  # type: ignore[arg-type]

    spec = registry.get("adjust_volume")
    assert spec is not None
    result = await spec.handler({"delta_percent": 10})
    assert result.ok is True
    assert adapter.percent == 60
    assert adapter.muted is False
    assert result.data["previous_percent"] == 50
    assert result.data["volume_percent"] == 60

    result = await spec.handler({"delta_percent": -20})
    assert result.data["volume_percent"] == 40

    result = await spec.handler({"delta_percent": 100})
    assert result.data["volume_percent"] == 100


async def test_adjust_volume_clamps_at_zero() -> None:
    adapter = _VolumeAdapter(percent=5, muted=False)
    registry = ToolRegistry()
    register_system_tools(registry, adapter)  # type: ignore[arg-type]
    spec = registry.get("adjust_volume")
    assert spec is not None

    result = await spec.handler({"delta_percent": -20})
    assert result.ok is True
    assert result.data["volume_percent"] == 0


async def test_take_screenshot_saves_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeImage:
        size = (1920, 1080)

        def save(self, path: Path, fmt: str) -> None:
            Path(path).write_bytes(b"fake-png")

    def _fake_grab(*, all_screens: bool = True) -> _FakeImage:
        assert all_screens is True
        return _FakeImage()

    adapter = _VolumeAdapter()
    registry = ToolRegistry()
    register_system_tools(registry, adapter)  # type: ignore[arg-type]
    spec = registry.get("take_screenshot")
    assert spec is not None

    monkeypatch.setattr("tools.system_tools._screenshot_directory", lambda: tmp_path)
    monkeypatch.setattr("PIL.ImageGrab.grab", _fake_grab)
    result = await spec.handler({})
    assert result.ok is True
    saved = Path(result.data["path"])
    assert saved.parent == tmp_path
    assert saved.suffix == ".png"
    assert saved.read_bytes() == b"fake-png"
    assert result.data["width"] == 1920
    assert result.data["height"] == 1080
