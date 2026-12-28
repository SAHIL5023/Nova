"""OS-agnostic adapter interface and Windows 11 implementation."""

from adapters.base import (
    AppMatch,
    BatteryStatus,
    DesktopAdapter,
    FileSearchHit,
    PathAccessError,
    WindowInfo,
)

__all__ = [
    "AppMatch",
    "BatteryStatus",
    "DesktopAdapter",
    "FileSearchHit",
    "PathAccessError",
    "WindowInfo",
]
