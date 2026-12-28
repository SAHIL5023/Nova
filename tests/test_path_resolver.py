"""Unit tests for sandboxed path resolution, dot-dot, symlink, and Windows junction escapes."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from adapters.base import PathAccessError
from adapters.windows import WindowsDesktopAdapter


def _make_adapter(tmp_path: Path) -> tuple[WindowsDesktopAdapter, Path, Path, Path]:
    docs = tmp_path / "Documents"
    dl = tmp_path / "Downloads"
    outside = tmp_path / "OutsideSecret"
    docs.mkdir()
    dl.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret", encoding="utf-8")
    with patch.object(WindowsDesktopAdapter, "refresh_app_index", return_value=0):
        adapter = WindowsDesktopAdapter(allowed_roots=(docs, dl))
    return adapter, docs, dl, outside


def test_allows_paths_inside_roots(tmp_path: Path) -> None:
    adapter, docs, dl, _ = _make_adapter(tmp_path)
    p1 = adapter.resolve_sandboxed_path("Documents/notes.txt")
    assert p1 == (docs / "notes.txt").resolve(strict=False)

    p2 = adapter.resolve_sandboxed_path(str(dl / "report.pdf"))
    assert p2 == (dl / "report.pdf").resolve(strict=False)


def test_rejects_dotdot_and_outside_absolute_paths(tmp_path: Path) -> None:
    adapter, docs, _dl, outside = _make_adapter(tmp_path)

    with pytest.raises(PathAccessError):
        adapter.resolve_sandboxed_path("Documents/../../OutsideSecret/secret.txt")

    with pytest.raises(PathAccessError):
        adapter.resolve_sandboxed_path(str(docs / ".." / "OutsideSecret" / "secret.txt"))

    with pytest.raises(PathAccessError):
        adapter.resolve_sandboxed_path(str(outside / "secret.txt"))

    with pytest.raises(PathAccessError):
        adapter.resolve_sandboxed_path(r"C:\Windows\System32\drivers\etc\hosts")

    with pytest.raises(PathAccessError):
        adapter.resolve_sandboxed_path("Documents/bad\x00file.txt")


def test_rejects_windows_junction_escape(tmp_path: Path) -> None:
    adapter, docs, _dl, outside = _make_adapter(tmp_path)
    junction_path = docs / "link_out"

    # Try real NTFS junction first (works in standard Windows user shells; sandbox temp may restrict).
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction_path), str(outside)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        with pytest.raises(PathAccessError):
            adapter.resolve_sandboxed_path(str(junction_path / "secret.txt"))
        with pytest.raises(PathAccessError):
            adapter.resolve_sandboxed_path(str(junction_path / "new_escape.txt"))
        hits = adapter.search_files("secret", root=docs, content_search=False)
        assert all("OutsideSecret" not in str(h.path) for h in hits)
        return

    # Fallback deterministic simulation if sandbox disallows mklink /J in %TEMP%:
    junction_path.mkdir()
    orig_resolve = Path.resolve

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == junction_path or str(self).startswith(str(junction_path) + os.sep):
            rel = self.relative_to(junction_path)
            return outside / rel
        return orig_resolve(self, strict=strict)

    with (
        patch("adapters.windows._is_reparse_or_junction", side_effect=lambda p: p == junction_path),
        patch.object(Path, "resolve", _mock_resolve),
    ):
        with pytest.raises(PathAccessError):
            adapter.resolve_sandboxed_path(str(junction_path / "secret.txt"))
        with pytest.raises(PathAccessError):
            adapter.resolve_sandboxed_path(str(junction_path / "new_escape.txt"))


def test_rejects_symlink_escape(tmp_path: Path) -> None:
    adapter, docs, _dl, outside = _make_adapter(tmp_path)
    symlink_path = docs / "sym_out"
    created = False
    try:
        os.symlink(outside, symlink_path, target_is_directory=True)
        created = True
    except OSError:
        symlink_path.mkdir()

    if created:
        with pytest.raises(PathAccessError):
            adapter.resolve_sandboxed_path(str(symlink_path / "secret.txt"))
        return

    orig_resolve = Path.resolve

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == symlink_path or str(self).startswith(str(symlink_path) + os.sep):
            rel = self.relative_to(symlink_path)
            return outside / rel
        return orig_resolve(self, strict=strict)

    with (
        patch.object(Path, "is_symlink", side_effect=lambda p=None: False),
        patch("adapters.windows._is_reparse_or_junction", side_effect=lambda p: p == symlink_path),
        patch.object(Path, "resolve", _mock_resolve),
    ):
        with pytest.raises(PathAccessError):
            adapter.resolve_sandboxed_path(str(symlink_path / "secret.txt"))
