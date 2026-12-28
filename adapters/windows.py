"""Windows 11 implementation of DesktopAdapter."""

from __future__ import annotations

import contextlib
import ctypes
import difflib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Iterator
import urllib.parse
import winreg

import keyring
import psutil
import pyperclip
import win32clipboard
import win32con
import win32gui
import win32process
from winotify import Notification

from adapters.base import (
    AppMatch,
    BatteryStatus,
    FileSearchHit,
    PathAccessError,
    UIElementInfo,
    WindowInfo,
)

try:
    import pythoncom
    import win32com.client
except ImportError:  # pragma: no cover
    pythoncom = None
    win32com = None

_PROTECTED_PROCESSES = frozenset(
    {
        "csrss.exe",
        "dwm.exe",
        "explorer.exe",
        "lsass.exe",
        "services.exe",
        "smss.exe",
        "svchost.exe",
        "system",
        "wininit.exe",
        "winlogon.exe",
    }
)

# Common speech-to-text mishearings and shorthand -> installed app name.
_APP_ALIASES: dict[str, str] = {
    "crome": "chrome",
    "chrom": "chrome",
    "chorme": "chrome",
    "chrome browser": "chrome",
    "google chrome": "chrome",
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "vs-code": "visual studio code",
    "code editor": "visual studio code",
    "notepad plus plus": "notepad++",
    "word": "microsoft word",
    "excel": "microsoft excel",
    "powerpoint": "microsoft powerpoint",
    "edge": "microsoft edge",
    "browser": "microsoft edge",
    "file manager": "file explorer",
    "cmd prompt": "command prompt",
    "term": "windows terminal",
    "whatapp": "whatsapp",
    "whats app": "whatsapp",
    "watsapp": "whatsapp",
    "what's app": "whatsapp",
}

_APP_FILLER_PREFIXES = ("open ", "launch ", "start ", "run ", "please ")
_APP_FILLER_SUFFIXES = (" app", " application", " please")


def _normalize_app_query(query: str) -> str:
    norm = " ".join(query.strip().lower().split())
    norm = norm.strip(" \t\r\n.,!?\"'")
    changed = True
    while changed:
        changed = False
        for prefix in _APP_FILLER_PREFIXES:
            if norm.startswith(prefix):
                norm = norm[len(prefix) :].strip()
                changed = True
        for suffix in _APP_FILLER_SUFFIXES:
            if norm.endswith(suffix):
                norm = norm[: -len(suffix)].strip()
                changed = True
    return norm


_KNOWN_APP_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "notepad": ("Notepad", ("notepad.exe",)),
    "calculator": ("Calculator", ("calc.exe",)),
    "calc": ("Calculator", ("calc.exe",)),
    "paint": ("Paint", ("mspaint.exe",)),
    "cmd": ("Command Prompt", ("cmd.exe",)),
    "command prompt": ("Command Prompt", ("cmd.exe",)),
    "powershell": ("Windows PowerShell", ("powershell.exe",)),
    "terminal": ("Windows Terminal", ("wt.exe",)),
    "windows terminal": ("Windows Terminal", ("wt.exe",)),
    "file explorer": ("File Explorer", ("explorer.exe",)),
    "explorer": ("File Explorer", ("explorer.exe",)),
    "task manager": ("Task Manager", ("taskmgr.exe",)),
    "settings": ("Windows Settings", ("explorer.exe", "ms-settings:")),
}

_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


@contextlib.contextmanager
def _com_initialized() -> Iterator[None]:
    did_init = False
    if pythoncom is not None:
        try:
            pythoncom.CoInitialize()
            did_init = True
        except Exception:
            did_init = False
    try:
        yield
    finally:
        if did_init and pythoncom is not None:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass


def _is_reparse_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    if callable(is_junction):
        try:
            if is_junction(path):
                return True
        except OSError:
            pass
    try:
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return False


def _read_known_folder(reg_name: str, fallback: Path) -> Path:
    try:
        key_path = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            raw_val, _ = winreg.QueryValueEx(key, reg_name)
        candidate = Path(os.path.expandvars(str(raw_val))).expanduser().resolve(strict=False)
        return candidate
    except OSError:
        return fallback.expanduser().resolve(strict=False)


def default_windows_roots() -> tuple[Path, ...]:
    home = Path.home()
    return (
        _read_known_folder("Personal", home / "Documents"),
        _read_known_folder("{374DE290-123F-4565-9164-39C4925E467B}", home / "Downloads"),
        _read_known_folder("Desktop", home / "Desktop"),
    )


class WindowsDesktopAdapter:
    """Concrete Windows 11 adapter isolating Win32, COM, pycaw, WMI, and PowerShell."""

    def __init__(
        self,
        *,
        allowed_roots: tuple[Path, ...] | None = None,
        ripgrep_bin: str = "rg",
        powershell_exe: str = "powershell.exe",
        app_name: str = "Nova",
        max_search_results: int = 50,
    ) -> None:
        roots = allowed_roots if allowed_roots is not None else default_windows_roots()
        self._roots: tuple[Path, ...] = tuple(
            r.expanduser().resolve(strict=False) for r in roots
        )
        self._ripgrep_bin = ripgrep_bin
        self._powershell_exe = powershell_exe
        self._app_name = app_name
        self._max_search_results = max_search_results
        self._app_index: dict[str, AppMatch] = {}
        self._shortcut_paths: dict[str, tuple[str, Path]] = {}
        self.refresh_app_index()

    # ------------------------------------------------------------------
    # Apps & Windows
    # ------------------------------------------------------------------
    def _resolve_shortcut_argv(self, lnk_path: Path) -> tuple[str, ...] | None:
        if pythoncom is not None:
            try:
                from win32com.shell import shell  # type: ignore[import-not-found]

                with _com_initialized():
                    link = pythoncom.CoCreateInstance(
                        shell.CLSID_ShellLink,
                        None,
                        pythoncom.CLSCTX_INPROC_SERVER,
                        shell.IID_IShellLink,
                    )
                    link.QueryInterface(pythoncom.IID_IPersistFile).Load(str(lnk_path))
                    target, _ = link.GetPath(shell.SLGP_UNCPRIORITY)
                    args_str = link.GetArguments() or ""
                    target_str = str(target or "").strip()
                    if target_str and Path(target_str).exists():
                        extra = (
                            tuple(shlex.split(str(args_str), posix=False))
                            if str(args_str).strip()
                            else ()
                        )
                        return (target_str, *extra)
            except Exception:
                pass
        return ("explorer.exe", str(lnk_path))

    def _index_app_paths_registry(self) -> None:
        subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, subkey) as root_key:
                    count = winreg.QueryInfoKey(root_key)[0]
                    for i in range(count):
                        try:
                            name = winreg.EnumKey(root_key, i)
                            with winreg.OpenKey(root_key, name) as app_key:
                                val, _ = winreg.QueryValueEx(app_key, "")
                            exe = Path(os.path.expandvars(str(val).strip().strip('"')))
                            if exe.is_file():
                                stem = Path(name).stem.lower()
                                self._app_index.setdefault(
                                    stem,
                                    AppMatch(
                                        name=Path(name).stem,
                                        launch_argv=(str(exe),),
                                        source="app_paths",
                                    ),
                                )
                        except OSError:
                            continue
            except OSError:
                continue

    def _index_start_menu(self) -> None:
        menu_roots = [
            Path(os.path.expandvars(r"%AppData%\Microsoft\Windows\Start Menu\Programs")),
            Path(os.path.expandvars(r"%ProgramData%\Microsoft\Windows\Start Menu\Programs")),
        ]
        for root in menu_roots:
            try:
                if not root.is_dir():
                    continue
                for dirpath, _dirnames, filenames in os.walk(
                    root, followlinks=False, onerror=lambda _err: None
                ):
                    for fname in filenames:
                        if not fname.lower().endswith(".lnk"):
                            continue
                        lnk = Path(dirpath) / fname
                        stem = lnk.stem.strip()
                        key = stem.lower()
                        if key and key not in self._app_index and key not in self._shortcut_paths:
                            self._shortcut_paths[key] = (stem, lnk)
            except OSError:
                continue

    def _materialize_shortcut(self, key: str) -> AppMatch | None:
        entry = self._shortcut_paths.get(key)
        if entry is None:
            return None
        stem, lnk = entry
        argv = self._resolve_shortcut_argv(lnk)
        if not argv:
            return None
        match = AppMatch(name=stem, launch_argv=argv, source="start_menu")
        self._app_index[key] = match
        return match

    def _index_uwp_apps(self) -> None:
        try:
            res = subprocess.run(
                [
                    self._powershell_exe,
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return
            parsed = json.loads(res.stdout.strip())
            items = parsed if isinstance(parsed, list) else [parsed]
            for item in items:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("Name") or "").strip()
                app_id = str(item.get("AppID") or "").strip()
                if not name or not app_id or "!" not in app_id:
                    continue
                key = name.lower()
                self._app_index.setdefault(
                    key,
                    AppMatch(
                        name=name,
                        launch_argv=("explorer.exe", f"shell:AppsFolder\\{app_id}"),
                        source="start_menu",
                    ),
                )
        except Exception:
            return

    def refresh_app_index(self) -> int:
        self._app_index.clear()
        self._shortcut_paths.clear()
        for alias, (label, argv) in _KNOWN_APP_SPECS.items():
            resolved_exe = shutil.which(argv[0])
            final_argv = (resolved_exe, *argv[1:]) if resolved_exe else argv
            self._app_index[alias] = AppMatch(
                name=label, launch_argv=final_argv, source="known"
            )
        self._index_app_paths_registry()
        self._index_start_menu()
        self._index_uwp_apps()
        if "whatsapp" not in self._app_index:
            self._app_index["whatsapp"] = AppMatch(
                name="WhatsApp",
                launch_argv=("explorer.exe", "whatsapp:"),
                source="known",
            )
        return len(self._app_index) + len(self._shortcut_paths)

    def find_app(self, query: str) -> tuple[AppMatch | None, list[AppMatch]]:
        norm = _normalize_app_query(query)
        if not norm:
            return None, []

        all_keys = [*self._app_index, *self._shortcut_paths]

        # Resolve common mishearings/shorthand (e.g. "crome" -> "chrome"), but
        # only when the resolved app exists. Otherwise keep the spoken name so
        # fuzzy matching cannot silently launch an unrelated browser/app.
        original_norm = norm
        seen_aliases: set[str] = set()
        while norm in _APP_ALIASES and norm not in seen_aliases:
            seen_aliases.add(norm)
            mapped = _APP_ALIASES[norm]
            if mapped == norm:
                break
            norm = mapped
        if norm != original_norm:
            target_tokens = set(norm.split())
            target_exists = any(
                norm == key
                or target_tokens <= set(key.split())
                or norm in key
                or key in norm
                for key in all_keys
            )
            if not target_exists:
                norm = original_norm

        if norm in self._app_index:
            exact = self._app_index[norm]
            return exact, [exact]
        if norm in self._shortcut_paths:
            resolved = self._materialize_shortcut(norm)
            if resolved is not None:
                return resolved, [resolved]

        # Also check exact PATH match if user passes e.g. "notepad.exe"
        which_hit = shutil.which(norm) or shutil.which(f"{norm}.exe")
        if which_hit:
            m = AppMatch(name=Path(which_hit).stem, launch_argv=(which_hit,), source="app_paths")
            return m, [m]

        query_tokens = set(norm.split())

        def _append_key(keys: list[str], key: str) -> None:
            if key not in keys:
                keys.append(key)

        # Token-aware matching: "chrome" matches "Google Chrome", but "word"
        # does not accidentally match "WordPad" when a better token match exists.
        token_keys: list[str] = []
        for key in all_keys:
            key_tokens = set(key.split())
            if not key_tokens or not query_tokens:
                continue
            if query_tokens <= key_tokens or key_tokens <= query_tokens:
                _append_key(token_keys, key)

        # Fuzzy spelling correction for single-token mishearings ("notpad").
        fuzzy_keys: list[str] = []
        if not token_keys and " " not in norm:
            token_pool = sorted({tok for key in all_keys for tok in key.split()})
            close_tokens = difflib.get_close_matches(norm, token_pool, n=8, cutoff=0.78)
            for key in all_keys:
                if any(tok in key.split() for tok in close_tokens):
                    _append_key(fuzzy_keys, key)
            if not fuzzy_keys:
                for key in difflib.get_close_matches(norm, all_keys, n=8, cutoff=0.78):
                    _append_key(fuzzy_keys, key)

        search_keys = token_keys or fuzzy_keys
        if not search_keys:
            for key in all_keys:
                if key.startswith(norm) or norm.startswith(key):
                    shorter, longer = sorted((len(norm), len(key)))
                    if shorter / max(longer, 1) >= 0.5:
                        _append_key(search_keys, key)
                elif len(norm) >= 5 and (norm in key or key in norm):
                    _append_key(search_keys, key)
        if not search_keys:
            for key in difflib.get_close_matches(norm, all_keys, n=8, cutoff=0.75):
                _append_key(search_keys, key)

        candidates: list[AppMatch] = []
        seen_argv: set[tuple[str, ...]] = set()
        for key in search_keys:
            if key in self._app_index:
                match = self._app_index[key]
            else:
                match = self._materialize_shortcut(key)
            if match is None or match.launch_argv in seen_argv:
                continue
            seen_argv.add(match.launch_argv)
            candidates.append(match)

        if len(candidates) == 1:
            return candidates[0], candidates
        return None, candidates

    def launch_argv(self, argv: list[str]) -> int:
        if not argv:
            raise ValueError("argv must not be empty")
        proc = subprocess.Popen(argv)
        return int(proc.pid)

    def list_windows(self, query: str | None = None) -> list[WindowInfo]:
        results: list[WindowInfo] = []
        q = query.strip().lower() if query else ""

        def _enum_cb(hwnd: int, _extra: Any) -> bool:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return True
            try:
                _tid, pid = win32process.GetWindowThreadProcessId(hwnd)
                proc_name = psutil.Process(pid).name() if pid else ""
            except Exception:
                pid = 0
                proc_name = ""
            if q and q not in title.lower() and q not in proc_name.lower():
                return True
            results.append(WindowInfo(hwnd=hwnd, pid=pid, process_name=proc_name, title=title))
            return True

        win32gui.EnumWindows(_enum_cb, None)
        return results

    def focus_window(self, hwnd: int) -> bool:
        if not win32gui.IsWindow(hwnd):
            return False
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        try:
            win32gui.SetForegroundWindow(hwnd)
            return True
        except Exception:
            try:
                win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
                ctypes.windll.user32.SwitchToThisWindow(hwnd, True)
                win32gui.SetForegroundWindow(hwnd)
                return True
            except Exception:
                try:
                    ctypes.windll.user32.SwitchToThisWindow(hwnd, True)
                    return True
                except Exception:
                    return False

    def close_window(self, hwnd: int) -> bool:
        if not win32gui.IsWindow(hwnd):
            return False
        _tid, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid == os.getpid():
            raise PermissionError("Refusing to close Nova's own process window.")
        try:
            proc_name = psutil.Process(pid).name().lower()
            if proc_name in _PROTECTED_PROCESSES:
                raise PermissionError(f"Refusing to close protected Windows process '{proc_name}'.")
        except psutil.NoSuchProcess:
            return False
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
        return True

    # ------------------------------------------------------------------
    # Sandboxed Filesystem
    # ------------------------------------------------------------------
    def allowed_roots(self) -> tuple[Path, ...]:
        return self._roots

    def _is_inside_roots(self, resolved_path: Path) -> bool:
        return any(resolved_path.is_relative_to(root) for root in self._roots)

    def _validate_ancestors(self, candidate: Path) -> None:
        """Verifies no existing ancestor junction or symlink resolves outside roots."""
        checks = [candidate, *candidate.parents]
        for ancestor in checks:
            if not ancestor.exists() and not _is_reparse_or_junction(ancestor):
                continue
            if _is_reparse_or_junction(ancestor):
                target = ancestor.resolve(strict=False)
                if not self._is_inside_roots(target):
                    raise PathAccessError(
                        f"Access denied: symlink or junction '{ancestor}' escapes allowed sandbox roots."
                    )

    def _pick_root_alias(self, cleaned: str) -> Path | None:
        lowered = cleaned.lower()
        root_names = {root.name.lower(): root for root in self._roots}
        for name, root in root_names.items():
            if lowered == name:
                return root
            prefix_slash = f"{name}/"
            prefix_back = f"{name}\\"
            if lowered.startswith((prefix_slash, prefix_back)):
                rel = cleaned[len(name) + 1 :].lstrip("/\\")
                return root / rel if rel else root
        return None

    def resolve_sandboxed_path(self, raw_path: str) -> Path:
        if "\x00" in raw_path:
            raise PathAccessError("Invalid path: null byte rejected.")
        cleaned = raw_path.strip().strip('"').strip("'")
        if not cleaned:
            raise PathAccessError("Path must not be empty.")

        aliased = self._pick_root_alias(cleaned)
        if aliased is not None:
            candidate = aliased
        else:
            expanded = Path(os.path.expandvars(cleaned)).expanduser()
            if expanded.is_absolute():
                candidate = expanded
            else:
                # Relative path: match first root where it exists, otherwise default to first root.
                candidate = self._roots[0] / expanded
                for root in self._roots:
                    probe = root / expanded
                    if probe.exists():
                        candidate = probe
                        break

        self._validate_ancestors(candidate)
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise PathAccessError(f"Invalid path '{raw_path}': {exc}") from exc

        if not self._is_inside_roots(resolved):
            roots_display = ", ".join(str(r) for r in self._roots)
            raise PathAccessError(
                f"Access denied: '{resolved}' is outside allowed roots ({roots_display})."
            )
        return resolved

    def path_exists(self, resolved_path: Path) -> bool:
        self._assert_resolved_in_roots(resolved_path)
        return resolved_path.exists()

    def _assert_resolved_in_roots(self, resolved_path: Path) -> Path:
        resolved = resolved_path.resolve(strict=False)
        if not self._is_inside_roots(resolved):
            raise PathAccessError(f"Access denied: '{resolved}' is outside allowed roots.")
        return resolved

    def list_dir(self, resolved_path: Path) -> list[tuple[str, bool]]:
        target = self._assert_resolved_in_roots(resolved_path)
        if not target.is_dir():
            raise NotADirectoryError(f"'{target}' is not a directory.")
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        return [(entry.name, entry.is_dir()) for entry in entries]

    def search_files(
        self, query: str, root: Path | None = None, content_search: bool = False
    ) -> list[FileSearchHit]:
        q = query.strip()
        if not q:
            return []
        search_roots = (
            (self._assert_resolved_in_roots(root),)
            if root is not None
            else tuple(r for r in self._roots if r.is_dir())
        )
        rg_exe = shutil.which(self._ripgrep_bin)
        if rg_exe:
            hits = self._search_with_ripgrep(rg_exe, q, search_roots, content_search)
            if hits is not None:
                return hits
        return self._search_python_fallback(q, search_roots, content_search)

    def _search_with_ripgrep(
        self,
        rg_exe: str,
        query: str,
        search_roots: tuple[Path, ...],
        content_search: bool,
    ) -> list[FileSearchHit] | None:
        if not search_roots:
            return []
        root_args = [str(r) for r in search_roots]
        hits: list[FileSearchHit] = []
        if content_search:
            argv = [
                rg_exe,
                "--no-heading",
                "--line-number",
                "--ignore-case",
                "--fixed-strings",
                "--max-count",
                "5",
                query,
                *root_args,
            ]
        else:
            argv = [rg_exe, "--files", *root_args]
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=10, check=False
            )
        except OSError:
            return None

        q_lower = query.lower()
        for line in proc.stdout.splitlines():
            if len(hits) >= self._max_search_results:
                break
            if content_search:
                # Windows paths start with C:\..., so split after drive prefix.
                m = re.match(r"^([A-Za-z]:[^:]+|[^:]+):(\d+):(.*)$", line)
                if not m:
                    continue
                raw_p, line_no, snippet = m.group(1), int(m.group(2)), m.group(3).strip()
                try:
                    safe_p = self.resolve_sandboxed_path(raw_p)
                except PathAccessError:
                    continue
                hits.append(FileSearchHit(path=safe_p, line_number=line_no, snippet=snippet[:200]))
            else:
                if q_lower in Path(line).name.lower():
                    try:
                        safe_p = self.resolve_sandboxed_path(line)
                    except PathAccessError:
                        continue
                    hits.append(FileSearchHit(path=safe_p))
        return hits

    def _search_python_fallback(
        self,
        query: str,
        search_roots: tuple[Path, ...],
        content_search: bool,
    ) -> list[FileSearchHit]:
        q_lower = query.lower()
        hits: list[FileSearchHit] = []
        for root in search_roots:
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                # Do not traverse into junctions/symlinks escaping roots.
                safe_dirs: list[str] = []
                for d in dirnames:
                    dp = Path(dirpath) / d
                    if _is_reparse_or_junction(dp):
                        if not self._is_inside_roots(dp.resolve(strict=False)):
                            continue
                    safe_dirs.append(d)
                dirnames[:] = safe_dirs

                for fname in filenames:
                    if len(hits) >= self._max_search_results:
                        return hits
                    fp = Path(dirpath) / fname
                    try:
                        safe_fp = self.resolve_sandboxed_path(str(fp))
                    except PathAccessError:
                        continue

                    if not content_search:
                        if q_lower in fname.lower():
                            hits.append(FileSearchHit(path=safe_fp))
                        continue

                    try:
                        if safe_fp.stat().st_size > 2_000_000:
                            continue
                        with safe_fp.open("r", encoding="utf-8", errors="ignore") as fh:
                            for idx, line in enumerate(fh, start=1):
                                if q_lower in line.lower():
                                    hits.append(
                                        FileSearchHit(
                                            path=safe_fp,
                                            line_number=idx,
                                            snippet=line.strip()[:200],
                                        )
                                    )
                                    break
                    except OSError:
                        continue
        return hits

    def read_file(self, resolved_path: Path, max_chars: int) -> str:
        target = self._assert_resolved_in_roots(resolved_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{target}'.")
        text = target.read_text(encoding="utf-8")
        if len(text) > max_chars:
            return text[:max_chars] + "\n...[truncated]"
        return text

    def write_file(self, resolved_path: Path, content: str, append: bool = False) -> None:
        target = self._assert_resolved_in_roots(resolved_path)
        self._validate_ancestors(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)

    def delete_file(self, resolved_path: Path) -> None:
        target = self._assert_resolved_in_roots(resolved_path)
        if _is_reparse_or_junction(target):
            raise PathAccessError("Refusing to delete a symlink or junction directly.")
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{target}'.")
        if target.is_dir():
            raise IsADirectoryError(f"Refusing to delete directory '{target}'.")
        target.unlink()

    def open_with_default_app(self, resolved_path: Path) -> None:
        target = self._assert_resolved_in_roots(resolved_path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: '{target}'.")
        os.startfile(str(target))  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # System Controls
    # ------------------------------------------------------------------
    def _get_endpoint_volume(self) -> Any:
        from comtypes import CLSCTX_ALL  # type: ignore[import-not-found]
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore[import-not-found]

        speakers = AudioUtilities.GetSpeakers()
        if hasattr(speakers, "EndpointVolume"):
            return speakers.EndpointVolume
        interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return interface.QueryInterface(IAudioEndpointVolume)

    def get_volume(self) -> tuple[int, bool]:
        with _com_initialized():
            vol = self._get_endpoint_volume()
            scalar = float(vol.GetMasterVolumeLevelScalar())
            muted = bool(vol.GetMute())
            return round(scalar * 100), muted

    def set_volume(
        self, percent: int | None = None, mute: bool | None = None
    ) -> tuple[int, bool]:
        with _com_initialized():
            vol = self._get_endpoint_volume()
            if percent is not None:
                clamped = max(0, min(100, int(percent)))
                vol.SetMasterVolumeLevelScalar(clamped / 100.0, None)
            if mute is not None:
                vol.SetMute(1 if mute else 0, None)
            scalar = float(vol.GetMasterVolumeLevelScalar())
            muted = bool(vol.GetMute())
            return round(scalar * 100), muted

    def get_brightness(self) -> int:
        import wmi  # type: ignore[import-not-found]

        with _com_initialized():
            conn = wmi.WMI(namespace="wmi")
            monitors = conn.WmiMonitorBrightness()
            if not monitors:
                raise RuntimeError("No WMI brightness-capable monitor found.")
            return int(monitors[0].CurrentBrightness)

    def set_brightness(self, percent: int) -> int:
        import wmi  # type: ignore[import-not-found]

        clamped = max(0, min(100, int(percent)))
        with _com_initialized():
            conn = wmi.WMI(namespace="wmi")
            methods = conn.WmiMonitorBrightnessMethods()
            if not methods:
                raise RuntimeError("No WMI brightness control methods available.")
            methods[0].WmiSetBrightness(clamped, 0)
        return clamped

    def get_battery(self) -> BatteryStatus:
        bat = psutil.sensors_battery()
        if bat is None:
            return BatteryStatus(percent=None, plugged_in=True, time_remaining_s=None)
        secs = None if bat.secsleft in (psutil.POWER_TIME_UNLIMITED, psutil.POWER_TIME_UNKNOWN) else int(bat.secsleft)
        return BatteryStatus(
            percent=int(round(bat.percent)),
            plugged_in=bool(bat.power_plugged),
            time_remaining_s=secs,
        )

    def lock_workstation(self) -> None:
        res = subprocess.run(
            ["rundll32.exe", "user32.dll,LockWorkStation"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or "LockWorkStation failed")

    def sleep_workstation(self) -> None:
        res = subprocess.run(
            ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or "SetSuspendState failed")

    def set_wifi(self, enabled: bool) -> str:
        verb = "Enable-NetAdapter" if enabled else "Disable-NetAdapter"
        script = (
            f"$a = Get-NetAdapter | Where-Object {{ $_.InterfaceDescription -match 'Wi-Fi|Wireless|WLAN' -or $_.Name -match 'Wi-Fi|WLAN' }} | Select-Object -First 1; "
            f"if (-not $a) {{ Write-Error 'No Wi-Fi adapter found'; exit 1 }}; "
            f"{verb} -Name $a.Name -Confirm:$false; "
            f"Write-Output ($a.Name + ' -> {'enabled' if enabled else 'disabled'}')"
        )
        code, out, err = self.run_powershell(script, [], timeout_s=15.0)
        if code != 0:
            raise RuntimeError(err or out or "Failed to toggle Wi-Fi adapter.")
        return out.strip() or f"Wi-Fi {'enabled' if enabled else 'disabled'}."

    def set_bluetooth(self, enabled: bool) -> str:
        action = "Enable-PnpDevice" if enabled else "Disable-PnpDevice"
        script = (
            f"$devs = Get-PnpDevice -Class Bluetooth -ErrorAction SilentlyContinue | Where-Object {{ $_.FriendlyName -match 'Bluetooth|Radio|Adapter' }}; "
            f"if (-not $devs) {{ Write-Error 'No Bluetooth adapter found'; exit 1 }}; "
            f"$devs | {action} -Confirm:$false; "
            f"Write-Output ('Bluetooth -> {'enabled' if enabled else 'disabled'}')"
        )
        code, out, err = self.run_powershell(script, [], timeout_s=15.0)
        if code != 0:
            raise RuntimeError(err or out or "Failed to toggle Bluetooth adapter (may require elevation).")
        return out.strip() or f"Bluetooth {'enabled' if enabled else 'disabled'}."

    # ------------------------------------------------------------------
    # Allowlisted PowerShell
    # ------------------------------------------------------------------
    def run_powershell(
        self, script_body: str, args: list[str], timeout_s: float
    ) -> tuple[int, str, str]:
        command_expr = f"& {{ {script_body} }}" if args else script_body
        argv = [
            self._powershell_exe,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command_expr,
            *args,
        ]
        res = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return int(res.returncode), res.stdout.strip(), res.stderr.strip()

    # ------------------------------------------------------------------
    # Clipboard, Notifications & Secrets
    # ------------------------------------------------------------------
    def read_clipboard(self) -> str:
        try:
            win32clipboard.OpenClipboard()
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                    data = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
                    return str(data or "")
                return ""
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            return str(pyperclip.paste() or "")

    def write_clipboard(self, text: str) -> None:
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            pyperclip.copy(text)

    def send_toast(self, title: str, message: str) -> None:
        toast = Notification(
            app_id=self._app_name,
            title=title,
            msg=message,
            duration="short",
        )
        toast.show()

    def get_secret(self, service: str, key: str) -> str | None:
        return keyring.get_password(service, key)

    def set_secret(self, service: str, key: str, value: str) -> None:
        keyring.set_password(service, key, value)

    def delete_secret(self, service: str, key: str) -> bool:
        try:
            keyring.delete_password(service, key)
            return True
        except keyring.errors.PasswordDeleteError:
            return False

    # ------------------------------------------------------------------
    # UI Automation & Desktop Messaging
    # ------------------------------------------------------------------
    def _resolve_uia_root(self, window_query: str | None) -> Any:
        import uiautomation as auto  # type: ignore[import-not-found]

        if window_query and window_query.strip():
            wins = self.list_windows(window_query.strip())
            if not wins:
                raise RuntimeError(f"No open window found matching '{window_query}'.")
            self.focus_window(wins[0].hwnd)
            time.sleep(0.2)
            ctrl = auto.ControlFromHandle(wins[0].hwnd)
            if ctrl is not None:
                return ctrl
        fg = auto.GetForegroundControl()
        if fg is None:
            raise RuntimeError("No active foreground window found.")
        return fg

    def _find_uia_control(
        self,
        root: Any,
        *,
        name: str | None = None,
        automation_id: str | None = None,
    ) -> Any | None:
        import uiautomation as auto  # type: ignore[import-not-found]

        name_l = name.strip().lower() if name else ""
        aid_l = automation_id.strip().lower() if automation_id else ""
        for walk_item in auto.WalkTree(root, getChildren=lambda c: c.GetChildren(), maxDepth=8):
            ctrl = walk_item[0] if isinstance(walk_item, tuple) else walk_item
            c_name = str(getattr(ctrl, "Name", "") or "").strip()
            c_aid = str(getattr(ctrl, "AutomationId", "") or "").strip()
            if aid_l and c_aid.lower() == aid_l:
                return ctrl
            if name_l and name_l in c_name.lower():
                return ctrl
        return None

    def inspect_ui(
        self, window_query: str | None = None, max_elements: int = 40
    ) -> list[UIElementInfo]:
        import uiautomation as auto  # type: ignore[import-not-found]

        elements: list[UIElementInfo] = []
        with auto.UIAutomationInitializerInThread():
            root = self._resolve_uia_root(window_query)
            interactive_types = {
                "ButtonControl",
                "EditControl",
                "ComboBoxControl",
                "CheckBoxControl",
                "RadioButtonControl",
                "MenuItemControl",
                "ListItemControl",
                "TabItemControl",
                "HyperlinkControl",
                "DocumentControl",
                "TextControl",
            }
            for walk_item in auto.WalkTree(
                root, getChildren=lambda c: c.GetChildren(), maxDepth=8
            ):
                ctrl = walk_item[0] if isinstance(walk_item, tuple) else walk_item
                ctype = str(getattr(ctrl, "ControlTypeName", "") or "")
                cname = str(getattr(ctrl, "Name", "") or "").strip()
                caid = str(getattr(ctrl, "AutomationId", "") or "").strip()
                if not cname and not caid and ctype not in {"EditControl", "DocumentControl"}:
                    continue
                if ctype not in interactive_types and not caid:
                    continue
                rect_obj = getattr(ctrl, "BoundingRectangle", None)
                rect = (
                    (int(rect_obj.left), int(rect_obj.top), int(rect_obj.right), int(rect_obj.bottom))
                    if rect_obj is not None
                    else (0, 0, 0, 0)
                )
                val = ""
                try:
                    vp = ctrl.GetValuePattern()
                    if vp is not None:
                        val = str(vp.Value or "")[:120]
                except Exception:
                    pass
                elements.append(
                    UIElementInfo(
                        name=cname[:120],
                        control_type=ctype,
                        automation_id=caid[:80],
                        rect=rect,
                        value=val,
                    )
                )
                if len(elements) >= max_elements:
                    break
        return elements

    def ui_click(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        window_query: str | None = None,
        x: int | None = None,
        y: int | None = None,
        double_click: bool = False,
    ) -> str:
        import pyautogui  # type: ignore[import-not-found]
        import uiautomation as auto  # type: ignore[import-not-found]

        if x is not None and y is not None and not name and not automation_id:
            if window_query:
                wins = self.list_windows(window_query)
                if wins:
                    self.focus_window(wins[0].hwnd)
                    time.sleep(0.15)
            if double_click:
                pyautogui.doubleClick(x, y)
            else:
                pyautogui.click(x, y)
            return f"Clicked coordinates ({x}, {y})."

        with auto.UIAutomationInitializerInThread():
            root = self._resolve_uia_root(window_query)
            target = self._find_uia_control(
                root, name=name, automation_id=automation_id
            )
            if target is None:
                label = automation_id or name or "target"
                raise RuntimeError(f"UI element '{label}' not found in window.")
            if double_click:
                target.DoubleClick()
            else:
                target.Click()
            return f"Clicked UI element '{target.Name or target.AutomationId}'."

    def ui_type(
        self,
        text: str,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        window_query: str | None = None,
        press_enter: bool = False,
        clear_first: bool = False,
    ) -> str:
        import pyautogui  # type: ignore[import-not-found]
        import uiautomation as auto  # type: ignore[import-not-found]

        with auto.UIAutomationInitializerInThread():
            root = self._resolve_uia_root(window_query)
            if name or automation_id:
                target = self._find_uia_control(
                    root, name=name, automation_id=automation_id
                )
                if target is None:
                    label = automation_id or name or "target"
                    raise RuntimeError(f"UI input '{label}' not found in window.")
                target.Click()
                time.sleep(0.1)

        if clear_first:
            pyautogui.hotkey("ctrl", "a")
            pyautogui.press("backspace")
            time.sleep(0.05)

        prev_clip = ""
        try:
            prev_clip = self.read_clipboard()
        except Exception:
            pass
        self.write_clipboard(text)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.08)
        if prev_clip:
            try:
                self.write_clipboard(prev_clip)
            except Exception:
                pass
        if press_enter:
            pyautogui.press("enter")
        return f"Typed {len(text)} characters."

    def send_hotkey(self, keys: list[str]) -> str:
        import pyautogui  # type: ignore[import-not-found]

        cleaned = [k.strip().lower() for k in keys if k.strip()]
        if not cleaned:
            raise ValueError("No keys specified for hotkey.")
        pyautogui.hotkey(*cleaned)
        return f"Sent hotkey: {'+'.join(cleaned)}"

    def whatsapp_send_message(
        self, recipient: str, message: str, *, phone: str = ""
    ) -> str:
        import pyautogui  # type: ignore[import-not-found]
        import uiautomation as auto  # type: ignore[import-not-found]

        digits = re.sub(r"[^\d]", "", phone or "")
        if not digits and re.fullmatch(r"\+?[\d\s\-()]{7,20}", recipient.strip()):
            digits = re.sub(r"[^\d]", "", recipient)

        if digits:
            encoded = urllib.parse.quote(message)
            uri = f"whatsapp://send?phone={digits}&text={encoded}"
            self.launch_argv(["explorer.exe", uri])
            time.sleep(2.5)
            wins = self.list_windows("WhatsApp")
            if wins:
                self.focus_window(wins[0].hwnd)
                time.sleep(0.4)
            pyautogui.press("enter")
            return f"Sent WhatsApp message to +{digits}."

        # Name-based send in WhatsApp Desktop via UI Automation.
        def _find_wa_window() -> WindowInfo | None:
            all_wa = self.list_windows("WhatsApp")
            if not all_wa:
                return None
            native = [w for w in all_wa if "whatsapp" in w.process_name.lower()]
            return native[0] if native else all_wa[0]

        wa_win = _find_wa_window()
        if wa_win is None:
            match, _ = self.find_app("whatsapp")
            launch_cmd = list(match.launch_argv) if match is not None else ["explorer.exe", "whatsapp:"]
            self.launch_argv(launch_cmd)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                wa_win = _find_wa_window()
                if wa_win is not None:
                    break
                time.sleep(0.4)
        if wa_win is None:
            raise RuntimeError(
                "WhatsApp Desktop window did not open. Ensure WhatsApp is installed and signed in."
            )

        self.focus_window(wa_win.hwnd)
        time.sleep(0.5)

        with auto.UIAutomationInitializerInThread():
            root = auto.ControlFromHandle(wa_win.hwnd)
            # Ctrl+F focuses WhatsApp Desktop's chat search box reliably.
            pyautogui.hotkey("ctrl", "f")
            time.sleep(0.25)
            self.ui_type(recipient, clear_first=True)
            time.sleep(1.0)

            # Try clicking matching chat list item in UI tree; fallback to Down+Enter.
            clicked = False
            if root is not None:
                rec_l = recipient.strip().lower()
                for walk_item in auto.WalkTree(
                    root, getChildren=lambda c: c.GetChildren(), maxDepth=10
                ):
                    ctrl = walk_item[0] if isinstance(walk_item, tuple) else walk_item
                    ctype = str(getattr(ctrl, "ControlTypeName", "") or "")
                    cname = str(getattr(ctrl, "Name", "") or "").strip()
                    if ctype == "ListItemControl" and rec_l in cname.lower():
                        ctrl.Click()
                        clicked = True
                        break
            if not clicked:
                pyautogui.press("down")
                time.sleep(0.1)
                pyautogui.press("enter")

            time.sleep(0.5)
            # Find message input box if available; otherwise focus is already in composer.
            if root is not None:
                msg_box = self._find_uia_control(root, name="Type a message")
                if msg_box is not None:
                    msg_box.Click()
                    time.sleep(0.1)
            self.ui_type(message, press_enter=True)
        return f"Sent WhatsApp message to '{recipient}'."
