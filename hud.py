"""Futuristic Nova desktop HUD using Tkinter."""

from __future__ import annotations

import asyncio
import ctypes
from datetime import datetime
from functools import partial
import math
import queue
import threading
import time
import tkinter as tk
from typing import Any, Callable


# Palette (Deep Obsidian + Stark Arc-Reactor Cyan)
BG_DARK = "#040812"
BG_PANEL = "#071020"
BG_CARD = "#0A172B"
BG_INPUT = "#060D1A"
BORDER_DIM = "#102A45"
BORDER_GLOW = "#00B8D4"
TEXT_PRIMARY = "#E6F7FF"
TEXT_MUTED = "#6E8BA8"

STATE_THEMES: dict[str, dict[str, str]] = {
    "INITIALIZING": {"color": "#38BDF8", "glow": "#0C4A6E", "label": "BOOTING SYSTEMS"},
    "CALIBRATING": {"color": "#38BDF8", "glow": "#0C4A6E", "label": "CALIBRATING AUDIO"},
    "LISTENING": {"color": "#00E5FF", "glow": "#005577", "label": "ONLINE // LISTENING"},
    "THINKING": {"color": "#FFB300", "glow": "#664400", "label": "NEURAL PROCESSING"},
    "EXECUTING": {"color": "#00E676", "glow": "#00552B", "label": "EXECUTING DIRECTIVE"},
    "SPEAKING": {"color": "#64FFDA", "glow": "#005B4F", "label": "VOCALIZING RESPONSE"},
    "MUTED": {"color": "#64748B", "glow": "#1E293B", "label": "AUDIO INPUT MUTED"},
    "ERROR": {"color": "#FF4D6D", "glow": "#661224", "label": "SYSTEM FAULT"},
    "OFFLINE": {"color": "#64748B", "glow": "#1E293B", "label": "SHUTTING DOWN"},
}


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def _get_windows_telemetry() -> tuple[str, str]:
    """Reads live RAM usage and power/battery status using Win32 ctypes."""
    mem_text = "MEM --%"
    pwr_text = "PWR AC"
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return mem_text, pwr_text

    try:
        mem = _MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            mem_text = f"MEM {mem.dwMemoryLoad}%"
    except Exception:
        pass

    try:
        pwr = _SystemPowerStatus()
        if windll.kernel32.GetSystemPowerStatus(ctypes.byref(pwr)):
            pct = pwr.BatteryLifePercent
            ac = "AC" if pwr.ACLineStatus == 1 else "BAT"
            if 0 <= pct <= 100:
                pwr_text = f"PWR {pct}% {ac}"
            else:
                pwr_text = f"PWR {ac}"
    except Exception:
        pass
    return mem_text, pwr_text


def _enable_dpi_awareness() -> None:
    """Enables crisp rendering on Windows HiDPI displays."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return
    try:
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _style_windows_frame(window: tk.Tk) -> None:
    """Applies dark immersive titlebar and glowing cyan border on Windows 11+."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return
    try:
        window.update_idletasks()
        hwnd = windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        dwmapi = windll.dwmapi
        dark_mode = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark_mode), 4)
        # COLORREF is 0x00BBGGRR -> #040812 = 0x00120804, #00B8D4 = 0x00D4B800
        caption_color = ctypes.c_int(0x00120804)
        border_color = ctypes.c_int(0x00D4B800)
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_color), 4)
        dwmapi.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border_color), 4)
    except Exception:
        pass


class HudBridge:
    """Thread-safe bridge between the asyncio assistant worker and Tkinter HUD."""

    def __init__(self) -> None:
        self._ui_queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._command_queue: asyncio.Queue[str] | None = None
        self._stop_event = threading.Event()
        self._muted_event = threading.Event()
        self._confirmation_futures: list[asyncio.Future[bool]] = []

    def bind_asyncio(
        self,
        loop: asyncio.AbstractEventLoop,
        command_queue: asyncio.Queue[str],
    ) -> None:
        """Binds the worker asyncio loop and incoming command queue."""
        self._loop = loop
        self._command_queue = command_queue

    @property
    def stop_requested(self) -> bool:
        """True once the user or window requests shutdown."""
        return self._stop_event.is_set()

    @property
    def is_muted(self) -> bool:
        """True when microphone listening is paused from the HUD."""
        return self._muted_event.is_set()

    def set_muted(self, muted: bool) -> None:
        """Updates mic mute state and wakes the worker if it is paused."""
        if muted:
            self._muted_event.set()
        else:
            self._muted_event.clear()
        self._ui_queue.put(("muted", muted))
        if self._loop and self._command_queue and not self._loop.is_closed():
            sentinel = "__MUTE__" if muted else "__RESUME__"
            self._loop.call_soon_threadsafe(self._command_queue.put_nowait, sentinel)

    def request_stop(self) -> None:
        """Signals the assistant worker to shut down cleanly."""
        self._stop_event.set()
        if self._loop and self._command_queue and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._command_queue.put_nowait, "__STOP__")
            self._loop.call_soon_threadsafe(self._resolve_all_confirmations)

    def _resolve_all_confirmations(self) -> None:
        for future in list(self._confirmation_futures):
            if not future.done():
                future.set_result(False)
        self._confirmation_futures.clear()

    def request_confirmation(self, message: str, timeout_s: float = 15.0) -> asyncio.Future[bool]:
        """Opens a HUD authorization dialog and returns a future resolved by the UI."""
        loop = self._loop or asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()

        def _cleanup(finished: asyncio.Future[bool]) -> None:
            try:
                self._confirmation_futures.remove(finished)
            except ValueError:
                pass

        self._confirmation_futures.append(future)
        future.add_done_callback(_cleanup)
        self._ui_queue.put(("confirm", (message, future, timeout_s)))
        return future

    def resolve_confirmation(self, future: asyncio.Future[bool], approved: bool) -> None:
        """Resolves a pending confirmation future from the Tkinter thread."""
        if self._loop is None or self._loop.is_closed():
            return

        def _set_result() -> None:
            if not future.done():
                future.set_result(approved)

        self._loop.call_soon_threadsafe(_set_result)

    def submit_text_command(self, text: str) -> None:
        """Enqueues a typed text command from the HUD to the assistant worker."""
        cleaned = text.strip()
        if not cleaned or not self._loop or not self._command_queue:
            return
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._command_queue.put_nowait, cleaned)

    def set_state(self, state: str, detail: str = "") -> None:
        """Updates the central Nova visualizer state."""
        self._ui_queue.put(("state", (state, detail)))

    def set_model(self, model_name: str) -> None:
        """Updates the displayed active Gemini model badge."""
        self._ui_queue.put(("model", model_name))

    def set_audio_level(self, level: float) -> None:
        """Feeds normalized audio energy (0.0 - 1.0) to the visualizer."""
        clamped = max(0.0, min(1.0, float(level)))
        self._ui_queue.put(("audio", clamped))

    def pulse_tts(self) -> None:
        """Triggers a subtle waveform pulse on spoken TTS word boundaries."""
        self._ui_queue.put(("tts_pulse", None))

    def set_active_tool(self, tool_name: str, detail: str = "", status: str = "RUNNING") -> None:
        """Updates the active tool execution card."""
        self._ui_queue.put(("tool", (tool_name, detail, status)))

    def log(self, speaker: str, message: str, tag: str = "status") -> None:
        """Appends an entry to the holographic transcript panel."""
        self._ui_queue.put(("log", (speaker, message, tag)))

    def shutdown_ui(self) -> None:
        """Requests the Tkinter window to close cleanly."""
        self._ui_queue.put(("shutdown", None))

    def drain(self) -> list[tuple[str, Any]]:
        """Drains all pending UI events without blocking."""
        items: list[tuple[str, Any]] = []
        while True:
            try:
                items.append(self._ui_queue.get_nowait())
            except queue.Empty:
                break
        return items


class NovaHUD:
    """Futuristic Nova HUD window rendered with Tkinter Canvas."""

    def __init__(self, bridge: HudBridge, initial_model: str = "gemini-2.5-flash") -> None:
        _enable_dpi_awareness()
        self.bridge = bridge
        self._state = "INITIALIZING"
        self._state_detail = "Initializing neural core..."
        self._model_name = initial_model
        self._muted = False
        self._topmost = False

        # Animation state
        self._angle_outer = 0.0
        self._angle_mid = 0.0
        self._angle_inner = 0.0
        self._audio_target = 0.0
        self._audio_smooth = 0.08
        self._tts_energy = 0.0
        self._bar_heights = [0.12] * 28
        self._telemetry_tick = 0
        self._closed = False
        self._confirm_window: tk.Toplevel | None = None

        self.root = tk.Tk()
        self.root.title("N.O.V.A. // Desktop Interface")
        self.root.geometry("940x610")
        self.root.minsize(820, 520)
        self.root.configure(bg=BG_DARK)
        try:
            self.root.attributes("-alpha", 0.96)
        except Exception:
            pass
        _style_windows_frame(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_layout()
        self._update_telemetry()
        self._animate_loop()

    def _build_layout(self) -> None:
        """Builds the header, left reactor canvas, right log console, and bottom input bar."""
        # Top header bar
        header = tk.Frame(self.root, bg=BG_PANEL, height=54, highlightbackground=BORDER_DIM, highlightthickness=1)
        header.pack(fill=tk.X, padx=12, pady=(10, 6))
        header.pack_propagate(False)

        title_wrap = tk.Frame(header, bg=BG_PANEL)
        title_wrap.pack(side=tk.LEFT, padx=14, pady=6)
        tk.Label(
            title_wrap,
            text="N.O.V.A.",
            font=("Consolas", 16, "bold"),
            fg="#00E5FF",
            bg=BG_PANEL,
        ).pack(side=tk.LEFT)
        tk.Label(
            title_wrap,
            text="  //  MARK VII DESKTOP ASSISTANT",
            font=("Consolas", 9, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT, pady=(4, 0))

        # System telemetry labels
        telemetry_wrap = tk.Frame(header, bg=BG_PANEL)
        telemetry_wrap.pack(side=tk.LEFT, padx=20)
        self._lbl_clock = tk.Label(
            telemetry_wrap, text="00:00:00", font=("Consolas", 10, "bold"), fg=TEXT_PRIMARY, bg=BG_PANEL
        )
        self._lbl_clock.pack(side=tk.LEFT, padx=(0, 14))
        self._lbl_mem = tk.Label(
            telemetry_wrap, text="MEM --%", font=("Consolas", 9), fg="#38BDF8", bg=BG_PANEL
        )
        self._lbl_mem.pack(side=tk.LEFT, padx=(0, 12))
        self._lbl_pwr = tk.Label(
            telemetry_wrap, text="PWR AC", font=("Consolas", 9), fg="#00E676", bg=BG_PANEL
        )
        self._lbl_pwr.pack(side=tk.LEFT)

        # Control buttons on header right
        btn_wrap = tk.Frame(header, bg=BG_PANEL)
        btn_wrap.pack(side=tk.RIGHT, padx=10)

        self._btn_top = self._make_hud_button(btn_wrap, "PIN: OFF", self._toggle_topmost, "#38BDF8")
        self._btn_top.pack(side=tk.LEFT, padx=4)

        self._btn_mic = self._make_hud_button(btn_wrap, "MIC: LIVE", self._toggle_mute, "#00E5FF")
        self._btn_mic.pack(side=tk.LEFT, padx=4)

        self._make_hud_button(btn_wrap, "CLEAR", self._clear_log, TEXT_MUTED).pack(side=tk.LEFT, padx=4)
        self._make_hud_button(btn_wrap, "EXIT", self._on_close, "#FF4D6D").pack(side=tk.LEFT, padx=4)

        # Main split container
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 12))

        # Left column: Arc-reactor visualizer
        left_frame = tk.Frame(body, bg=BG_PANEL, width=385, highlightbackground=BORDER_DIM, highlightthickness=1)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 8))
        left_frame.pack_propagate(False)

        self._canvas = tk.Canvas(left_frame, bg=BG_DARK, highlightthickness=0)
        self._canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Right column: Telemetry card + transcript + command input
        right_frame = tk.Frame(body, bg=BG_DARK)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Active directive / model card
        card = tk.Frame(right_frame, bg=BG_PANEL, height=74, highlightbackground=BORDER_DIM, highlightthickness=1)
        card.pack(fill=tk.X, pady=(0, 8))
        card.pack_propagate(False)

        card_top = tk.Frame(card, bg=BG_PANEL)
        card_top.pack(fill=tk.X, padx=12, pady=(8, 2))
        self._lbl_tool_title = tk.Label(
            card_top,
            text="DIRECTIVE // STANDBY",
            font=("Consolas", 10, "bold"),
            fg="#00E5FF",
            bg=BG_PANEL,
        )
        self._lbl_tool_title.pack(side=tk.LEFT)
        self._lbl_model = tk.Label(
            card_top,
            text=f"CORE: {self._model_name.upper()}",
            font=("Consolas", 9, "bold"),
            fg="#38BDF8",
            bg=BG_PANEL,
        )
        self._lbl_model.pack(side=tk.RIGHT)

        self._lbl_tool_detail = tk.Label(
            card,
            text="Awaiting voice command or typed instruction...",
            font=("Consolas", 9),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
            anchor="w",
        )
        self._lbl_tool_detail.pack(fill=tk.X, padx=12, pady=(2, 8))

        # Transcript log panel
        log_wrap = tk.Frame(right_frame, bg=BG_PANEL, highlightbackground=BORDER_DIM, highlightthickness=1)
        log_wrap.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        log_header = tk.Frame(log_wrap, bg=BG_CARD, height=28)
        log_header.pack(fill=tk.X)
        log_header.pack_propagate(False)
        tk.Label(
            log_header,
            text="COMMS & EXECUTION TELEMETRY",
            font=("Consolas", 9, "bold"),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(side=tk.LEFT, padx=10)

        text_container = tk.Frame(log_wrap, bg=BG_INPUT)
        text_container.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        scrollbar = tk.Scrollbar(text_container, bg=BG_PANEL, troughcolor=BG_DARK)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._log_text = tk.Text(
            text_container,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            font=("Consolas", 10),
            wrap=tk.WORD,
            relief=tk.FLAT,
            padx=12,
            pady=10,
            state=tk.DISABLED,
            yscrollcommand=scrollbar.set,
            insertbackground="#00E5FF",
            selectbackground="#10385A",
        )
        self._log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self._log_text.yview)

        self._log_text.tag_configure("time", foreground="#4E6B88")
        self._log_text.tag_configure("user", foreground="#38BDF8", font=("Consolas", 10, "bold"))
        self._log_text.tag_configure("nova", foreground="#E6F7FF")
        self._log_text.tag_configure("nova_prefix", foreground="#64FFDA", font=("Consolas", 10, "bold"))
        self._log_text.tag_configure("tool", foreground="#00E676")
        self._log_text.tag_configure("status", foreground="#FFB300")
        self._log_text.tag_configure("error", foreground="#FF4D6D")

        # Quick-action chips
        chips_bar = tk.Frame(right_frame, bg=BG_DARK)
        chips_bar.pack(fill=tk.X, pady=(0, 6))
        quick_actions = [
            ("OPEN CHROME", "open chrome"),
            ("SCREENSHOT", "take a screenshot"),
            ("VOL +", "volume up"),
            ("VOL -", "volume down"),
            ("MUTE", "mute audio"),
            ("DESKTOP", "list files on desktop"),
        ]
        for label, cmd in quick_actions:
            chip = self._make_hud_button(
                chips_bar,
                label,
                partial(self._send_command, cmd),
                "#00E5FF",
                padx=8,
                pady=2,
            )
            chip.pack(side=tk.LEFT, padx=(0, 5))

        # Bottom typed command console
        input_bar = tk.Frame(right_frame, bg=BG_PANEL, height=44, highlightbackground=BORDER_GLOW, highlightthickness=1)
        input_bar.pack(fill=tk.X)
        input_bar.pack_propagate(False)

        tk.Label(
            input_bar,
            text="CMD >",
            font=("Consolas", 10, "bold"),
            fg="#00E5FF",
            bg=BG_PANEL,
        ).pack(side=tk.LEFT, padx=(10, 4))

        self._entry_var = tk.StringVar()
        self._entry = tk.Entry(
            input_bar,
            textvariable=self._entry_var,
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            insertbackground="#00E5FF",
            font=("Consolas", 10),
            relief=tk.FLAT,
        )
        self._entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=6)
        self._entry.bind("<Return>", self._on_enter_pressed)

        self._make_hud_button(
            input_bar, "SEND", self._on_send_clicked, "#00E5FF", padx=12, pady=3
        ).pack(side=tk.RIGHT, padx=8)

    def _make_hud_button(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[[], Any],
        fg: str,
        padx: int = 10,
        pady: int = 3,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Consolas", 8, "bold"),
            fg=fg,
            bg=BG_CARD,
            activeforeground=BG_DARK,
            activebackground=fg,
            relief=tk.FLAT,
            bd=0,
            padx=padx,
            pady=pady,
            cursor="hand2",
            highlightbackground=BORDER_DIM,
            highlightthickness=1,
        )
        return btn

    def _toggle_topmost(self) -> None:
        self._topmost = not self._topmost
        try:
            self.root.attributes("-topmost", self._topmost)
        except Exception:
            pass
        self._btn_top.configure(
            text="PIN: ON" if self._topmost else "PIN: OFF",
            fg="#00E676" if self._topmost else "#38BDF8",
        )

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        self.bridge.set_muted(self._muted)
        self._btn_mic.configure(
            text="MIC: MUTED" if self._muted else "MIC: LIVE",
            fg="#FF4D6D" if self._muted else "#00E5FF",
        )
        if self._muted:
            self._state = "MUTED"
            self._state_detail = "Microphone paused"
        else:
            self._state = "LISTENING"
            self._state_detail = "Awaiting voice input"

    def _clear_log(self) -> None:
        self._log_text.configure(state=tk.NORMAL)
        self._log_text.delete("1.0", tk.END)
        self._log_text.configure(state=tk.DISABLED)

    def _on_enter_pressed(self, _event: tk.Event[Any]) -> None:
        self._on_send_clicked()

    def _on_send_clicked(self) -> None:
        cmd = self._entry_var.get().strip()
        if not cmd:
            return
        self._entry_var.set("")
        self._send_command(cmd)

    def _send_command(self, cmd: str) -> None:
        self.bridge.submit_text_command(cmd)

    def _append_log(self, speaker: str, message: str, tag: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_text.configure(state=tk.NORMAL)
        self._log_text.insert(tk.END, f"[{ts}] ", "time")
        if tag == "user":
            self._log_text.insert(tk.END, f"{speaker} > ", "user")
            self._log_text.insert(tk.END, f"{message}\n", "nova")
        elif tag == "nova":
            self._log_text.insert(tk.END, f"{speaker} > ", "nova_prefix")
            self._log_text.insert(tk.END, f"{message}\n", "nova")
        else:
            self._log_text.insert(tk.END, f"{speaker} // {message}\n", tag)
        self._log_text.see(tk.END)
        self._log_text.configure(state=tk.DISABLED)

    def _update_telemetry(self) -> None:
        if self._closed:
            return
        self._lbl_clock.configure(text=datetime.now().strftime("%H:%M:%S"))
        self._telemetry_tick += 1
        if self._telemetry_tick % 3 == 1:
            mem_text, pwr_text = _get_windows_telemetry()
            self._lbl_mem.configure(text=mem_text)
            self._lbl_pwr.configure(text=pwr_text)
        self.root.after(1000, self._update_telemetry)

    def _process_bridge_events(self) -> None:
        for event_type, payload in self.bridge.drain():
            if event_type == "state":
                state, detail = payload
                if not (self._muted and state == "LISTENING"):
                    self._state = state
                    self._state_detail = detail
            elif event_type == "model":
                self._model_name = payload
                self._lbl_model.configure(text=f"CORE: {self._model_name.upper()}")
            elif event_type == "audio":
                self._audio_target = payload
            elif event_type == "tts_pulse":
                self._tts_energy = 1.0
            elif event_type == "muted":
                self._muted = bool(payload)
            elif event_type == "tool":
                tool_name, detail, status = payload
                color = "#00E676" if status in {"RUNNING", "COMPLETE"} else "#FF4D6D"
                self._lbl_tool_title.configure(
                    text=f"DIRECTIVE // {tool_name.upper()} [{status}]", fg=color
                )
                if detail:
                    self._lbl_tool_detail.configure(text=detail[:110])
            elif event_type == "log":
                speaker, message, tag = payload
                self._append_log(speaker, message, tag)
            elif event_type == "confirm":
                message, future, timeout_s = payload
                self._show_confirmation_dialog(message, future, float(timeout_s))
            elif event_type == "shutdown":
                self._close_window()
                return

    def _show_confirmation_dialog(
        self,
        message: str,
        future: asyncio.Future[bool],
        timeout_s: float,
    ) -> None:
        """Displays a themed modal confirmation with an automatic deny countdown."""
        if self._confirm_window is not None:
            try:
                self._confirm_window.destroy()
            except tk.TclError:
                pass
            self._confirm_window = None

        self._state = "EXECUTING"
        self._state_detail = "Awaiting authorization"

        win = tk.Toplevel(self.root)
        self._confirm_window = win
        win.title("N.O.V.A. // Authorization Required")
        win.configure(bg=BG_PANEL)
        win.geometry("540x285")
        win.resizable(False, False)
        win.transient(self.root)
        try:
            win.attributes("-topmost", True)
        except Exception:
            pass

        tk.Label(
            win,
            text="DESTRUCTIVE ACTION // CONFIRMATION REQUIRED",
            font=("Consolas", 11, "bold"),
            fg="#FFB300",
            bg=BG_PANEL,
        ).pack(pady=(16, 8), padx=16, anchor="w")
        tk.Label(
            win,
            text=message,
            font=("Consolas", 10),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
            wraplength=490,
            justify=tk.LEFT,
            anchor="w",
        ).pack(pady=(0, 10), padx=16, fill=tk.X)

        countdown = tk.Label(
            win,
            text="",
            font=("Consolas", 9, "bold"),
            fg="#FF4D6D",
            bg=BG_PANEL,
        )
        countdown.pack(pady=(0, 10))

        resolved = [False]
        deadline = time.monotonic() + max(1.0, timeout_s)

        def finish(approved: bool) -> None:
            if resolved[0]:
                return
            resolved[0] = True
            try:
                win.grab_release()
            except Exception:
                pass
            try:
                win.destroy()
            except tk.TclError:
                pass
            self._confirm_window = None
            self.bridge.resolve_confirmation(future, approved)

        button_row = tk.Frame(win, bg=BG_PANEL)
        button_row.pack(pady=(2, 14))
        self._make_hud_button(
            button_row,
            "DENY",
            partial(finish, False),
            "#FF4D6D",
            padx=18,
            pady=5,
        ).pack(side=tk.LEFT, padx=8)
        approve_btn = self._make_hud_button(
            button_row,
            "AUTHORIZE",
            partial(finish, True),
            "#00E676",
            padx=18,
            pady=5,
        )
        approve_btn.pack(side=tk.LEFT, padx=8)

        def tick() -> None:
            if resolved[0]:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                finish(False)
                return
            countdown.configure(text=f"AUTO-DENY IN {int(remaining) + 1}s")
            win.after(250, tick)

        win.protocol("WM_DELETE_WINDOW", partial(finish, False))
        try:
            win.grab_set()
        except tk.TclError:
            pass
        approve_btn.focus_set()
        tick()

    def _draw_hud_frame(self) -> None:
        """Draws the animated Arc-Reactor core and reactive equalizer on the canvas."""
        c = self._canvas
        c.delete("all")
        w = max(c.winfo_width(), 320)
        h = max(c.winfo_height(), 420)

        theme = STATE_THEMES.get(self._state, STATE_THEMES["LISTENING"])
        accent = theme["color"]
        glow = theme["glow"]

        # Subtle sci-fi grid lines
        grid_step = 32
        for x in range(0, w, grid_step):
            c.create_line(x, 0, x, h, fill="#081326")
        for y in range(0, h, grid_step):
            c.create_line(0, y, w, y, fill="#081326")

        # Corner targeting brackets
        b = 18
        pad = 10
        for x0, y0, dx, dy in [
            (pad, pad, b, b),
            (w - pad, pad, -b, b),
            (pad, h - pad, b, -b),
            (w - pad, h - pad, -b, -b),
        ]:
            c.create_line(x0, y0, x0 + dx, y0, fill=accent, width=2)
            c.create_line(x0, y0, x0, y0 + dy, fill=accent, width=2)

        cx = w / 2
        cy = h * 0.40
        base_r = min(w, h) * 0.31

        # Audio / TTS reactivity
        if self._state == "SPEAKING":
            self._tts_energy = max(0.18, self._tts_energy * 0.86)
            target_energy = max(
                self._tts_energy,
                0.35 + 0.28 * abs(math.sin(time.monotonic() * 9.0)),
            )
        elif self._state == "THINKING":
            target_energy = 0.48 + 0.18 * math.sin(time.monotonic() * 7.0)
        elif self._state == "EXECUTING":
            target_energy = 0.72
        elif self._state == "MUTED":
            target_energy = 0.04
        else:
            target_energy = max(self._audio_target, 0.08 + 0.06 * math.sin(time.monotonic() * 2.4))

        self._audio_smooth = self._audio_smooth * 0.65 + target_energy * 0.35
        self._audio_target *= 0.84

        # Rotation speeds by state
        speed_mult = 2.6 if self._state in {"THINKING", "EXECUTING"} else (1.7 if self._state == "SPEAKING" else 0.9)
        if self._state == "MUTED":
            speed_mult = 0.15
        self._angle_outer = (self._angle_outer + 1.1 * speed_mult) % 360
        self._angle_mid = (self._angle_mid - 1.8 * speed_mult) % 360
        self._angle_inner = (self._angle_inner + 2.9 * speed_mult) % 360

        # Outer radial degree tick marks
        r_ticks = base_r * 1.15
        for deg in range(0, 360, 10):
            rad = math.radians(deg + self._angle_outer * 0.25)
            inner_len = r_ticks - (9 if deg % 30 == 0 else 4)
            c.create_line(
                cx + math.cos(rad) * inner_len,
                cy + math.sin(rad) * inner_len,
                cx + math.cos(rad) * r_ticks,
                cy + math.sin(rad) * r_ticks,
                fill=glow if deg % 30 else accent,
                width=2 if deg % 30 == 0 else 1,
            )

        # Outer segmented arcs
        r1 = base_r * 1.03
        for offset in (0, 120, 240):
            c.create_arc(
                cx - r1,
                cy - r1,
                cx + r1,
                cy + r1,
                start=(self._angle_outer + offset) % 360,
                extent=78,
                style=tk.ARC,
                outline=accent,
                width=3,
            )

        # Middle counter-rotating dashed/segmented arcs
        r2 = base_r * 0.85
        for offset in range(0, 360, 60):
            c.create_arc(
                cx - r2,
                cy - r2,
                cx + r2,
                cy + r2,
                start=(self._angle_mid + offset) % 360,
                extent=36,
                style=tk.ARC,
                outline="#1976D2" if self._state != "ERROR" else accent,
                width=4,
            )

        # Inner high-speed ring
        r3 = base_r * (0.64 + 0.06 * self._audio_smooth)
        for offset in (0, 90, 180, 270):
            c.create_arc(
                cx - r3,
                cy - r3,
                cx + r3,
                cy + r3,
                start=(self._angle_inner + offset) % 360,
                extent=52,
                style=tk.ARC,
                outline=accent,
                width=2,
            )

        # Glowing core halo + core orb
        halo_r = base_r * (0.48 + 0.12 * self._audio_smooth)
        c.create_oval(
            cx - halo_r,
            cy - halo_r,
            cx + halo_r,
            cy + halo_r,
            fill=glow,
            outline=accent,
            width=2,
        )
        core_r = base_r * (0.31 + 0.08 * self._audio_smooth)
        c.create_oval(
            cx - core_r,
            cy - core_r,
            cx + core_r,
            cy + core_r,
            fill="#06192E",
            outline=TEXT_PRIMARY,
            width=2,
        )
        c.create_text(
            cx,
            cy - 6,
            text="NOVA",
            font=("Consolas", 13, "bold"),
            fill=TEXT_PRIMARY,
        )
        c.create_text(
            cx,
            cy + 12,
            text="AI CORE",
            font=("Consolas", 7, "bold"),
            fill=accent,
        )

        # Status readout below the reactor
        status_y = cy + base_r * 1.32
        c.create_text(
            cx,
            status_y,
            text=theme["label"],
            font=("Consolas", 11, "bold"),
            fill=accent,
        )
        if self._state_detail:
            c.create_text(
                cx,
                status_y + 20,
                text=self._state_detail[:46],
                font=("Consolas", 8),
                fill=TEXT_MUTED,
            )

        # Bottom symmetrical audio equalizer bars
        eq_top = h - 78
        eq_bottom = h - 22
        eq_max_h = eq_bottom - eq_top
        n_bars = len(self._bar_heights)
        bar_w = 6
        gap = 4
        total_w = n_bars * bar_w + (n_bars - 1) * gap
        start_x = (w - total_w) / 2
        now = time.monotonic()

        for i in range(n_bars):
            dist_from_center = abs(i - (n_bars - 1) / 2) / (n_bars / 2)
            envelope = max(0.22, 1.0 - dist_from_center * 0.72)
            wave = 0.5 + 0.5 * math.sin(now * 7.5 + i * 0.55)
            target_bar = min(1.0, (0.08 + self._audio_smooth * (0.45 + 0.75 * wave)) * envelope)
            self._bar_heights[i] = self._bar_heights[i] * 0.6 + target_bar * 0.4
            bh = max(4.0, self._bar_heights[i] * eq_max_h)
            x0 = start_x + i * (bar_w + gap)
            y0 = eq_bottom - bh
            c.create_rectangle(
                x0,
                y0,
                x0 + bar_w,
                eq_bottom,
                fill=accent if self._bar_heights[i] > 0.35 else glow,
                outline="",
            )

    def _animate_loop(self) -> None:
        if self._closed:
            return
        try:
            self._process_bridge_events()
            if self._closed:
                return
            self._draw_hud_frame()
            if self.root.winfo_exists():
                self.root.after(33, self._animate_loop)
        except tk.TclError:
            self._closed = True

    def _on_close(self) -> None:
        self.bridge.request_stop()
        self._close_window()

    def _close_window(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._confirm_window is not None:
            try:
                self._confirm_window.destroy()
            except Exception:
                pass
            self._confirm_window = None
        try:
            self.root.quit()
        except Exception:
            pass
        try:
            if self.root.winfo_exists():
                self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        """Starts the Tkinter main event loop."""
        self.root.mainloop()
