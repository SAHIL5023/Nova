"""Desktop HUD session: Tkinter UI on the main thread, assistant runtime in a worker."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

from config import AssistantConfig
from hud import HudBridge, NovaHUD
from observability import TurnMetrics
from safety.gate import GatedToolExecutor
from safety.tiers import (
    ConfirmationOutcome,
    ConfirmationPrompt,
)

if TYPE_CHECKING:
    from agent import AssistantAgent
    from audio.pipeline import VoicePipeline
    from llm.router import LLMRouter
    from safety.kill_switch import KillSwitch
    from storage.sqlite_store import TimerWatcher

_SENTINELS = {"__STOP__", "__MUTE__", "__RESUME__"}


class HudConfirmationProvider:
    """Deterministic 15s confirmation via a themed HUD authorization dialog."""

    def __init__(self, bridge: HudBridge) -> None:
        self.bridge = bridge

    async def request_confirmation(
        self,
        prompt: ConfirmationPrompt,
        cancel_event: asyncio.Event,
    ) -> ConfirmationOutcome:
        if cancel_event.is_set():
            return "cancelled"

        future = self.bridge.request_confirmation(
            prompt.format_spoken_prompt(), prompt.timeout_s
        )
        cancel_wait = asyncio.ensure_future(cancel_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {future, cancel_wait},
                timeout=prompt.timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not cancel_wait.done():
                cancel_wait.cancel()

        if cancel_event.is_set() or cancel_wait in done:
            return "cancelled"
        if future in done:
            return "confirmed" if future.result() else "denied"
        return "timeout"


class HudSession:
    """Runs the full assistant behind the Nova HUD."""

    def __init__(
        self,
        *,
        cfg: AssistantConfig,
        runtime_factory: Callable[[], Any],
        voice_mode: bool = True,
        initial_model: str = "",
    ) -> None:
        self.cfg = cfg
        self.runtime_factory = runtime_factory
        self.voice_mode = voice_mode
        self.initial_model = initial_model
        self._failed = False
        self._pipeline: VoicePipeline | None = None
        self.agent: AssistantAgent
        self.router: LLMRouter
        self.kill_switch: KillSwitch
        self.timer_watcher: TimerWatcher

    def run(self) -> int:
        """Starts the HUD on the main thread and the assistant worker in the background."""
        bridge = HudBridge()
        command_queue: asyncio.Queue[str] = asyncio.Queue()
        hud = NovaHUD(
            bridge,
            initial_model=self.initial_model or self.cfg.llm.default_backend,
        )
        worker = threading.Thread(
            target=self._thread_main,
            args=(bridge, command_queue),
            name="nova-hud-worker",
            daemon=True,
        )
        worker.start()
        try:
            hud.run()
        finally:
            bridge.request_stop()
            worker.join(timeout=20.0)
        return 1 if self._failed else 0

    def _thread_main(self, bridge: HudBridge, command_queue: asyncio.Queue[str]) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._async_worker(bridge, command_queue))
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                asyncio.set_event_loop(None)
                loop.close()

    def _wire_kill_switch(self, bridge: HudBridge) -> None:
        previous = self.kill_switch._on_trigger

        def _on_trigger(reason: str) -> None:
            if self._pipeline is not None:
                self._pipeline.tts.interrupt()
            bridge.log("SYS", f"Kill switch engaged ({reason}).", "error")
            bridge.set_state("LISTENING", "Active turn cancelled")
            if previous is not None and previous is not _on_trigger:
                previous(reason)

        self.kill_switch._on_trigger = _on_trigger

    async def _async_worker(
        self,
        bridge: HudBridge,
        command_queue: asyncio.Queue[str],
    ) -> None:
        bridge.bind_asyncio(asyncio.get_running_loop(), command_queue)
        bridge.set_state("INITIALIZING", "Starting Nova subsystems")
        bridge.set_model(self.initial_model or self.cfg.llm.default_backend)
        bridge.log("SYS", "N.O.V.A. desktop interface online.", "status")

        ctx: Any | None = None
        pipeline: VoicePipeline | None = None
        try:
            # Build the runtime inside this worker loop so AsyncOpenAI/httpx clients
            # and asyncio primitives are created and used on the same event loop.
            ctx = self.runtime_factory()
            if hasattr(ctx, "init_async_tools"):
                await ctx.init_async_tools()
            self.agent = ctx.agent
            self.router = ctx.router
            self.kill_switch = ctx.kill_switch
            self.timer_watcher = ctx.timer_watcher

            if isinstance(self.agent.tool_runner, GatedToolExecutor):
                self.agent.tool_runner.gate.confirmation_provider = HudConfirmationProvider(
                    bridge
                )

            if self.voice_mode:
                from audio.pipeline import VoicePipeline

                pipeline = VoicePipeline(
                    cfg=self.cfg,
                    agent=self.agent,
                    kill_switch=self.kill_switch,
                    timer_watcher=self.timer_watcher,
                    observer=bridge,
                )
                self._pipeline = pipeline
                self._wire_kill_switch(bridge)
                bridge.set_state("CALIBRATING", "Warming up audio, STT, and LLM")
                await pipeline.start()
            else:
                self.timer_watcher.start()
                self.kill_switch.start()
                self._wire_kill_switch(bridge)
                if self.router.active_backend == "ollama":
                    ollama_backend = self.router.backends.get("ollama")
                    if ollama_backend is not None and hasattr(
                        ollama_backend, "warm_up"
                    ):
                        bridge.set_state("CALIBRATING", "Warming up local model")
                        await ollama_backend.warm_up()  # type: ignore[attr-defined]
                bridge.set_state("LISTENING", "Awaiting typed command")

            await self._command_loop(bridge, command_queue, pipeline)
        except asyncio.CancelledError:
            bridge.set_state("OFFLINE", "Shutting down")
        except Exception as exc:
            self._failed = True
            message = str(exc) or exc.__class__.__name__
            bridge.set_state("ERROR", message[:70])
            bridge.log("SYS", f"Fatal error: {message}", "error")
            print(f"[HUD] Fatal error: {message}")
            # Keep the HUD visible so the user can read the error and click EXIT.
            while not bridge.stop_requested:
                await asyncio.sleep(0.2)
        finally:
            if pipeline is not None:
                await pipeline.stop()
            elif ctx is not None:
                await self.timer_watcher.stop()
                self.kill_switch.stop()
            if ctx is not None:
                if hasattr(ctx, "close_async"):
                    await ctx.close_async()
                else:
                    await ctx.router.close()
                    ctx.store.close()
            bridge.set_state("OFFLINE", "Shutting down")
            bridge.shutdown_ui()

    async def _command_loop(
        self,
        bridge: HudBridge,
        command_queue: asyncio.Queue[str],
        pipeline: VoicePipeline | None,
    ) -> None:
        stop_words = set(self.cfg.safety.stop_words)

        while not bridge.stop_requested:
            if pipeline is None:
                command = await command_queue.get()
                if command == "__STOP__":
                    return
                if command in _SENTINELS:
                    continue
                await self._run_text_turn(bridge, command)
                continue

            if bridge.is_muted:
                bridge.set_state("MUTED", "Microphone paused")
                command = await command_queue.get()
                if command == "__STOP__":
                    return
                if command in _SENTINELS:
                    continue
                await pipeline.run_text_turn(command)
                continue

            bridge.set_state(
                "LISTENING",
                f"Say '{self.cfg.wakeword.phrase}' or type a command",
            )
            wake_task = asyncio.create_task(pipeline.wait_for_wake_word())
            command_task = asyncio.create_task(command_queue.get())
            done, pending = await asyncio.wait(
                {wake_task, command_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            if command_task in done:
                command = command_task.result()
                if command == "__STOP__":
                    return
                if command in _SENTINELS:
                    continue
                await pipeline.run_text_turn(command)
            else:
                wake_task.result()
                await pipeline.run_once_after_wake(stop_words)

    async def _run_text_turn(self, bridge: HudBridge, text: str) -> None:
        if text.strip().lower() in set(self.cfg.safety.stop_words):
            self.kill_switch.trigger("hud:stop")
            return

        bridge.log("YOU", text, "user")
        bridge.set_state("THINKING", "Planning response")
        metrics = TurnMetrics(turn_id=f"hud-{time.time_ns() & 0xFFFFFF:06x}")
        cancel_event = asyncio.Event()
        self.kill_switch.bind_turn(asyncio.get_running_loop(), cancel_event)

        async def _on_tool_start(tool_name: str, arguments_json: str) -> None:
            bridge.set_state("EXECUTING", tool_name)
            bridge.set_active_tool(tool_name, arguments_json[:120], "RUNNING")

        async def _on_tool_end(tool_name: str, ok: bool) -> None:
            bridge.set_active_tool(tool_name, "", "COMPLETE" if ok else "FAILED")
            bridge.set_state("THINKING", "Processing tool result")

        try:
            result = await self.agent.handle_turn(
                text,
                metrics=metrics,
                cancel_event=cancel_event,
                on_tool_start=_on_tool_start,
                on_tool_end=_on_tool_end,
            )
        except Exception as exc:
            bridge.set_state("ERROR", str(exc)[:70])
            bridge.log("SYS", f"Turn failed: {exc}", "error")
            return
        finally:
            self.kill_switch.clear_turn()

        if result.model:
            bridge.set_model(f"{result.backend} // {result.model}")
        if result.reply:
            bridge.log("NOVA", result.reply, "nova")
        bridge.log("SYS", result.metrics.format_summary(voice_mode=False), "status")
        bridge.set_state("LISTENING", "Awaiting typed command")
