"""Nova — Local, voice-driven Windows 11 personal assistant CLI entrypoint."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import sys
from typing import Awaitable, Callable

from adapters.base import DesktopAdapter
from adapters.windows import WindowsDesktopAdapter
from agent import AssistantAgent
from config import (
    AssistantConfig,
    ConfigError,
    MissingApiKeyError,
    get_gemini_api_key,
    get_openrouter_api_key,
    load_config,
    load_env_file,
)
from llm.base import BackendName
from llm.openai_compat import build_all_backends
from llm.router import LLMRouter
from observability import AuditLogger, SecretRedactor, TurnMetrics
from safety.gate import GatedToolExecutor, PermissionGate
from safety.kill_switch import KillSwitch
from safety.tiers import ConfirmationProvider, TextConfirmationProvider
from storage.sqlite_store import SQLiteStore, TimerItem, TimerWatcher
from tools.catalog import build_tool_registry
from tools.mcp_tools import MCPToolManager
from tools.registry import ToolRegistry


@dataclass
class RuntimeContext:
    cfg: AssistantConfig
    agent: AssistantAgent
    router: LLMRouter
    redactor: SecretRedactor
    adapter: DesktopAdapter
    store: SQLiteStore
    kill_switch: KillSwitch
    timer_watcher: TimerWatcher
    registry: ToolRegistry | None = None
    mcp_manager: MCPToolManager | None = None
    cleanup_callbacks: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    async def init_async_tools(self) -> None:
        if self.mcp_manager is not None and self.registry is not None:
            registered = await self.mcp_manager.connect_and_register(self.registry)
            if registered:
                print(f"[MCP] Registered {len(registered)} external tool(s): {', '.join(registered)}")

    async def close_async(self) -> None:
        for cb in self.cleanup_callbacks:
            try:
                await cb()
            except Exception:
                pass
        if self.mcp_manager is not None:
            try:
                await self.mcp_manager.close()
            except Exception:
                pass
        await self.router.close()
        self.store.close()


def _register_env_secrets(cfg: AssistantConfig, redactor: SecretRedactor) -> None:
    redactor.register_secret(
        get_openrouter_api_key(cfg, required=False, load_dotenv_file=False)
    )
    redactor.register_secret(
        get_gemini_api_key(cfg, required=False, load_dotenv_file=False)
    )


async def run_text_loop(
    agent: AssistantAgent,
    *,
    dry_run: bool = False,
    kill_switch: KillSwitch | None = None,
    timer_watcher: TimerWatcher | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Runs the interactive --text agent loop over stdin/stdout."""
    if timer_watcher is not None:
        timer_watcher.start()
    if kill_switch is not None:
        kill_switch.start()

    mode_tag = " [DRY-RUN]" if dry_run else ""
    output_fn(
        f"{agent.cfg.app.name} text mode{mode_tag} "
        f"(backend={agent.router.active_backend}). Type 'exit' or Ctrl+C to quit."
    )

    loop = asyncio.get_running_loop()
    try:
        while True:
            try:
                line = await asyncio.to_thread(input_fn, "You> ")
            except (EOFError, KeyboardInterrupt):
                output_fn("\nGoodbye.")
                return 0

            text = line.strip()
            if not text:
                continue
            if text.lower() in {"exit", "quit", ":q"}:
                output_fn("Goodbye.")
                return 0

            cancel_event = asyncio.Event()
            if kill_switch is not None:
                kill_switch.bind_turn(loop, cancel_event)

            metrics = TurnMetrics(turn_id=f"text-{id(text) & 0xFFFF:04x}")
            streamed_any = False
            prefix_printed = False

            async def _on_delta(chunk: str) -> None:
                nonlocal streamed_any, prefix_printed
                if not prefix_printed:
                    sys.stdout.write(f"{agent.cfg.app.name}> ")
                    prefix_printed = True
                sys.stdout.write(chunk)
                sys.stdout.flush()
                streamed_any = True

            try:
                result = await agent.handle_turn(
                    text,
                    metrics=metrics,
                    cancel_event=cancel_event,
                    on_text_delta=_on_delta,
                )
            finally:
                if kill_switch is not None:
                    kill_switch.clear_turn()

            if streamed_any:
                sys.stdout.write("\n")
                sys.stdout.flush()
            elif result.reply:
                output_fn(f"{agent.cfg.app.name}> {result.reply}")

            output_fn(result.metrics.format_summary(voice_mode=False))
    finally:
        if timer_watcher is not None:
            await timer_watcher.stop()
        if kill_switch is not None:
            kill_switch.stop()


def build_runtime_context(
    cfg: AssistantConfig,
    *,
    backend_override: BackendName | None = None,
    dry_run: bool = False,
    adapter: DesktopAdapter | None = None,
    store: SQLiteStore | None = None,
    confirmation_provider: ConfirmationProvider | None = None,
) -> RuntimeContext:
    """Builds the core runtime components from validated config."""
    redactor = SecretRedactor()
    _register_env_secrets(cfg, redactor)
    audit_logger = AuditLogger(cfg.resolved_audit_log_path(), redactor=redactor)

    effective_default: BackendName = backend_override or cfg.llm.default_backend
    backends = build_all_backends(
        cfg,
        require_openrouter=effective_default == "openrouter",
        require_gemini=effective_default == "gemini",
    )
    if backends.openrouter is None:
        print(
            f"[Warning] {cfg.llm.openrouter.api_key_env} is not set; "
            "OpenRouter fallback is disabled.",
            file=sys.stderr,
        )
    if backends.gemini is None:
        print(
            f"[Warning] {cfg.llm.gemini.api_key_env} is not set; "
            "the direct Gemini backend is disabled ('use gemini' uses OpenRouter when available).",
            file=sys.stderr,
        )

    router = LLMRouter(
        default_backend=effective_default,
        ollama=backends.ollama,
        openrouter=backends.openrouter,
        gemini=backends.gemini,
        cfg=cfg,
    )

    desktop_adapter = adapter or WindowsDesktopAdapter(
        allowed_roots=cfg.resolved_allowed_roots(),
        ripgrep_bin=cfg.paths.ripgrep_bin,
        powershell_exe=cfg.shell.powershell_exe,
        app_name=cfg.app.name,
        max_search_results=cfg.paths.max_search_results,
    )
    sqlite_store = store or SQLiteStore(cfg.resolved_sqlite_path())
    cleanup_callbacks: list[Callable[[], Awaitable[None]]] = []
    registry = build_tool_registry(
        cfg=cfg,
        adapter=desktop_adapter,
        store=sqlite_store,
        redactor=redactor,
        cleanup_callbacks=cleanup_callbacks,
    )
    mcp_manager = MCPToolManager(cfg) if (cfg.mcp.enabled and cfg.mcp.servers) else None
    gate = PermissionGate(
        confirmation_provider=confirmation_provider or TextConfirmationProvider(),
        confirmation_timeout_s=cfg.safety.confirmation_timeout_s,
        dry_run=dry_run,
    )
    executor = GatedToolExecutor(
        registry=registry,
        gate=gate,
        audit_logger=audit_logger,
    )
    agent = AssistantAgent(
        cfg=cfg,
        router=router,
        tool_runner=executor,
        audit_logger=audit_logger,
        store=sqlite_store,
    )

    def _on_timer(item: TimerItem) -> None:
        print(f"\n[Timer] '{item.label}' finished!")

    timer_watcher = TimerWatcher(
        store=sqlite_store,
        on_toast=desktop_adapter.send_toast,
        on_timer_fired=_on_timer,
    )
    kill_switch = KillSwitch(
        hotkey=cfg.safety.kill_switch_hotkey,
        backend=cfg.safety.kill_switch_backend,
        on_trigger=lambda reason: print(f"\n[KillSwitch] Cancelled turn ({reason})."),
    )

    return RuntimeContext(
        cfg=cfg,
        agent=agent,
        router=router,
        redactor=redactor,
        adapter=desktop_adapter,
        store=sqlite_store,
        kill_switch=kill_switch,
        timer_watcher=timer_watcher,
        registry=registry,
        mcp_manager=mcp_manager,
        cleanup_callbacks=cleanup_callbacks,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nova Windows 11 personal assistant")
    parser.add_argument(
        "--text",
        action="store_true",
        help="Skip audio pipeline and use text input (combine with --gui for keyboard-only HUD)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Nova desktop HUD (voice by default, typed with --text)",
    )
    parser.add_argument(
        "--no-wake",
        action="store_true",
        help="Disable the wake word and listen continuously (falls back to VAD-gated voice commands)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log intended tool actions without executing any side effects",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "openrouter", "gemini"),
        default=None,
        help="Override default LLM backend for this session",
    )
    return parser.parse_args(argv)


async def async_main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
        load_env_file(cfg.base_dir)
        if args.no_wake:
            cfg.wakeword.enabled = False

        if args.gui:
            from hud_session import HudSession

            effective = args.backend or cfg.llm.default_backend
            model = {
                "ollama": cfg.llm.ollama.model,
                "openrouter": cfg.llm.openrouter.model,
                "gemini": cfg.llm.gemini.model,
            }[effective]
            session = HudSession(
                cfg=cfg,
                runtime_factory=lambda: build_runtime_context(
                    cfg,
                    backend_override=args.backend,
                    dry_run=args.dry_run,
                ),
                voice_mode=not args.text,
                initial_model=f"{effective} // {model}",
            )
            return session.run()

        ctx = build_runtime_context(
            cfg,
            backend_override=args.backend,
            dry_run=args.dry_run,
        )
    except (ConfigError, MissingApiKeyError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        await ctx.init_async_tools()
        if args.text:
            if ctx.router.active_backend == "ollama" and hasattr(
                ctx.router.backends.get("ollama"), "warm_up"
            ):
                await ctx.router.backends["ollama"].warm_up()  # type: ignore[attr-defined]
            return await run_text_loop(
                ctx.agent,
                dry_run=args.dry_run,
                kill_switch=ctx.kill_switch,
                timer_watcher=ctx.timer_watcher,
            )

        from audio.pipeline import VoicePipeline

        pipeline = VoicePipeline(
            cfg=ctx.cfg,
            agent=ctx.agent,
            kill_switch=ctx.kill_switch,
            timer_watcher=ctx.timer_watcher,
        )
        # Swap confirmation provider to spoken voice confirmations & wire hotkey TTS interrupt.
        if isinstance(ctx.agent.tool_runner, GatedToolExecutor):
            ctx.agent.tool_runner.gate.confirmation_provider = pipeline.build_confirmation_provider()
        prev_trigger = ctx.kill_switch._on_trigger

        def _voice_trigger(reason: str) -> None:
            pipeline.tts.interrupt()
            if prev_trigger is not None:
                prev_trigger(reason)

        ctx.kill_switch._on_trigger = _voice_trigger
        return await pipeline.run()
    finally:
        await ctx.close_async()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    sys.exit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
