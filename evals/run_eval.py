"""Evaluation harness running ~50 utterance fixtures against Ollama and OpenRouter."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

import yaml

from adapters.windows import WindowsDesktopAdapter
from agent import SYSTEM_PROMPT
from config import load_config, load_env_file
from llm.base import LLMBackend, LLMBackendError
from llm.openai_compat import build_all_backends
from storage.sqlite_store import SQLiteStore
from tools.catalog import build_tool_registry


def _match_value(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        if "icontains" in expected:
            return isinstance(actual, str) and str(expected["icontains"]).lower() in actual.lower()
        if "one_of" in expected:
            return actual in expected["one_of"]
        if not isinstance(actual, dict):
            return False
        return all(_match_value(v, actual.get(k)) for k, v in expected.items())
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and abs(float(actual) - float(expected)) < 1e-6
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    return expected == actual


def _match_args(expected_args: dict[str, Any], actual_args: dict[str, Any]) -> bool:
    for key, exp_val in expected_args.items():
        if key not in actual_args:
            return False
        if not _match_value(exp_val, actual_args[key]):
            return False
    return True


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


@dataclass
class FixtureOutcome:
    fixture_id: int
    utterance: str
    expected_tool: str | None
    actual_tool: str | None
    actual_args: dict[str, Any]
    tool_ok: bool
    args_ok: bool
    ttft_ms: float
    total_ms: float
    error: str | None = None


async def evaluate_backend(
    backend: LLMBackend,
    fixtures: list[dict[str, Any]],
    schemas: list[dict[str, Any]],
) -> dict[str, Any]:
    outcomes: list[FixtureOutcome] = []
    for item in fixtures:
        fid = int(item["id"])
        utterance = str(item["utterance"])
        expected_tool = item.get("expected_tool")
        expected_args = item.get("expected_args") or {}

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": utterance},
        ]

        t0 = time.perf_counter()
        ttft_ms = 0.0
        actual_tool: str | None = None
        actual_args: dict[str, Any] = {}
        error: str | None = None

        try:
            async for event in backend.stream_chat(messages, tools=schemas):
                if event.kind in {"first_token", "text_delta"} and ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                elif event.kind == "tool_calls" and event.tool_calls:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    tc = event.tool_calls[0]
                    actual_tool = tc.name
                    try:
                        parsed = json.loads(tc.arguments_json or "{}")
                        if isinstance(parsed, dict):
                            actual_args = parsed
                    except json.JSONDecodeError:
                        actual_args = {}
        except LLMBackendError as exc:
            error = str(exc)

        total_ms = (time.perf_counter() - t0) * 1000.0
        tool_ok = error is None and (actual_tool == expected_tool)
        args_ok = tool_ok and _match_args(expected_args, actual_args)
        outcomes.append(
            FixtureOutcome(
                fixture_id=fid,
                utterance=utterance,
                expected_tool=expected_tool,
                actual_tool=actual_tool,
                actual_args=actual_args,
                tool_ok=tool_ok,
                args_ok=args_ok,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                error=error,
            )
        )

    n = max(1, len(outcomes))
    valid_ttfts = [o.ttft_ms for o in outcomes if o.error is None and o.ttft_ms > 0]
    valid_totals = [o.total_ms for o in outcomes if o.error is None]

    return {
        "backend": backend.name,
        "model": backend.model,
        "count": len(outcomes),
        "errors": sum(1 for o in outcomes if o.error is not None),
        "tool_accuracy": round(sum(1 for o in outcomes if o.tool_ok) / n, 4),
        "arg_accuracy": round(sum(1 for o in outcomes if o.args_ok) / n, 4),
        "ttft_p50_ms": round(statistics.median(valid_ttfts), 1) if valid_ttfts else 0.0,
        "ttft_p95_ms": round(_percentile(valid_ttfts, 95), 1) if valid_ttfts else 0.0,
        "total_p50_ms": round(statistics.median(valid_totals), 1) if valid_totals else 0.0,
        "total_p95_ms": round(_percentile(valid_totals, 95), 1) if valid_totals else 0.0,
        "failures": [
            {
                "id": o.fixture_id,
                "utterance": o.utterance,
                "expected": o.expected_tool,
                "actual": o.actual_tool,
                "args": o.actual_args,
                "error": o.error,
            }
            for o in outcomes
            if not o.args_ok
        ],
    }


async def run_eval_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Nova 50-utterance eval harness")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--fixtures", default="evals/fixtures.yaml")
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("ollama", "openrouter", "gemini"),
        default=["ollama", "openrouter", "gemini"],
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional subset limit for quick smoke eval")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    load_env_file(cfg.base_dir)
    fixtures = yaml.safe_load(Path(args.fixtures).read_text(encoding="utf-8"))
    if args.limit > 0:
        fixtures = fixtures[: args.limit]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        adapter = WindowsDesktopAdapter(allowed_roots=(tmp / "Documents",))
        store = SQLiteStore(tmp / "eval.db")
        try:
            schemas = build_tool_registry(cfg=cfg, adapter=adapter, store=store).openai_schemas()
        finally:
            store.close()

    backends = build_all_backends(cfg)

    reports: list[dict[str, Any]] = []
    try:
        if "ollama" in args.backends:
            print(f"Warming up Ollama ({backends.ollama.model})...")
            await backends.ollama.warm_up()
            print(f"Evaluating Ollama ({backends.ollama.model}) on {len(fixtures)} fixtures...")
            reports.append(await evaluate_backend(backends.ollama, fixtures, schemas))

        if "openrouter" in args.backends:
            if backends.openrouter is None:
                print(
                    f"[Skipped] OpenRouter eval skipped because {cfg.llm.openrouter.api_key_env} is not set.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"Evaluating OpenRouter ({backends.openrouter.model}) on {len(fixtures)} fixtures..."
                )
                reports.append(
                    await evaluate_backend(backends.openrouter, fixtures, schemas)
                )

        if "gemini" in args.backends:
            if backends.gemini is None:
                print(
                    f"[Skipped] Gemini eval skipped because {cfg.llm.gemini.api_key_env} is not set.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"Evaluating Gemini ({backends.gemini.model}) on {len(fixtures)} fixtures..."
                )
                reports.append(
                    await evaluate_backend(backends.gemini, fixtures, schemas)
                )
    finally:
        await backends.ollama.close()
        if backends.openrouter is not None:
            await backends.openrouter.close()
        if backends.gemini is not None:
            await backends.gemini.close()

    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "latest.json"
    out_file.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    print("\n=== Eval Summary ===")
    for r in reports:
        print(
            f"{r['backend']} ({r['model']}): "
            f"tool_acc={r['tool_accuracy']*100:.1f}% | "
            f"arg_acc={r['arg_accuracy']*100:.1f}% | "
            f"ttft p50={r['ttft_p50_ms']}ms p95={r['ttft_p95_ms']}ms | "
            f"total p50={r['total_p50_ms']}ms p95={r['total_p95_ms']}ms | "
            f"errors={r['errors']}"
        )
    print(f"Full report saved to {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_eval_cli()))
