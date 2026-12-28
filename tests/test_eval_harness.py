"""Unit tests for the 50-utterance eval harness fixture integrity and scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import yaml

from evals.run_eval import evaluate_backend
from llm.base import BackendName, StreamEvent, ToolCallRequest


def test_eval_fixtures_cover_about_50_utterances() -> None:
    fixtures = yaml.safe_load(Path("evals/fixtures.yaml").read_text(encoding="utf-8"))
    assert isinstance(fixtures, list)
    assert len(fixtures) == 50
    ids = [int(f["id"]) for f in fixtures]
    assert len(set(ids)) == 50


async def test_evaluate_backend_scores_tool_args_and_percentiles() -> None:
    fixtures = [
        {"id": 1, "utterance": "Open Notepad", "expected_tool": "launch_app", "expected_args": {"app_name": {"icontains": "notepad"}}},
        {"id": 2, "utterance": "What is 2+2?", "expected_tool": None, "expected_args": {}},
    ]

    class _FakeEvalBackend:
        name: BackendName = "ollama"
        model = "llama3.2:latest"
        ttft_timeout_s = 3.0

        def __init__(self) -> None:
            self._idx = 0

        async def stream_chat(self, _msgs: list[dict[str, Any]], tools: Any = None) -> AsyncIterator[StreamEvent]:
            self._idx += 1
            if self._idx == 1:
                yield StreamEvent(kind="first_token")
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=(ToolCallRequest(id="1", name="launch_app", arguments_json='{"app_name": "Notepad"}'),),
                )
            else:
                yield StreamEvent(kind="text_delta", text="4")
            yield StreamEvent(kind="done")

    report = await evaluate_backend(_FakeEvalBackend(), fixtures, schemas=[])  # type: ignore[arg-type]
    assert report["count"] == 2
    assert report["tool_accuracy"] == 1.0
    assert report["arg_accuracy"] == 1.0
    assert report["errors"] == 0
    assert report["total_p50_ms"] >= 0.0
    assert report["total_p95_ms"] >= report["total_p50_ms"]
