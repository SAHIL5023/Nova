"""Unit tests for configuration validation, API key handling, and audit logging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import (
    AssistantConfig,
    ConfigError,
    MissingApiKeyError,
    get_gemini_api_key,
    get_openrouter_api_key,
    load_config,
)
from observability import AuditLogger, AuditRecord, SecretRedactor, TurnMetrics, hash_result


def test_load_repo_config() -> None:
    cfg = load_config("config.yaml")
    assert cfg.llm.default_backend == "ollama"
    assert cfg.llm.max_tool_iterations == 8
    assert cfg.llm.ollama.ttft_timeout_s == 3.0
    assert cfg.llm.openrouter.ttft_timeout_s == 8.0
    assert cfg.vad.silence_endpoint_ms == 600


def test_reject_embedded_openrouter_api_key_in_yaml(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "llm:\n  openrouter:\n    api_key: sk-or-v1-leaked\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Do not store OpenRouter API keys"):
        load_config(bad_cfg)


def test_missing_openrouter_api_key_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = AssistantConfig()
    with pytest.raises(MissingApiKeyError, match="OPENROUTER_API_KEY"):
        get_openrouter_api_key(cfg, required=True)

    monkeypatch.setenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
    with pytest.raises(MissingApiKeyError, match="OPENROUTER_API_KEY"):
        get_openrouter_api_key(cfg, required=True)

    assert get_openrouter_api_key(cfg, required=False) is None


def test_reads_openrouter_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-real-test-secret-123456")
    cfg = AssistantConfig()
    assert get_openrouter_api_key(cfg) == "sk-or-v1-real-test-secret-123456"


def test_reject_embedded_gemini_api_key_in_yaml(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "llm:\n  gemini:\n    api_key: leaked-google-key\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Do not store Gemini API keys"):
        load_config(bad_cfg)


def test_gemini_api_key_loading_and_placeholders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = AssistantConfig()
    with pytest.raises(MissingApiKeyError, match="GEMINI_API_KEY"):
        get_gemini_api_key(cfg, required=True)
    assert get_gemini_api_key(cfg, required=False) is None

    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    assert get_gemini_api_key(cfg, required=False) is None

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-real-test-key-123456")
    assert get_gemini_api_key(cfg) == "gemini-real-test-key-123456"


def test_audit_logger_redacts_secrets_and_appends_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    redactor = SecretRedactor()
    secret = "sk-or-v1-supersecretkey999999"
    redactor.register_secret(secret)
    logger = AuditLogger(log_path, redactor=redactor)

    logger.write(
        AuditRecord(
            turn_id="t1",
            utterance=f"check {secret}",
            backend="ollama",
            model="qwen3:4b",
            tool="store_secret",
            arguments={"service": "demo", "api_key": secret, "nested": {"token": "abc12345"}},
            tier="WRITE",
            decision="auto",
            result_hash=hash_result("ok"),
            latency_ms=12.345,
        )
    )
    logger.write(
        AuditRecord(
            turn_id="t2",
            utterance="list files",
            backend="openrouter",
            model="google/gemini-2.5-flash",
            tool="list_files",
            arguments={"path": "Documents"},
            tier="READ",
            decision="auto",
            result_hash=hash_result(["a.txt"]),
            latency_ms=4.2,
        )
    )

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert secret not in lines[0]
    assert first["utterance"] == "check [REDACTED]"
    assert first["arguments"]["api_key"] == "[REDACTED]"
    assert first["arguments"]["nested"]["token"] == "[REDACTED]"
    assert first["backend"] == "ollama"
    assert first["latency_ms"] == 12.345


def test_turn_metrics_formatting() -> None:
    metrics = TurnMetrics("turn-1")
    metrics.backend = "ollama"
    metrics.model = "qwen3:4b"
    metrics.mark_speech_end()
    metrics.mark_endpoint()
    metrics.record_stt(120.0, 0.12)
    metrics.mark_llm_start()
    metrics.mark_llm_first_token()
    metrics.add_tool_time("get_battery", 15.0)
    metrics.mark_tts_first_chunk()

    voice_summary = metrics.format_summary(voice_mode=True)
    text_summary = metrics.format_summary(voice_mode=False)
    assert "backend=ollama/qwen3:4b" in voice_summary
    assert "rtf=0.12" in voice_summary
    assert "tts_first=" in voice_summary
    assert "llm_ttft=" in text_summary


def test_turn_metrics_preserves_first_iteration_ttft() -> None:
    import time

    metrics = TurnMetrics("turn-2")
    metrics.mark_llm_start()
    time.sleep(0.02)
    metrics.mark_llm_first_token()
    first_ttft = metrics.llm_ttft_ms
    # Subsequent tool-loop iteration should not overwrite first llm_start_ts
    time.sleep(0.02)
    metrics.mark_llm_start()
    assert metrics.llm_ttft_ms == first_ttft
    assert first_ttft >= 15.0
