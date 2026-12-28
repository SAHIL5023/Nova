"""Per-turn latency metrics and append-only JSONL audit logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "credential",
)
_KNOWN_SECRET_PATTERNS = (
    re.compile(r"sk-or-v1-[A-Za-z0-9_-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}", re.IGNORECASE),
)


class SecretRedactor:
    """Masks sensitive keys and known secret values before logging."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._secrets: set[str] = set()

    def register_secret(self, value: str | None) -> None:
        if value and len(value.strip()) >= 6:
            with self._lock:
                self._secrets.add(value.strip())

    def scrub_text(self, text: str) -> str:
        result = text
        with self._lock:
            secrets_snapshot = sorted(self._secrets, key=len, reverse=True)
        for secret in secrets_snapshot:
            if secret in result:
                result = result.replace(secret, "[REDACTED]")
        for pattern in _KNOWN_SECRET_PATTERNS:
            result = pattern.sub("[REDACTED]", result)
        return result

    def redact_value(self, value: Any, *, key_hint: str = "") -> Any:
        lowered_key = key_hint.lower()
        if any(tok in lowered_key for tok in _SENSITIVE_KEY_TOKENS):
            return "[REDACTED]"
        if isinstance(value, dict):
            return {
                str(k): self.redact_value(v, key_hint=str(k))
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.redact_value(item, key_hint=key_hint) for item in value]
        if isinstance(value, tuple):
            return [self.redact_value(item, key_hint=key_hint) for item in value]
        if isinstance(value, str):
            return self.scrub_text(value)
        return value


def hash_result(result: Any) -> str:
    """Computes a stable SHA-256 hex digest of a serialized tool result."""
    if isinstance(result, str):
        payload = result
    else:
        payload = json.dumps(result, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class AuditRecord:
    turn_id: str
    utterance: str
    backend: str
    model: str
    tool: str
    arguments: dict[str, Any]
    tier: str
    decision: str
    result_hash: str
    latency_ms: float
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self, redactor: SecretRedactor) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "turn_id": self.turn_id,
            "utterance": redactor.scrub_text(self.utterance),
            "backend": self.backend,
            "model": self.model,
            "tool": self.tool,
            "arguments": redactor.redact_value(self.arguments),
            "tier": self.tier,
            "decision": self.decision,
            "result_hash": self.result_hash,
            "latency_ms": round(self.latency_ms, 3),
        }


class AuditLogger:
    """Append-only JSON lines logger at %LOCALAPPDATA%\\assistant\\audit.jsonl."""

    def __init__(self, path: Path, redactor: SecretRedactor | None = None) -> None:
        self.path = path
        self.redactor = redactor or SecretRedactor()
        self._lock = threading.Lock()

    def write(self, record: AuditRecord) -> None:
        line = json.dumps(record.to_dict(self.redactor), ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()


class TurnMetrics:
    """Tracks per-turn latency milestones using time.perf_counter()."""

    def __init__(self, turn_id: str) -> None:
        self.turn_id = turn_id
        self.turn_start = time.perf_counter()
        self.speech_end_ts: float | None = None
        self.endpoint_ts: float | None = None
        self.stt_ms: float = 0.0
        self.stt_rtf: float | None = None
        self.llm_start_ts: float | None = None
        self.llm_first_token_ts: float | None = None
        self.tool_durations_ms: list[tuple[str, float]] = []
        self.tts_first_chunk_ts: float | None = None
        self.backend: str = "none"
        self.model: str = ""
        self.fallback_reason: str | None = None

    def mark_speech_end(self) -> None:
        self.speech_end_ts = time.perf_counter()

    def mark_endpoint(self) -> None:
        now = time.perf_counter()
        self.endpoint_ts = now
        if self.speech_end_ts is None:
            self.speech_end_ts = now

    def record_stt(self, duration_ms: float, rtf: float) -> None:
        self.stt_ms = duration_ms
        self.stt_rtf = rtf

    def mark_llm_start(self) -> None:
        if self.llm_start_ts is None:
            self.llm_start_ts = time.perf_counter()

    def reset_llm_attempt(self) -> None:
        self.llm_start_ts = None
        self.llm_first_token_ts = None

    def mark_llm_first_token(self) -> None:
        if self.llm_first_token_ts is None:
            self.llm_first_token_ts = time.perf_counter()

    def add_tool_time(self, tool_name: str, duration_ms: float) -> None:
        self.tool_durations_ms.append((tool_name, duration_ms))

    def mark_tts_first_chunk(self) -> None:
        if self.tts_first_chunk_ts is None:
            self.tts_first_chunk_ts = time.perf_counter()

    @property
    def endpoint_ms(self) -> float:
        if self.speech_end_ts is not None and self.endpoint_ts is not None:
            return max(0.0, (self.endpoint_ts - self.speech_end_ts) * 1000.0)
        return 0.0

    @property
    def llm_ttft_ms(self) -> float:
        if self.llm_start_ts is not None and self.llm_first_token_ts is not None:
            return max(0.0, (self.llm_first_token_ts - self.llm_start_ts) * 1000.0)
        return 0.0

    @property
    def tool_total_ms(self) -> float:
        return sum(d for _, d in self.tool_durations_ms)

    @property
    def tts_first_chunk_ms(self) -> float:
        anchor = self.speech_end_ts or self.turn_start
        if self.tts_first_chunk_ts is not None:
            return max(0.0, (self.tts_first_chunk_ts - anchor) * 1000.0)
        return 0.0

    @property
    def total_turn_ms(self) -> float:
        return max(0.0, (time.perf_counter() - self.turn_start) * 1000.0)

    def format_summary(self, *, voice_mode: bool) -> str:
        fb = f" (fallback: {self.fallback_reason})" if self.fallback_reason else ""
        if voice_mode:
            rtf_txt = f"{self.stt_rtf:.2f}" if self.stt_rtf is not None else "n/a"
            return (
                f"[Latency] backend={self.backend}/{self.model}{fb} | "
                f"endpoint={self.endpoint_ms:.0f}ms | "
                f"stt={self.stt_ms:.0f}ms (rtf={rtf_txt}) | "
                f"llm_ttft={self.llm_ttft_ms:.0f}ms | "
                f"tools={self.tool_total_ms:.0f}ms | "
                f"tts_first={self.tts_first_chunk_ms:.0f}ms"
            )
        return (
            f"[Latency] backend={self.backend}/{self.model}{fb} | "
            f"llm_ttft={self.llm_ttft_ms:.0f}ms | "
            f"tools={self.tool_total_ms:.0f}ms | "
            f"total={self.total_turn_ms:.0f}ms"
        )
