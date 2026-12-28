"""Backend routing, explicit voice/text overrides, and automatic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

from config import AssistantConfig, MissingApiKeyError
from llm.base import BackendName, LLMBackend, LLMBackendError

_GEMINI_LEADING_RE = re.compile(
    r"^\s*(?:please\s+)?(?:use|switch\s+to)\s+gemini(?:\s+(?:to|for|and)|[,:\s-]+)?(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_LOCAL_LEADING_RE = re.compile(
    r"^\s*(?:please\s+)?(?:use|switch\s+to)\s+(?:local|ollama)(?:\s+(?:to|for|and)|[,:\s-]+)?(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_GEMINI_PHRASE_RE = re.compile(r"\buse\s+gemini\b", re.IGNORECASE)
_LOCAL_PHRASE_RE = re.compile(r"\buse\s+(?:local|ollama)\b", re.IGNORECASE)


@dataclass(frozen=True)
class RouteSelection:
    backend: LLMBackend | None
    backend_name: BackendName
    reason: str
    utterance: str
    switch_only_message: str | None = None
    error_message: str | None = None


class LLMRouter:
    """Routes turns between Ollama, direct Gemini, and OpenRouter with fallback."""

    def __init__(
        self,
        *,
        default_backend: BackendName,
        ollama: LLMBackend | None,
        openrouter: LLMBackend | None,
        gemini: LLMBackend | None = None,
        cfg: AssistantConfig | None = None,
        openrouter_factory: Callable[[], LLMBackend] | None = None,
        gemini_factory: Callable[[], LLMBackend] | None = None,
    ) -> None:
        self.active_backend: BackendName = default_backend
        self.backends: dict[BackendName, LLMBackend] = {}
        if ollama is not None:
            self.backends["ollama"] = ollama
        if openrouter is not None:
            self.backends["openrouter"] = openrouter
        if gemini is not None:
            self.backends["gemini"] = gemini
        self._cfg = cfg
        self._openrouter_factory = openrouter_factory
        self._gemini_factory = gemini_factory

    def _ensure_backend(self, name: BackendName) -> LLMBackend:
        backend = self.backends.get(name)
        if backend is not None:
            return backend
        if name == "openrouter" and self._openrouter_factory is not None:
            created = self._openrouter_factory()
            self.backends["openrouter"] = created
            return created
        if name == "gemini" and self._gemini_factory is not None:
            created = self._gemini_factory()
            self.backends["gemini"] = created
            return created
        if name == "openrouter":
            env_var = self._cfg.llm.openrouter.api_key_env if self._cfg else "OPENROUTER_API_KEY"
            raise MissingApiKeyError(
                f"Cannot use OpenRouter because {env_var} is missing or not configured."
            )
        if name == "gemini":
            env_var = self._cfg.llm.gemini.api_key_env if self._cfg else "GEMINI_API_KEY"
            raise MissingApiKeyError(
                f"Cannot use Gemini because {env_var} is missing or not configured."
            )
        raise LLMBackendError("Local Ollama backend is not configured.")

    def _use_direct_gemini(self) -> bool:
        return "gemini" in self.backends or self._gemini_factory is not None

    def select_for_utterance(self, utterance: str) -> RouteSelection:
        text = utterance.strip()
        target: BackendName | None = None
        cleaned = text
        reason = "default"

        m_gemini = _GEMINI_LEADING_RE.match(text)
        m_local = _LOCAL_LEADING_RE.match(text)
        gemini_target: BackendName = "gemini" if self._use_direct_gemini() else "openrouter"
        if m_gemini:
            target = gemini_target
            cleaned = m_gemini.group("rest").strip(" ,.:;-")
            reason = "user_override:use_gemini"
        elif m_local:
            target = "ollama"
            cleaned = m_local.group("rest").strip(" ,.:;-")
            reason = "user_override:use_local"
        elif _GEMINI_PHRASE_RE.search(text):
            target = gemini_target
            cleaned = re.sub(r"[,;\s]*\buse\s+gemini\b[,;\s]*", " ", text, flags=re.IGNORECASE).strip()
            reason = "user_override:use_gemini"
        elif _LOCAL_PHRASE_RE.search(text):
            target = "ollama"
            cleaned = re.sub(
                r"[,;\s]*\buse\s+(?:local|ollama)\b[,;\s]*", " ", text, flags=re.IGNORECASE
            ).strip()
            reason = "user_override:use_local"

        if target is not None:
            try:
                backend = self._ensure_backend(target)
            except MissingApiKeyError as exc:
                return RouteSelection(
                    backend=None,
                    backend_name=target,
                    reason=reason,
                    utterance=cleaned or text,
                    error_message=str(exc),
                )
            self.active_backend = target
            if not cleaned:
                if target == "gemini":
                    label = f"Gemini ({backend.model})"
                elif target == "openrouter":
                    label = f"OpenRouter ({backend.model})"
                else:
                    label = f"local Ollama ({backend.model})"
                return RouteSelection(
                    backend=backend,
                    backend_name=target,
                    reason=reason,
                    utterance="",
                    switch_only_message=f"Switched to {label}.",
                )
            return RouteSelection(
                backend=backend,
                backend_name=target,
                reason=reason,
                utterance=cleaned,
            )

        backend = self._ensure_backend(self.active_backend)
        return RouteSelection(
            backend=backend,
            backend_name=self.active_backend,
            reason=f"active:{self.active_backend}",
            utterance=text,
        )

    def get_fallback(
        self,
        failed_backend: BackendName,
        *,
        exclude: set[BackendName] | None = None,
    ) -> LLMBackend | None:
        """Returns the next configured cloud backend for a single fallback attempt."""
        skipped = exclude or set()
        if failed_backend == "ollama":
            candidates: tuple[BackendName, ...] = ("gemini", "openrouter")
        elif failed_backend == "gemini":
            candidates = ("openrouter",)
        elif failed_backend == "openrouter":
            candidates = ("gemini",)
        else:
            candidates = ()

        for name in candidates:
            if name in skipped:
                continue
            try:
                return self._ensure_backend(name)
            except (MissingApiKeyError, LLMBackendError):
                continue
        return None

    async def close(self) -> None:
        for backend in self.backends.values():
            await backend.close()
