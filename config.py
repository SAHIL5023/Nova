"""Configuration schema, loader, and environment secret validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_openrouter_api_key_here",
        "your_gemini_api_key_here",
        "your_google_api_key_here",
        "your_api_key_here",
        "changeme",
        "replace_me",
    }
)


class ConfigError(RuntimeError):
    """Raised when configuration loading or validation fails."""


class MissingApiKeyError(ConfigError):
    """Raised when a required environment API key is missing or placeholder."""


def expand_path(raw: str | Path, base_dir: Path | None = None) -> Path:
    """Expands Windows environment variables and user home without resolving symlinks."""
    expanded = os.path.expandvars(str(raw))
    path = Path(expanded).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "Nova"
    log_level: str = "INFO"
    audit_log_path: str = r"%LOCALAPPDATA%\assistant\audit.jsonl"
    sqlite_path: str = r"%LOCALAPPDATA%\assistant\assistant.db"


class OllamaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "llama3.2:latest"
    ttft_timeout_s: float = Field(default=3.0, gt=0)
    total_timeout_s: float = Field(default=30.0, gt=0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    think: bool = False


class OpenRouterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    model: str = "google/gemini-2.5-flash"
    ttft_timeout_s: float = Field(default=8.0, gt=0)
    total_timeout_s: float = Field(default=45.0, gt=0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    @model_validator(mode="before")
    @classmethod
    def _reject_embedded_api_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "api_key" in data:
            raise ValueError(
                "Do not store OpenRouter API keys in config.yaml; use OPENROUTER_API_KEY in the environment."
            )
        return data


class GeminiConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key_env: str = "GEMINI_API_KEY"
    model: str = "gemini-2.5-flash"
    ttft_timeout_s: float = Field(default=8.0, gt=0)
    total_timeout_s: float = Field(default=45.0, gt=0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    @model_validator(mode="before")
    @classmethod
    def _reject_embedded_api_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "api_key" in data:
            raise ValueError(
                "Do not store Gemini API keys in config.yaml; use GEMINI_API_KEY in the environment."
            )
        return data


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_backend: Literal["ollama", "openrouter", "gemini"] = "ollama"
    max_tool_iterations: int = Field(default=8, ge=1, le=30)
    coding_max_tool_iterations: int = Field(default=20, ge=1, le=40)
    max_identical_calls: int = Field(default=2, ge=1, le=10)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)


class AudioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_rate: int = 16000
    channels: int = 1
    block_size: int = 1280
    ring_buffer_seconds: float = Field(default=5.0, gt=0)
    input_device_name: str | None = "Headset"
    output_device_name: str | None = None
    # Quiet laptop mic arrays: boost input before wake/VAD/STT.
    input_gain: float = Field(default=1.0, ge=0.1, le=50.0)
    agc: bool = True
    agc_target_peak: float = Field(default=0.5, gt=0.0, le=1.0)
    agc_max_gain: float = Field(default=12.0, ge=1.0, le=100.0)
    agc_noise_gate: float = Field(default=0.0002, ge=0.0, le=0.1)


class WakeWordConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # "auto" uses openWakeWord for supported phrases and Whisper for e.g. "hey nova".
    engine: Literal["auto", "openwakeword", "whisper"] = "auto"
    enabled: bool = True
    phrase: str = "hey nova"
    model_path: str | None = None
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    cooldown_s: float = Field(default=2.0, ge=0.0)
    # Whisper wake detector: normalized RMS gate and segment limits.
    energy_threshold: float = Field(default=0.0025, gt=0.0, le=1.0)
    min_speech_s: float = Field(default=0.25, gt=0.0)
    trailing_silence_ms: int = Field(default=350, ge=100)
    max_segment_s: float = Field(default=3.0, gt=0.0)
    debug: bool = False


class VADConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: Literal["silero_onnx"] = "silero_onnx"
    model_path: str = "models/silero_vad.onnx"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    silence_endpoint_ms: int = Field(default=600, ge=100)
    pre_roll_ms: int = Field(default=300, ge=0)
    max_utterance_s: float = Field(default=15.0, gt=0)
    # Return to wake listening if nothing is said after the wake word.
    no_speech_timeout_s: float = Field(default=5.0, gt=0)
    # int16 RMS fallback so a loud voice still records if the VAD model fails.
    energy_threshold: int = Field(default=300, ge=0, le=32767)
    debug: bool = False


class STTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: Literal["faster_whisper"] = "faster_whisper"
    model: str = "base.en"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    cpu_compute_type: str = "int8"
    cuda_compute_type: str = "float16"
    beam_size: int = Field(default=1, ge=1)


class PiperTTSConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binary_path: str = "models/piper/piper.exe"
    model_path: str = "models/piper/en_US-lessac-medium.onnx"
    speaker_id: int = 0


class KokoroTTSConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: str = "models/kokoro/kokoro-v1.0.onnx"
    voices_path: str = "models/kokoro/voices-v1.0.bin"
    voice: str = "af_bella"


class TTSConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: Literal["piper", "kokoro"] = "piper"
    barge_in: bool = True
    piper: PiperTTSConfig = Field(default_factory=PiperTTSConfig)
    kokoro: KokoroTTSConfig = Field(default_factory=KokoroTTSConfig)


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowed_roots: list[str] = Field(
        default_factory=lambda: [
            r"%USERPROFILE%\Documents",
            r"%USERPROFILE%\Downloads",
            r"%USERPROFILE%\Desktop",
        ]
    )
    ripgrep_bin: str = "rg"
    max_search_results: int = Field(default=50, ge=1)
    max_read_chars: int = Field(default=12000, ge=100)


class ShellAllowlistEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: Literal["READ", "DESTRUCTIVE"]
    script: str
    args: dict[str, str] = Field(default_factory=dict)


class ShellConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    powershell_exe: str = "powershell.exe"
    timeout_s: float = Field(default=10.0, gt=0)
    allowlist: dict[str, ShellAllowlistEntry] = Field(default_factory=dict)


class WebConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["duckduckgo", "tavily", "openrouter"] = "duckduckgo"
    timeout_s: float = Field(default=8.0, gt=0)
    max_fetch_chars: int = Field(default=8000, ge=200)


class CodingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    workspace_roots: list[str] = Field(
        default_factory=lambda: [
            r"%USERPROFILE%\Desktop",
            r"%USERPROFILE%\Documents",
            r"%USERPROFILE%\source",
            r"%USERPROFILE%\projects",
        ]
    )
    command_timeout_s: float = Field(default=60.0, gt=0)
    max_edit_bytes: int = Field(default=512000, ge=1024)
    allowed_commands: list[str] = Field(
        default_factory=lambda: [
            "python",
            "pytest",
            "git",
            "pip",
            "npm",
            "npx",
            "node",
            "ruff",
            "rg",
            "uvicorn",
            "dotnet",
            "cargo",
            "go",
        ]
    )
    destructive_subcommands: list[str] = Field(
        default_factory=lambda: [
            "push",
            "reset",
            "clean",
            "rebase",
            "install",
            "uninstall",
            "remove",
            "delete",
            "force",
        ]
    )


class EmailConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    imap_host: str = "imap.gmail.com"
    imap_port: int = Field(default=993, ge=1, le=65535)
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = Field(default=465, ge=1, le=65535)
    use_ssl: bool = True
    secret_service: str = "nova_email"
    max_fetch_body_chars: int = Field(default=6000, ge=500)


class BrowserConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    channel: Literal["chrome", "msedge", "chromium"] = "chrome"
    headless: bool = False
    user_data_dir: str = r"%LOCALAPPDATA%\assistant\browser_profile"
    timeout_s: float = Field(default=15.0, gt=0)
    max_snapshot_chars: int = Field(default=8000, ge=500)


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    default_tier: Literal["READ", "WRITE", "DESTRUCTIVE"] = "WRITE"
    destructive_tools: list[str] = Field(default_factory=list)


class MCPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class SafetyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_timeout_s: float = Field(default=15.0, gt=0)
    kill_switch_hotkey: str = "<ctrl>+<alt>+<shift>+k"
    kill_switch_backend: Literal["pynput", "keyboard"] = "pynput"
    stop_words: list[str] = Field(default_factory=lambda: ["stop"])

    @field_validator("stop_words")
    @classmethod
    def _normalize_stop_words(cls, values: list[str]) -> list[str]:
        return [v.strip().lower() for v in values if v.strip()]


class AssistantConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    wakeword: WakeWordConfig = Field(default_factory=WakeWordConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    shell: ShellConfig = Field(default_factory=ShellConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    coding: CodingConfig = Field(default_factory=CodingConfig)
    email: EmailConfig = Field(default_factory=EmailConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)

    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    def resolved_audit_log_path(self) -> Path:
        return expand_path(self.app.audit_log_path, self.base_dir)

    def resolved_sqlite_path(self) -> Path:
        return expand_path(self.app.sqlite_path, self.base_dir)

    def resolved_allowed_roots(self) -> tuple[Path, ...]:
        return tuple(
            expand_path(raw, self.base_dir).resolve(strict=False)
            for raw in self.paths.allowed_roots
        )

    def resolved_coding_roots(self) -> tuple[Path, ...]:
        return tuple(
            expand_path(raw, self.base_dir).resolve(strict=False)
            for raw in self.coding.workspace_roots
        )

    def resolved_browser_profile_dir(self) -> Path:
        return expand_path(self.browser.user_data_dir, self.base_dir)


def load_config(config_path: str | Path = "config.yaml") -> AssistantConfig:
    """Loads and validates AssistantConfig from a YAML file."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        raw_data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw_data, dict):
        raise ConfigError(f"Configuration root in {path} must be a mapping.")
    try:
        cfg = AssistantConfig.model_validate(raw_data)
    except Exception as exc:
        raise ConfigError(f"Invalid configuration in {path}: {exc}") from exc
    cfg.base_dir = path.parent
    return cfg


def load_env_file(base_dir: Path | None = None) -> None:
    """Loads .env into process environment without overwriting existing variables."""
    env_path = (base_dir or Path.cwd()) / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)


def _get_api_key(
    env_name: str,
    *,
    required: bool,
) -> str | None:
    value = os.environ.get(env_name, "").strip()
    if value.lower() in _PLACEHOLDER_KEYS:
        if required:
            raise MissingApiKeyError(
                f"Missing {env_name} environment variable. "
                f"Set {env_name} in your PowerShell environment or .env file (see .env.example)."
            )
        return None
    return value


def get_openrouter_api_key(
    cfg: AssistantConfig,
    *,
    required: bool = True,
    load_dotenv_file: bool = False,
) -> str | None:
    """Reads OPENROUTER_API_KEY strictly from the process environment."""
    if load_dotenv_file:
        load_env_file(cfg.base_dir)
    return _get_api_key(cfg.llm.openrouter.api_key_env, required=required)


def get_gemini_api_key(
    cfg: AssistantConfig,
    *,
    required: bool = True,
    load_dotenv_file: bool = False,
) -> str | None:
    """Reads GEMINI_API_KEY strictly from the process environment."""
    if load_dotenv_file:
        load_env_file(cfg.base_dir)
    return _get_api_key(cfg.llm.gemini.api_key_env, required=required)
