"""Unit tests for audio capture ring buffer, wake word, Silero VAD, STT, TTS, and barge-in."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable
from unittest.mock import patch

import numpy as np
import pytest

from agent import AssistantAgent
from audio.capture import AudioRingBuffer, resolve_audio_device
from audio.pipeline import VoicePipeline
from audio.stt import FasterWhisperSTT, detect_stt_device
from audio.tts import SentenceSplitter, _prepare_output_stream_args
from audio.vad import SileroOnnxVAD
from audio.wakeword import OpenWakeWordDetector, WhisperWakeWordDetector
from config import AssistantConfig
from llm.base import StreamEvent
from llm.router import LLMRouter
from safety.kill_switch import KillSwitch
from storage.sqlite_store import SQLiteStore, TimerWatcher


def test_ring_buffer_wraparound_and_preroll() -> None:
    rb = AudioRingBuffer(capacity_samples=10)
    rb.write(np.arange(1, 7, dtype=np.int16))
    rb.write(np.arange(7, 13, dtype=np.int16))  # total 12 written -> keeps [3..12]
    np.testing.assert_array_equal(rb.read_last(5), np.array([8, 9, 10, 11, 12], dtype=np.int16))
    np.testing.assert_array_equal(rb.read_last(10), np.arange(3, 13, dtype=np.int16))


def test_resolve_audio_device_by_name() -> None:
    devices = [
        {"index": 0, "name": "Speakers (Realtek)", "max_input_channels": 0, "max_output_channels": 2},
        {"index": 1, "name": "Microphone Array (Realtek)", "max_input_channels": 2, "max_output_channels": 0},
        {"index": 2, "name": "Headset Microphone (Logitech USB)", "max_input_channels": 1, "max_output_channels": 0},
    ]
    assert resolve_audio_device("Headset", kind="input", devices=devices) == 2
    assert resolve_audio_device("Speakers (Realtek)", kind="output", devices=devices) == 0
    with pytest.raises(RuntimeError, match="Available input devices"):
        resolve_audio_device("Nonexistent Mic", kind="input", devices=devices)


def test_wake_word_threshold_and_cooldown() -> None:
    now = [100.0]

    class _FakeWakeModel:
        def __init__(self) -> None:
            self.scores = [0.2, 0.75, 0.85, 0.80]

        def predict(self, _pcm: np.ndarray) -> dict[str, float]:
            val = self.scores.pop(0)
            return {"hey_jarvis": val}

        def reset(self) -> None:
            pass

    det = OpenWakeWordDetector(
        phrase="hey jarvis",
        threshold=0.5,
        cooldown_s=2.0,
        clock=lambda: now[0],
        model_instance=_FakeWakeModel(),
    )
    frame = np.zeros(1280, dtype=np.int16)
    assert det.process_frame(frame) is False
    assert det.process_frame(frame) is True
    # Still within 2.0s cooldown -> suppressed
    now[0] += 1.0
    assert det.process_frame(frame) is False
    # After cooldown expires -> fires again
    now[0] += 1.5
    assert det.process_frame(frame) is True


def test_silero_vad_endpoints_after_600ms_silence() -> None:
    probs = [0.1, 0.9, 0.85] + [0.05] * 25  # 512 samples = 32ms; 19 chunks = 608ms silence

    class _FakeSession:
        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input"), SimpleNamespace(name="state"), SimpleNamespace(name="sr")]

        def run(self, _out: Any, feed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            p = probs.pop(0) if probs else 0.05
            return np.array([[p]], dtype=np.float32), feed["state"]

    vad = SileroOnnxVAD(
        sample_rate=16000,
        threshold=0.5,
        silence_endpoint_ms=600,
        session=_FakeSession(),
    )
    chunk = np.zeros(512, dtype=np.int16)
    assert vad.process_frame(chunk) == "silence"
    assert vad.process_frame(chunk) == "speech"
    assert vad.process_frame(chunk) == "speech"
    states = [vad.process_frame(chunk) for _ in range(19)]
    assert "endpoint" in states


def test_silero_vad_prepends_64_sample_context_and_scales_int16() -> None:
    feeds: list[np.ndarray] = []

    class _ContextSession:
        def get_inputs(self) -> list[Any]:
            return [
                SimpleNamespace(name="input"),
                SimpleNamespace(name="state"),
                SimpleNamespace(name="sr"),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            feeds.append(np.array(feed["input"], copy=True))
            return np.array([[0.9]], dtype=np.float32), feed["state"]

    vad = SileroOnnxVAD(session=_ContextSession())
    chunk = (np.arange(512, dtype=np.int16) + 1)
    assert vad.process_frame(chunk) == "speech"
    assert vad.process_frame(chunk) == "speech"

    assert feeds[0].shape == (1, 576)
    np.testing.assert_allclose(feeds[0][0, :64], np.zeros(64), atol=0)
    np.testing.assert_allclose(
        feeds[0][0, 64:], chunk.astype(np.float32) / 32768.0, rtol=1e-6
    )
    np.testing.assert_allclose(feeds[1][0, :64], feeds[0][0, -64:], rtol=0, atol=0)


def test_detect_stt_device_and_rtf(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("ctranslate2.get_cuda_device_count", return_value=1):
        dev, ctype = detect_stt_device("auto")
        assert (dev, ctype) == ("cuda", "float16")

    with (
        patch("ctranslate2.get_cuda_device_count", return_value=0),
        patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))}),
    ):
        dev, ctype = detect_stt_device("auto")
        assert (dev, ctype) == ("cpu", "int8")

    class _FakeWhisper:
        def transcribe(self, floats: np.ndarray, **_kw: Any) -> tuple[list[Any], Any]:
            return [SimpleNamespace(text="open notepad")], None

    stt = FasterWhisperSTT(model_instance=_FakeWhisper())
    text, rtf = stt.transcribe(np.zeros(16000, dtype=np.int16))
    assert text == "open notepad"
    assert rtf >= 0.0
    assert "rtf=" in capsys.readouterr().out


def test_stt_runtime_cuda_dll_error_falls_back_to_cpu() -> None:
    class _BrokenCudaModel:
        def transcribe(self, *_a: Any, **_kw: Any) -> tuple[list[Any], Any]:
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

    class _CpuModel:
        def transcribe(self, *_a: Any, **_kw: Any) -> tuple[list[Any], Any]:
            return [SimpleNamespace(text="hello")], None

    stt = FasterWhisperSTT(device="cpu", model_instance=_BrokenCudaModel())
    stt.device = "cuda"
    stt.compute_type = "float16"

    with patch("faster_whisper.WhisperModel", return_value=_CpuModel()):
        text, _rtf = stt.transcribe(np.zeros(16000, dtype=np.int16))
    assert text == "hello"
    assert stt.device == "cpu"
    assert stt.compute_type == "int8"


def test_sentence_splitter() -> None:
    sp = SentenceSplitter(min_chars=8)
    assert sp.feed("Hello ") == []
    assert sp.feed("world! How ") == ["Hello world!"]
    assert sp.feed("are you?") == []
    assert sp.flush() == ["How are you?"]


async def test_voice_pipeline_silence_skips_stt(tmp_path: Path) -> None:
    cfg = AssistantConfig()
    cfg.vad.no_speech_timeout_s = 0.03
    cfg.vad.max_utterance_s = 0.5
    cfg.vad.energy_threshold = 300

    class _SilentCapture:
        def get_pre_roll(self, _ms: int) -> np.ndarray:
            return np.zeros(320, dtype=np.int16)

        def read_block(self, _timeout: float = 0.1) -> np.ndarray:
            time.sleep(0.005)
            return np.zeros(1280, dtype=np.int16)

        def drain(self) -> None:
            pass

    class _SilentVAD:
        last_prob = 0.0

        def reset(self) -> None:
            pass

        def process_frame(self, _frame: np.ndarray) -> str:
            return "silence"

    class _CountingSTT:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, _audio: np.ndarray) -> tuple[str, float]:
            self.calls += 1
            return "hallucinated text", 0.1

    class _NoopTTS:
        def interrupt(self) -> None:
            pass

        async def speak_stream(
            self,
            sentences: AsyncIterator[str],
            cancel_event: asyncio.Event,
            on_first_chunk: Callable[[], None] | None = None,
        ) -> bool:
            async for _ in sentences:
                pass
            return False

    class _NoopBackend:
        name = "ollama"
        model = "test"
        ttft_timeout_s = 3.0

        async def stream_chat(self, *_a: Any, **_kw: Any) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(kind="done")

        async def close(self) -> None:
            pass

    store = SQLiteStore(tmp_path / "db.sqlite")
    try:
        router = LLMRouter(default_backend="ollama", ollama=_NoopBackend(), openrouter=None)  # type: ignore[arg-type]
        agent = AssistantAgent(cfg=cfg, router=router)
        stt = _CountingSTT()
        pipeline = VoicePipeline(
            cfg=cfg,
            agent=agent,
            kill_switch=KillSwitch(),
            timer_watcher=TimerWatcher(store=store, on_toast=lambda _t, _m: None),
            capture=_SilentCapture(),  # type: ignore[arg-type]
            wakeword=SimpleNamespace(reset=lambda: None),  # type: ignore[arg-type]
            vad=_SilentVAD(),  # type: ignore[arg-type]
            stt=stt,  # type: ignore[arg-type]
            tts=_NoopTTS(),  # type: ignore[arg-type]
        )
        assert await pipeline.run_once_after_wake({"stop"}) is False
        assert stt.calls == 0
    finally:
        store.close()


async def test_voice_pipeline_barge_in_cancels_tts(tmp_path: Path) -> None:
    cfg = AssistantConfig()
    cfg.tts.barge_in = True

    class _FakeBackend:
        name = "ollama"
        model = "llama3.2:latest"
        ttft_timeout_s = 3.0

        async def stream_chat(self, _msgs: list[dict[str, Any]], tools: Any = None) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(kind="text_delta", text="First sentence here. ")
            await asyncio.sleep(0.05)
            yield StreamEvent(kind="text_delta", text="Second sentence here.")
            yield StreamEvent(kind="done")

        async def close(self) -> None:
            pass

    class _FakeCapture:
        def __init__(self) -> None:
            self.n = 0

        def get_pre_roll(self, _ms: int) -> np.ndarray:
            return np.zeros(320, dtype=np.int16)

        def read_block(self, _timeout: float = 0.1) -> np.ndarray:
            self.n += 1
            return np.ones(1280, dtype=np.int16)

        def drain(self) -> None:
            pass

    class _FakeVAD:
        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            self.calls = 0

        def process_frame(self, _frame: np.ndarray) -> str:
            self.calls += 1
            return "speech" if self.calls == 1 else "endpoint"

    class _FakeWake:
        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            pass

        def process_frame(self, _frame: np.ndarray) -> bool:
            self.calls += 1
            return self.calls >= 2  # trigger barge-in during playback

    class _FakeSTT:
        def transcribe(self, _audio: np.ndarray) -> tuple[str, float]:
            return "tell me a story", 0.1

    class _FakeTTS:
        def __init__(self) -> None:
            self.interrupted = False

        def interrupt(self) -> None:
            self.interrupted = True

        async def speak_stream(
            self,
            sentences: AsyncIterator[str],
            cancel_event: asyncio.Event,
            on_first_chunk: Callable[[], None] | None = None,
        ) -> bool:
            async for _s in sentences:
                if on_first_chunk:
                    on_first_chunk()
                while not cancel_event.is_set() and not self.interrupted:
                    await asyncio.sleep(0.01)
                return True
            return False

    class _FakeObserver:
        def __init__(self) -> None:
            self.states: list[tuple[str, str]] = []
            self.logs: list[tuple[str, str, str]] = []
            self.models: list[str] = []
            self.audio_levels: list[float] = []
            self.tools: list[tuple[str, str, str]] = []

        def set_state(self, state: str, detail: str = "") -> None:
            self.states.append((state, detail))

        def set_model(self, model_name: str) -> None:
            self.models.append(model_name)

        def set_active_tool(
            self, tool_name: str, detail: str = "", status: str = "RUNNING"
        ) -> None:
            self.tools.append((tool_name, detail, status))

        def set_audio_level(self, level: float) -> None:
            self.audio_levels.append(level)

        def log(self, speaker: str, message: str, tag: str = "status") -> None:
            self.logs.append((speaker, message, tag))

    store = SQLiteStore(tmp_path / "db.sqlite")
    try:
        router = LLMRouter(default_backend="ollama", ollama=_FakeBackend(), openrouter=None)  # type: ignore[arg-type]
        agent = AssistantAgent(cfg=cfg, router=router)
        tts = _FakeTTS()
        observer = _FakeObserver()
        pipeline = VoicePipeline(
            cfg=cfg,
            agent=agent,
            kill_switch=KillSwitch(),
            timer_watcher=TimerWatcher(store=store, on_toast=lambda _t, _m: None),
            capture=_FakeCapture(),  # type: ignore[arg-type]
            wakeword=_FakeWake(),  # type: ignore[arg-type]
            vad=_FakeVAD(),  # type: ignore[arg-type]
            stt=_FakeSTT(),  # type: ignore[arg-type]
            tts=tts,  # type: ignore[arg-type]
            observer=observer,
        )
        should_skip_wake = await pipeline.run_once_after_wake({"stop"})
        assert tts.interrupted is True
        assert should_skip_wake is True
        assert ("YOU", "tell me a story", "user") in observer.logs
        assert any(state == "THINKING" for state, _ in observer.states)
        assert any(state == "SPEAKING" for state, _ in observer.states)
        assert any(state == "LISTENING" for state, _ in observer.states)
        assert observer.models == ["ollama // llama3.2:latest"]
        assert observer.audio_levels
    finally:
        store.close()


def test_prepare_output_stream_args_resamples_and_upmixes_when_needed() -> None:
    class _FakeSD:
        def query_devices(self, _dev: Any, kind: str = "output") -> dict[str, Any]:
            assert kind == "output"
            return {"default_samplerate": 48000.0, "max_output_channels": 2}

        def check_output_settings(
            self,
            *,
            device: Any,
            channels: int,
            dtype: str,
            samplerate: int,
        ) -> None:
            if channels != 2 or samplerate != 48000:
                raise ValueError("Unsupported format")

    pcm = np.linspace(-1000, 1000, num=2205, dtype=np.int16).reshape(-1, 1)
    out, sr, ch = _prepare_output_stream_args(pcm, 22050, "int16", 13, _FakeSD())
    assert sr == 48000
    assert ch == 2
    assert out.dtype == np.int16
    assert out.shape[1] == 2
    assert out.shape[0] == 4800
    np.testing.assert_array_equal(out[:, 0], out[:, 1])


def test_whisper_wakeword_vad_gating_and_variants() -> None:
    class _FakeSTT:
        def __init__(self, responses: list[str]) -> None:
            self.responses = list(responses)
            self.calls = 0

        def ensure_loaded(self) -> None:
            pass

        def transcribe(self, _audio: np.ndarray) -> tuple[str, float]:
            self.calls += 1
            return (self.responses.pop(0) if self.responses else ""), 0.1

    class _FakeVAD:
        def __init__(self, probs: list[float]) -> None:
            self.probs = list(probs)
            self.threshold = 0.5
            self.last_prob = 0.0

        def reset(self) -> None:
            self.last_prob = 0.0

        def process_frame(self, _frame: np.ndarray) -> str:
            self.last_prob = self.probs.pop(0) if self.probs else 0.0
            return "speech" if self.last_prob >= self.threshold else "silence"

    # Loud non-speech noise (VAD prob 0.05) should not trigger STT at all.
    stt_noise = _FakeSTT(["hallucinated"])
    vad_noise = _FakeVAD([0.05] * 12)
    det_noise = WhisperWakeWordDetector(
        phrase="hey nova",
        engine=stt_noise,
        vad=vad_noise,
        energy_threshold=0.008,
        min_voiced_s=0.16,
        trailing_silence_ms=160,
        warm_up=False,
    )
    loud_frame = np.full(1280, 3000, dtype=np.int16)
    for _ in range(12):
        assert det_noise.process_frame(loud_frame) is False
    assert stt_noise.calls == 0

    # Real speech (VAD prob 0.9) with Whisper variant "hey noah, open chrome" triggers and extracts command.
    now = [100.0]
    stt_speech = _FakeSTT(["hey noah, open chrome"])
    vad_speech = _FakeVAD([0.9, 0.9, 0.9, 0.05, 0.05])
    det_speech = WhisperWakeWordDetector(
        phrase="hey nova",
        engine=stt_speech,
        vad=vad_speech,
        energy_threshold=0.008,
        min_voiced_s=0.16,
        trailing_silence_ms=160,
        clock=lambda: now[0],
        warm_up=False,
    )
    silent_frame = np.zeros(1280, dtype=np.int16)
    assert det_speech.process_frame(loud_frame) is False
    assert det_speech.process_frame(loud_frame) is False
    assert det_speech.process_frame(loud_frame) is False
    assert det_speech.process_frame(silent_frame) is False
    assert det_speech.process_frame(silent_frame) is True
    assert det_speech.consume_pending_command() == "open chrome"

    # Two-word "hey no va" also matches and strips filler words.
    now[0] += 5.0
    stt_split = _FakeSTT(["hey no va please check time"])
    det_split = WhisperWakeWordDetector(
        phrase="hey nova",
        engine=stt_split,
        vad=_FakeVAD([0.9, 0.9, 0.9, 0.05, 0.05]),
        energy_threshold=0.008,
        min_voiced_s=0.16,
        trailing_silence_ms=160,
        clock=lambda: now[0],
        warm_up=False,
    )
    for f in (loud_frame, loud_frame, loud_frame, silent_frame):
        assert det_split.process_frame(f) is False
    assert det_split.process_frame(silent_frame) is True
    assert det_split.consume_pending_command() == "check time"
