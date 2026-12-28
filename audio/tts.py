"""Sentence-streamed TTS (Piper Windows binary or Kokoro-ONNX) with barge-in."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, AsyncIterator, Callable, Protocol

import numpy as np

from config import AssistantConfig, expand_path

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class SentenceSplitter:
    """Buffers streamed LLM tokens and emits complete speakable sentences."""

    def __init__(self, min_chars: int = 12) -> None:
        self._min_chars = min_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        sentences: list[str] = []
        while True:
            match = _SENTENCE_SPLIT_RE.search(self._buf)
            if match is None:
                break
            candidate = self._buf[: match.start()].strip()
            rest = self._buf[match.end() :]
            if len(candidate) >= self._min_chars or "\n" in self._buf[: match.end()]:
                if candidate:
                    sentences.append(candidate)
                self._buf = rest
            else:
                break
        return sentences

    def flush(self) -> list[str]:
        tail = self._buf.strip()
        self._buf = ""
        return [tail] if tail else []


class TTSEngine(Protocol):
    async def speak_stream(
        self,
        sentences: AsyncIterator[str],
        cancel_event: asyncio.Event,
        on_first_chunk: Callable[[], None] | None = None,
    ) -> bool:
        """Speaks sentences in order; returns True if interrupted by cancel/barge-in."""
        ...

    def interrupt(self) -> None: ...


def _prepare_output_stream_args(
    arr: np.ndarray,
    sample_rate: int,
    dtype: str,
    output_device: int | None,
    sd_mod: Any,
) -> tuple[np.ndarray, int, int]:
    """Ensures sample rate and channel count are supported by the output device."""
    channels = 1
    target_sr = sample_rate

    try:
        sd_mod.check_output_settings(
            device=output_device,
            channels=channels,
            dtype=dtype,
            samplerate=target_sr,
        )
        return arr, target_sr, channels
    except Exception:
        pass

    dev_info = dict(sd_mod.query_devices(output_device, kind="output"))
    fallback_sr = int(round(float(dev_info.get("default_samplerate", sample_rate) or sample_rate)))
    max_ch = int(dev_info.get("max_output_channels", 1) or 1)

    for ch in (1, 2) if max_ch >= 2 else (1,):
        for sr in (sample_rate, fallback_sr):
            try:
                sd_mod.check_output_settings(
                    device=output_device,
                    channels=ch,
                    dtype=dtype,
                    samplerate=sr,
                )
                out = arr
                if sr != sample_rate and len(out) > 1:
                    new_len = max(1, int(round(len(out) * sr / sample_rate)))
                    x_old = np.linspace(0.0, 1.0, num=len(out), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
                    resampled = np.interp(x_new, x_old, out[:, 0].astype(np.float32))
                    if dtype == "int16":
                        out = np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)
                    else:
                        out = resampled.astype(np.float32)
                    out = out.reshape(-1, 1)
                if ch == 2 and out.shape[1] == 1:
                    out = np.repeat(out, 2, axis=1)
                return out, sr, ch
            except Exception:
                continue

    return arr, sample_rate, channels


def _play_pcm_interruptible(
    samples: np.ndarray,
    sample_rate: int,
    *,
    output_device: int | None,
    stop_flag: threading.Event,
    on_first_chunk: Callable[[], None] | None,
    first_chunk_emitted: list[bool],
) -> bool:
    """Streams float32/int16 PCM in ~50 ms blocks so barge-in aborts almost immediately."""
    import sounddevice as sd  # type: ignore[import-not-found]

    if len(samples) == 0 or stop_flag.is_set():
        return stop_flag.is_set()

    arr = np.asarray(samples)
    dtype = "int16" if arr.dtype == np.int16 else "float32"
    if dtype == "float32":
        arr = arr.astype(np.float32)
    arr = arr.reshape(-1, 1)

    arr, play_sr, play_ch = _prepare_output_stream_args(
        arr, sample_rate, dtype, output_device, sd
    )

    block = max(256, int(play_sr * 0.05))
    with sd.OutputStream(
        samplerate=play_sr,
        channels=play_ch,
        dtype=dtype,
        device=output_device,
    ) as stream:
        for start in range(0, len(arr), block):
            if stop_flag.is_set():
                return True
            if not first_chunk_emitted[0]:
                first_chunk_emitted[0] = True
                if on_first_chunk is not None:
                    on_first_chunk()
            stream.write(arr[start : start + block])
    return stop_flag.is_set()


class PiperTTS:
    """Piper Windows binary TTS streaming raw PCM sentence-by-sentence."""

    def __init__(
        self,
        *,
        binary_path: Path,
        model_path: Path,
        speaker_id: int = 0,
        output_device: int | None = None,
    ) -> None:
        self.binary_path = binary_path
        self.model_path = model_path
        self.speaker_id = speaker_id
        self.output_device = output_device
        self._stop_flag = threading.Event()
        self._sample_rate = self._read_model_sample_rate()

    def _read_model_sample_rate(self) -> int:
        meta_path = Path(f"{self.model_path}.json")
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                return int(data.get("audio", {}).get("sample_rate", 22050))
            except Exception:
                pass
        return 22050

    def synthesize_pcm(self, sentence: str) -> tuple[np.ndarray, int]:
        if not self.binary_path.is_file():
            raise FileNotFoundError(f"Piper binary not found at {self.binary_path}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Piper voice model not found at {self.model_path}")

        argv = [
            str(self.binary_path),
            "--model",
            str(self.model_path),
            "--speaker",
            str(self.speaker_id),
            "--output-raw",
        ]
        res = subprocess.run(
            argv,
            input=sentence.encode("utf-8"),
            capture_output=True,
            timeout=15,
            check=False,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Piper failed: {err}")
        pcm = np.frombuffer(res.stdout, dtype=np.int16).copy()
        return pcm, self._sample_rate

    def interrupt(self) -> None:
        self._stop_flag.set()

    async def speak_stream(
        self,
        sentences: AsyncIterator[str],
        cancel_event: asyncio.Event,
        on_first_chunk: Callable[[], None] | None = None,
    ) -> bool:
        self._stop_flag.clear()
        first_emitted = [False]

        def _speak_one(sentence: str) -> bool:
            if self._stop_flag.is_set() or cancel_event.is_set():
                return True
            pcm, sr = self.synthesize_pcm(sentence)
            return _play_pcm_interruptible(
                pcm,
                sr,
                output_device=self.output_device,
                stop_flag=self._stop_flag,
                on_first_chunk=on_first_chunk,
                first_chunk_emitted=first_emitted,
            )

        async for sentence in sentences:
            if cancel_event.is_set() or self._stop_flag.is_set():
                return True
            interrupted = await asyncio.to_thread(_speak_one, sentence)
            if interrupted:
                return True
        return False


class KokoroTTS:
    """Kokoro-ONNX TTS streaming float32 PCM sentence-by-sentence."""

    def __init__(
        self,
        *,
        model_path: Path,
        voices_path: Path,
        voice: str = "af_bella",
        output_device: int | None = None,
        engine_instance: Any | None = None,
    ) -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self.voice = voice
        self.output_device = output_device
        self._kokoro = engine_instance
        self._stop_flag = threading.Event()

    def _ensure_engine(self) -> Any:
        if self._kokoro is None:
            from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

            if not self.model_path.is_file() or not self.voices_path.is_file():
                raise FileNotFoundError(
                    f"Kokoro model/voices not found at {self.model_path} / {self.voices_path}"
                )
            self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        return self._kokoro

    def synthesize_pcm(self, sentence: str) -> tuple[np.ndarray, int]:
        kokoro = self._ensure_engine()
        samples, sr = kokoro.create(sentence, voice=self.voice, speed=1.0, lang="en-us")
        return np.asarray(samples, dtype=np.float32), int(sr)

    def interrupt(self) -> None:
        self._stop_flag.set()

    async def speak_stream(
        self,
        sentences: AsyncIterator[str],
        cancel_event: asyncio.Event,
        on_first_chunk: Callable[[], None] | None = None,
    ) -> bool:
        self._stop_flag.clear()
        first_emitted = [False]

        def _speak_one(sentence: str) -> bool:
            if self._stop_flag.is_set() or cancel_event.is_set():
                return True
            samples, sr = self.synthesize_pcm(sentence)
            return _play_pcm_interruptible(
                samples,
                sr,
                output_device=self.output_device,
                stop_flag=self._stop_flag,
                on_first_chunk=on_first_chunk,
                first_chunk_emitted=first_emitted,
            )

        async for sentence in sentences:
            if cancel_event.is_set() or self._stop_flag.is_set():
                return True
            interrupted = await asyncio.to_thread(_speak_one, sentence)
            if interrupted:
                return True
        return False


def create_tts_engine(cfg: AssistantConfig, output_device: int | None = None) -> TTSEngine:
    if cfg.tts.engine == "kokoro":
        return KokoroTTS(
            model_path=expand_path(cfg.tts.kokoro.model_path, cfg.base_dir),
            voices_path=expand_path(cfg.tts.kokoro.voices_path, cfg.base_dir),
            voice=cfg.tts.kokoro.voice,
            output_device=output_device,
        )
    return PiperTTS(
        binary_path=expand_path(cfg.tts.piper.binary_path, cfg.base_dir),
        model_path=expand_path(cfg.tts.piper.model_path, cfg.base_dir),
        speaker_id=cfg.tts.piper.speaker_id,
        output_device=output_device,
    )
