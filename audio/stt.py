"""faster-whisper STT with automatic CUDA float16 / CPU int8 selection and RTF logging."""

from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Any

import numpy as np


def detect_stt_device(
    preferred: str = "auto",
    *,
    cpu_compute_type: str = "int8",
    cuda_compute_type: str = "float16",
) -> tuple[str, str]:
    pref = preferred.strip().lower()
    if pref == "cpu":
        return "cpu", cpu_compute_type

    has_cuda = False
    try:
        import ctranslate2  # type: ignore[import-not-found]

        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_cuda = False

    if not has_cuda:
        try:
            import torch  # type: ignore[import-not-found]

            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            has_cuda = False

    if pref == "cuda":
        if has_cuda:
            return "cuda", cuda_compute_type
        return "cpu", cpu_compute_type

    if has_cuda:
        return "cuda", cuda_compute_type
    return "cpu", cpu_compute_type


class FasterWhisperSTT:
    """Local faster-whisper speech-to-text engine."""

    def __init__(
        self,
        *,
        model_name: str = "base.en",
        device: str = "auto",
        cpu_compute_type: str = "int8",
        cuda_compute_type: str = "float16",
        beam_size: int = 1,
        sample_rate: int = 16000,
        model_instance: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.beam_size = beam_size
        self.sample_rate = sample_rate
        self.device, self.compute_type = detect_stt_device(
            device,
            cpu_compute_type=cpu_compute_type,
            cuda_compute_type=cuda_compute_type,
        )
        self._cpu_compute_type = cpu_compute_type
        self._model = model_instance

    def _fallback_to_cpu(self, reason: Exception) -> Any:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        print(
            f"[STT] CUDA failed ({reason}); falling back to CPU {self._cpu_compute_type}.",
            file=sys.stderr,
        )
        self.device = "cpu"
        self.compute_type = self._cpu_compute_type
        self._model = WhisperModel(
            self.model_name,
            device="cpu",
            compute_type=self._cpu_compute_type,
        )
        return self._model

    def ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        if self.device == "cuda" and os.name == "nt":
            try:
                ctypes.WinDLL("cublas64_12.dll")
            except OSError as exc:
                return self._fallback_to_cpu(exc)

        try:
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as exc:
            if self.device == "cuda":
                self._fallback_to_cpu(exc)
            else:
                raise
        return self._model

    def transcribe(self, audio_16k: np.ndarray) -> tuple[str, float]:
        arr = np.asarray(audio_16k)
        if arr.size == 0:
            return "", 0.0
        if arr.dtype == np.int16:
            floats = arr.astype(np.float32) / 32768.0
        else:
            floats = arr.astype(np.float32)
        floats = floats.reshape(-1)

        audio_dur_s = max(len(floats) / float(self.sample_rate), 1e-6)
        model = self.ensure_loaded()
        t0 = time.perf_counter()
        try:
            segments, _info = model.transcribe(
                floats,
                beam_size=self.beam_size,
                language="en",
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            text = " ".join(
                seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
            ).strip()
        except RuntimeError as exc:
            if self.device == "cuda" and any(
                tok in str(exc).lower() for tok in ("cublas", "cudnn", "cuda", "library")
            ):
                model = self._fallback_to_cpu(exc)
                t0 = time.perf_counter()
                segments, _info = model.transcribe(
                    floats,
                    beam_size=self.beam_size,
                    language="en",
                    vad_filter=False,
                    condition_on_previous_text=False,
                    without_timestamps=True,
                )
                text = " ".join(
                    seg.text.strip()
                    for seg in segments
                    if getattr(seg, "text", "").strip()
                ).strip()
            else:
                raise
        elapsed_s = time.perf_counter() - t0
        rtf = elapsed_s / audio_dur_s
        print(
            f"[STT] model={self.model_name} device={self.device}/{self.compute_type} "
            f"audio={audio_dur_s:.2f}s proc={elapsed_s*1000:.0f}ms rtf={rtf:.2f}"
        )
        return text, rtf
