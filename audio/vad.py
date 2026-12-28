"""Silero VAD via ONNX Runtime with configurable silence endpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np


class SileroOnnxVAD:
    """Supports Silero VAD v4 (h/c) and v5 (state) ONNX models on CPU."""

    def __init__(
        self,
        *,
        model_path: str | Path = "models/silero_vad.onnx",
        sample_rate: int = 16000,
        threshold: float = 0.5,
        silence_endpoint_ms: int = 600,
        session: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.silence_endpoint_ms = silence_endpoint_ms
        self._session = session
        self._chunk_samples = 512 if sample_rate == 16000 else 256
        self._context_samples = 64 if sample_rate == 16000 else 32
        self._remainder = np.zeros(0, dtype=np.float32)
        # Silero v5 expects the previous window's tail prepended to each 512-sample
        # chunk (576 input samples at 16 kHz). Without this context the model
        # returns near-zero probabilities even on loud, clear speech.
        self._context = np.zeros(self._context_samples, dtype=np.float32)

        # State tensors (auto-selected for v4 vs v5 on first run)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._input_names: set[str] | None = None

        self._speech_started = False
        self._silence_samples = 0
        self._endpoint_samples = int(self.sample_rate * self.silence_endpoint_ms / 1000.0)
        self.last_prob: float = 0.0

    def _ensure_session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort  # type: ignore[import-not-found]

            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Silero VAD ONNX model not found at {self.model_path}. "
                    "Run setup.ps1 to download models."
                )
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        if self._input_names is None:
            self._input_names = {inp.name for inp in self._session.get_inputs()}
        return self._session

    def _infer_chunk(self, chunk_512: np.ndarray) -> float:
        sess = self._ensure_session()
        assert self._input_names is not None
        chunk = chunk_512.reshape(-1).astype(np.float32)
        sr = np.array(self.sample_rate, dtype=np.int64)

        if "state" in self._input_names:
            # Silero v5: input = [previous 64-sample context, current 512 samples].
            x = np.concatenate((self._context, chunk)).reshape(1, -1)
            out, new_state = sess.run(
                None,
                {"input": x, "state": self._state, "sr": sr},
            )
            self._state = new_state
            self._context = x[0, -self._context_samples :].copy()
            prob = float(np.asarray(out).reshape(-1)[0])
        else:
            # Silero v4: h/c state, no context window.
            x = chunk.reshape(1, -1)
            out, new_h, new_c = sess.run(
                None,
                {"input": x, "h": self._h, "c": self._c, "sr": sr},
            )
            self._h = new_h
            self._c = new_c
            prob = float(np.asarray(out).reshape(-1)[0])

        self.last_prob = prob
        return prob

    def process_frame(
        self, pcm_16k: np.ndarray
    ) -> Literal["silence", "speech", "endpoint"]:
        arr = np.asarray(pcm_16k)
        if arr.dtype == np.int16:
            floats = arr.astype(np.float32) / 32768.0
        else:
            floats = arr.astype(np.float32)
        floats = floats.reshape(-1)

        if len(self._remainder) > 0:
            floats = np.concatenate((self._remainder, floats))

        pos = 0
        latest_state: Literal["silence", "speech", "endpoint"] = (
            "speech" if self._speech_started else "silence"
        )
        while pos + self._chunk_samples <= len(floats):
            chunk = floats[pos : pos + self._chunk_samples]
            pos += self._chunk_samples
            prob = self._infer_chunk(chunk)
            if prob >= self.threshold:
                self._speech_started = True
                self._silence_samples = 0
                latest_state = "speech"
            elif self._speech_started:
                self._silence_samples += self._chunk_samples
                if self._silence_samples >= self._endpoint_samples:
                    self._remainder = np.zeros(0, dtype=np.float32)
                    return "endpoint"
                latest_state = "speech"
            else:
                latest_state = "silence"

        self._remainder = floats[pos:].copy()
        return latest_state

    def reset(self) -> None:
        self._state.fill(0)
        self._h.fill(0)
        self._c.fill(0)
        self._context.fill(0)
        self._remainder = np.zeros(0, dtype=np.float32)
        self._speech_started = False
        self._silence_samples = 0
        self.last_prob = 0.0
