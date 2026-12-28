"""Wake-word detection for openWakeWord phrases and custom names such as \"Nova\".

openWakeWord only ships pretrained models for a fixed set of phrases (\"hey jarvis\",
\"alexa\", etc.). For an arbitrary phrase like \"hey nova\", this module provides a
fully local fallback that segments speech and verifies the name with faster-whisper.
"""

from __future__ import annotations

from collections import deque
import difflib
from pathlib import Path
import re
import time
from typing import Any, Callable

import numpy as np

# Phrases that have an official openWakeWord ONNX model available for download.
OPENWAKEWORD_PHRASES = {"alexa", "hey_mycroft", "hey_rhasspy", "hey_jarvis"}


def normalize_wake_phrase(phrase: str) -> str:
    return "_".join(phrase.strip().lower().split())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class OpenWakeWordDetector:
    """Runs openWakeWord inference on 16 kHz int16 PCM frames."""

    supports_barge_in = True

    def __init__(
        self,
        *,
        phrase: str = "hey nova",
        model_path: str | None = None,
        threshold: float = 0.5,
        cooldown_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
        model_instance: Any | None = None,
    ) -> None:
        self.phrase = phrase
        self.model_key = normalize_wake_phrase(phrase)
        self.model_path = model_path
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._last_trigger_ts: float = -1e9
        self._model = model_instance

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        from openwakeword.model import Model  # type: ignore[import-not-found]
        import openwakeword  # type: ignore[import-not-found]

        if self.model_path:
            p = Path(self.model_path)
            if not p.is_file():
                raise FileNotFoundError(f"Custom wake-word model not found: {p}")
            self._model = Model(wakeword_models=[str(p)], inference_framework="onnx")
        else:
            try:
                self._model = Model(
                    wakeword_models=[self.model_key], inference_framework="onnx"
                )
            except Exception:
                # Download default pretrained wake-word models on first use if absent.
                openwakeword.utils.download_models()
                self._model = Model(
                    wakeword_models=[self.model_key], inference_framework="onnx"
                )
        return self._model

    def process_frame(self, pcm_16k_int16: np.ndarray) -> bool:
        now = self._clock()
        if now - self._last_trigger_ts < self.cooldown_s:
            return False

        model = self._ensure_model()
        scores = model.predict(pcm_16k_int16)
        if not isinstance(scores, dict):
            return False

        best_score = 0.0
        for name, val in scores.items():
            if self.model_key in name.lower() or len(scores) == 1:
                best_score = max(best_score, float(val))

        if best_score >= self.threshold:
            self._last_trigger_ts = now
            return True
        return False

    def reset(self) -> None:
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()


class WhisperWakeWordDetector:
    """Energy-segments speech and verifies an arbitrary wake name with local Whisper.

    This is used for phrases without an openWakeWord model, notably \"hey nova\".
    It only transcribes short speech segments, so idle CPU usage is near zero.
    """

    supports_barge_in = False

    _LEADING_WAKE_WORDS = {
        "hey",
        "hi",
        "hello",
        "okay",
        "ok",
        "yo",
        "please",
        "hay",
        "a",
    }

    _EXACT_ALIASES = {"nova", "novah", "novas", "novak", "novaa"}
    _CONTEXTUAL_ALIASES = {"noah", "nora", "nava"}

    def __init__(
        self,
        *,
        phrase: str = "hey nova",
        model_name: str = "base.en",
        engine: Any | None = None,
        vad: Any | None = None,
        energy_threshold: float = 0.0025,
        cooldown_s: float = 2.0,
        min_voiced_s: float = 0.25,
        trailing_silence_ms: int = 350,
        max_segment_s: float = 3.0,
        sample_rate: int = 16000,
        clock: Callable[[], float] = time.monotonic,
        debug: bool = False,
        warm_up: bool = True,
    ) -> None:
        self.phrase = phrase
        keyword_parts = [
            part for part in normalize_wake_phrase(phrase).split("_") if part
        ]
        self.keyword = keyword_parts[-1] if keyword_parts else "nova"
        self.model_name = model_name
        self._engine = engine
        self._vad = vad
        self.energy_threshold = float(energy_threshold)
        self.cooldown_s = cooldown_s
        self.min_voiced_s = float(min_voiced_s)
        self.trailing_silence_ms = int(trailing_silence_ms)
        self.max_segment_s = float(max_segment_s)
        self.sample_rate = int(sample_rate)
        self._clock = clock
        self.debug = debug
        self._warm_up = warm_up

        # 0.4 s of pre-roll preserves the start of the name when energy rises.
        self._pre_roll: deque[np.ndarray] = deque(maxlen=5)
        self._segment: list[np.ndarray] = []
        self._segment_s = 0.0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        self._loud_run = 0
        self._in_speech = False
        self._last_trigger_ts = -1e9
        self._warmed = False
        self.last_transcript = ""
        self._pending_command: str | None = None

    def _ensure_model(self) -> Any:
        if self._engine is None:
            from audio.stt import FasterWhisperSTT

            self._engine = FasterWhisperSTT(model_name=self.model_name)
        ensure = getattr(self._engine, "ensure_loaded", None)
        if ensure is not None:
            ensure()
        if self._warm_up and not self._warmed:
            self._warmed = True
            try:
                self._engine.transcribe(
                    np.zeros(int(self.sample_rate * 0.3), dtype=np.int16)
                )
            except Exception:
                pass
        if self._vad is not None and hasattr(self._vad, "_ensure_session"):
            self._vad._ensure_session()
        return self._engine

    def _transcribe(self, frames: list[np.ndarray]) -> str:
        if not frames:
            return ""
        audio = np.concatenate(frames)
        if len(audio) < int(self.sample_rate * 0.2):
            return ""
        engine = self._ensure_model()
        text, _rtf = engine.transcribe(audio)
        return (text or "").strip()

    def _keyword_span(self, words: list[str]) -> tuple[int, int] | None:
        limit = len(words)
        for i in range(limit):
            raw_word = words[i]
            word = raw_word[:-2] if raw_word.endswith("'s") else raw_word
            has_lead = i > 0 and words[i - 1] in self._LEADING_WAKE_WORDS
            if self._word_matches(word, has_lead=has_lead):
                if i == 0 or has_lead or (i <= 2 and limit <= 6):
                    return i, i + 1
            if (
                self.keyword == "nova"
                and i + 1 < limit
                and word == "no"
                and words[i + 1] in {"va", "var", "vah"}
                and (i == 0 or has_lead)
            ):
                return i, i + 2
        return None

    def _keyword_index(self, words: list[str]) -> int | None:
        span = self._keyword_span(words)
        return span[0] if span is not None else None

    def _word_matches(self, word: str, *, has_lead: bool = False) -> bool:
        if word == self.keyword:
            return True
        if self.keyword == "nova":
            if word in self._EXACT_ALIASES:
                return True
            if has_lead and word in self._CONTEXTUAL_ALIASES:
                return True
        if len(word) >= 4:
            # Tolerate common Whisper spellings such as "novah", "novas", "novak".
            return difflib.SequenceMatcher(None, self.keyword, word).ratio() >= 0.80
        return False

    def _extract_command(self, text: str) -> str | None:
        words = _tokens(text)
        span = self._keyword_span(words)
        if span is None:
            return None
        remainder = words[span[1] :]
        while remainder and remainder[0] in {"please", "um", "uh", "er"}:
            remainder = remainder[1:]
        return " ".join(remainder).strip() or None

    def process_frame(self, pcm_16k_int16: np.ndarray) -> bool:
        now = self._clock()
        if now - self._last_trigger_ts < self.cooldown_s:
            self._clear_segment()
            return False

        frame = np.asarray(pcm_16k_int16, dtype=np.int16).reshape(-1)
        if frame.size == 0:
            return False

        self._pre_roll.append(frame)
        frame_s = frame.size / float(self.sample_rate)
        samples = frame.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
        loud = rms >= self.energy_threshold
        if loud and self._vad is not None:
            self._vad.process_frame(frame)
            vad_prob = float(getattr(self._vad, "last_prob", 1.0))
            vad_thresh = float(getattr(self._vad, "threshold", 0.5))
            loud = vad_prob >= vad_thresh
        elif self._vad is not None:
            self._vad.process_frame(frame)

        if not self._in_speech:
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run < 2:
                return False
            # Current frame is already in pre-roll; avoid appending it twice.
            self._segment = list(self._pre_roll)[:-1]
            self._in_speech = True
            self._segment_s = sum(len(f) for f in self._segment) / self.sample_rate
            self._voiced_s = frame_s * (self._loud_run - 1)
            self._silence_s = 0.0

        self._segment.append(frame)
        self._segment_s += frame_s
        if loud:
            self._voiced_s += frame_s
            self._silence_s = 0.0
        else:
            self._silence_s += frame_s

        if (
            self._silence_s * 1000.0 >= self.trailing_silence_ms
            or self._segment_s >= self.max_segment_s
        ):
            return self._finalize(now)
        return False

    def _finalize(self, now: float) -> bool:
        segment = self._segment
        voiced_s = self._voiced_s
        self._clear_segment()
        if voiced_s < self.min_voiced_s:
            return False
        try:
            text = self._transcribe(segment)
        except Exception as exc:
            print(f"[Wake] Wake-word transcription failed: {exc}")
            return False
        if not text:
            return False
        if self.debug:
            print(f"[Wake] Heard: {text!r}")
        if self._keyword_index(_tokens(text)) is None:
            return False

        self.last_transcript = text
        self._pending_command = self._extract_command(text)
        self._last_trigger_ts = now
        print(f"[Wake] Nova detected: {text!r}")
        return True

    def _clear_segment(self) -> None:
        self._pre_roll.clear()
        self._segment = []
        self._segment_s = 0.0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        self._loud_run = 0
        self._in_speech = False
        if self._vad is not None and hasattr(self._vad, "reset"):
            self._vad.reset()

    def consume_pending_command(self) -> str | None:
        command = self._pending_command
        self._pending_command = None
        return command

    def reset(self) -> None:
        self._clear_segment()
        self._pending_command = None
