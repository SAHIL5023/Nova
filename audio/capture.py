"""16 kHz mono sounddevice audio capture with ring buffer and named device lookup."""

from __future__ import annotations

import queue
import threading
from typing import Any

import numpy as np


def list_audio_devices() -> list[dict[str, Any]]:
    import sounddevice as sd  # type: ignore[import-not-found]

    devices = sd.query_devices()
    return [dict(dev, index=idx) for idx, dev in enumerate(devices)]


def resolve_audio_device(
    device_name: str | None,
    *,
    kind: str = "input",
    devices: list[dict[str, Any]] | None = None,
) -> int | None:
    """Finds a sounddevice index by exact or substring device name."""
    if device_name is None or not device_name.strip():
        return None
    target = device_name.strip().lower()
    all_devs = devices if devices is not None else list_audio_devices()
    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"

    capable = [
        (int(d.get("index", idx)), str(d.get("name", "")))
        for idx, d in enumerate(all_devs)
        if int(d.get(channel_key, 0) or 0) > 0
    ]

    exact = [idx for idx, name in capable if name.lower() == target]
    if exact:
        return exact[0]

    partial = [idx for idx, name in capable if target in name.lower()]
    if partial:
        return partial[0]

    avail = ", ".join(f"[{idx}] {name}" for idx, name in capable) or "(none)"
    raise RuntimeError(
        f"Configured {kind} audio device '{device_name}' not found. Available {kind} devices: {avail}"
    )


class AudioRingBuffer:
    """Fixed-capacity circular buffer for 16 kHz PCM samples."""

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=np.int16)
        self._write_pos = 0
        self._filled = 0
        self._lock = threading.Lock()

    def write(self, frame: np.ndarray) -> None:
        samples = np.asarray(frame, dtype=np.int16).reshape(-1)
        n = len(samples)
        if n == 0:
            return
        with self._lock:
            if n >= self.capacity:
                self._buf[:] = samples[-self.capacity :]
                self._write_pos = 0
                self._filled = self.capacity
                return
            end_pos = self._write_pos + n
            if end_pos <= self.capacity:
                self._buf[self._write_pos : end_pos] = samples
            else:
                first = self.capacity - self._write_pos
                self._buf[self._write_pos :] = samples[:first]
                self._buf[: n - first] = samples[first:]
            self._write_pos = end_pos % self.capacity
            self._filled = min(self.capacity, self._filled + n)

    def read_last(self, num_samples: int) -> np.ndarray:
        if num_samples <= 0:
            return np.zeros(0, dtype=np.int16)
        with self._lock:
            take = min(int(num_samples), self._filled)
            if take == 0:
                return np.zeros(0, dtype=np.int16)
            start = (self._write_pos - take) % self.capacity
            if start < self._write_pos:
                return self._buf[start : self._write_pos].copy()
            return np.concatenate((self._buf[start:], self._buf[: self._write_pos])).copy()

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0)
            self._write_pos = 0
            self._filled = 0


class SoundDeviceCapture:
    """Continuous 16 kHz mono capture into a ring buffer and frame queue."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        block_size: int = 1280,
        ring_buffer_seconds: float = 5.0,
        input_device_name: str | None = None,
        input_gain: float = 1.0,
        agc: bool = True,
        agc_target_peak: float = 0.5,
        agc_max_gain: float = 12.0,
        agc_noise_gate: float = 0.0002,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size
        self.input_device_name = input_device_name
        self.input_gain = max(0.1, float(input_gain))
        self.agc_enabled = bool(agc)
        self.agc_target_peak = min(max(float(agc_target_peak), 0.05), 1.0)
        self.agc_max_gain = max(1.0, float(agc_max_gain))
        self.agc_noise_gate = max(0.0, float(agc_noise_gate))
        self._agc_gain = 1.0
        self.last_rms = 0.0
        self.last_gain = 1.0
        self.ring_buffer = AudioRingBuffer(int(sample_rate * ring_buffer_seconds))
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stream: Any | None = None
        self._device_index: int | None = None
        self.selected_device_name: str = "(default input)"
        self._status_count = 0

    def _condition(self, mono: np.ndarray) -> np.ndarray:
        """Applies fixed gain and lightweight AGC so quiet mics reach wake/VAD/STT."""
        if mono.size == 0:
            return mono
        samples = mono.astype(np.float32)
        if self.input_gain != 1.0:
            samples = samples * self.input_gain

        rms_norm = float(np.sqrt(np.mean(np.square(samples)))) / 32768.0
        peak_norm = float(np.max(np.abs(samples))) / 32768.0
        if self.agc_enabled and peak_norm > 0.0 and rms_norm >= self.agc_noise_gate:
            desired = min(self.agc_max_gain, self.agc_target_peak / peak_norm)
            desired = max(1.0, desired)
            if desired > self._agc_gain:
                # Fast attack so the first syllable of a command is usable.
                self._agc_gain = desired
            else:
                self._agc_gain = 0.7 * self._agc_gain + 0.3 * desired
        samples = np.clip(samples * self._agc_gain, -32768, 32767)
        conditioned = samples.astype(np.int16)
        self.last_rms = float(
            np.sqrt(np.mean(np.square(conditioned.astype(np.float32))))
        ) / 32768.0
        self.last_gain = self._agc_gain
        return conditioned

    def _callback(self, indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
        if _status:
            self._status_count += 1
            if self._status_count <= 3 or self._status_count % 100 == 0:
                print(f"[Audio] Capture status: {_status} (count={self._status_count})")
        mono = np.asarray(indata[:, 0] if indata.ndim > 1 else indata, dtype=np.int16).copy()
        mono = self._condition(mono)
        self.ring_buffer.write(mono)
        try:
            self._queue.put_nowait(mono)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(mono)
            except queue.Empty:
                pass

    def start(self) -> None:
        import sounddevice as sd  # type: ignore[import-not-found]

        if self._stream is not None:
            return

        try:
            devices = sd.query_devices()
        except Exception as exc:
            raise RuntimeError(f"Could not enumerate audio devices: {exc}") from exc

        inputs = [
            (idx, dict(dev))
            for idx, dev in enumerate(devices)
            if int(dev.get("max_input_channels", 0) or 0) > 0
        ]
        print("[Audio] Available input devices:")
        for idx, dev in inputs:
            marker = " *" if self.input_device_name and self.input_device_name.lower() in str(dev.get("name", "")).lower() else ""
            print(
                f"[Audio]   [{idx}] {dev.get('name', '?')} "
                f"(channels={dev.get('max_input_channels')}, sr={dev.get('default_samplerate')}){marker}"
            )
        if not inputs:
            raise RuntimeError(
                "No microphone input devices found. Check Windows Settings > Privacy > Microphone."
            )

        self._device_index = resolve_audio_device(self.input_device_name, kind="input")
        if self._device_index is None:
            default_in = getattr(sd.default, "device", (None, None))[0]
            self._device_index = int(default_in) if default_in is not None and int(default_in) >= 0 else inputs[0][0]
        info = dict(sd.query_devices(self._device_index))
        self.selected_device_name = str(info.get("name", f"device {self._device_index}"))
        print(
            f"[Audio] Using input [{self._device_index}] {self.selected_device_name} "
            f"@ {self.sample_rate} Hz, {self.channels} ch, block={self.block_size}"
        )
        if self.agc_enabled:
            print(
                f"[Audio] AGC enabled (target peak={self.agc_target_peak:.2f}, "
                f"max gain={self.agc_max_gain:.1f}x)"
            )

        try:
            sd.check_input_settings(
                device=self._device_index,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
            )
        except Exception as exc:
            raise RuntimeError(
                f"Microphone '{self.selected_device_name}' does not support "
                f"{self.sample_rate} Hz / {self.channels} channel int16 capture: {exc}"
            ) from exc

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=self.block_size,
                device=self._device_index,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise RuntimeError(
                f"Failed to open microphone '{self.selected_device_name}' "
                f"(index {self._device_index}): {exc}"
            ) from exc

        print(f"[Audio] Microphone stream started: {self.selected_device_name}")

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def read_block(self, timeout_s: float = 0.2) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def get_pre_roll(self, ms: int) -> np.ndarray:
        samples = int(self.sample_rate * max(0, ms) / 1000.0)
        return self.ring_buffer.read_last(samples)
