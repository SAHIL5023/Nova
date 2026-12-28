"""Full voice loop integrating capture, wake word, Silero VAD, STT, TTS, and barge-in."""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Protocol

import numpy as np

from agent import AssistantAgent
from audio.capture import SoundDeviceCapture, resolve_audio_device
from audio.stt import FasterWhisperSTT
from audio.tts import SentenceSplitter, TTSEngine, create_tts_engine
from audio.vad import SileroOnnxVAD
from audio.wakeword import (
    OPENWAKEWORD_PHRASES,
    OpenWakeWordDetector,
    WhisperWakeWordDetector,
    normalize_wake_phrase,
)
from config import AssistantConfig, expand_path
from observability import TurnMetrics
from safety.kill_switch import KillSwitch
from safety.tiers import ConfirmationOutcome, ConfirmationPrompt, ConfirmationStateMachine
from storage.sqlite_store import TimerWatcher


async def _single_sentence_iter(text: str) -> AsyncIterator[str]:
    yield text


class PipelineObserver(Protocol):
    """Optional UI bridge that receives voice pipeline state and transcript events."""

    def set_state(self, state: str, detail: str = "") -> None: ...
    def set_model(self, model_name: str) -> None: ...
    def set_active_tool(self, tool_name: str, detail: str = "", status: str = "RUNNING") -> None: ...
    def set_audio_level(self, level: float) -> None: ...
    def log(self, speaker: str, message: str, tag: str = "status") -> None: ...


class VoiceConfirmationProvider:
    """Spoken 15s confirmation provider using TTS + Silero VAD + faster-whisper."""

    def __init__(
        self,
        *,
        capture: SoundDeviceCapture,
        vad: SileroOnnxVAD,
        stt: FasterWhisperSTT,
        tts: TTSEngine,
    ) -> None:
        self.capture = capture
        self.vad = vad
        self.stt = stt
        self.tts = tts

    async def _listen_short_utterance(
        self, timeout_s: float, cancel_event: asyncio.Event
    ) -> str | None:
        self.vad.reset()
        self.capture.drain()
        deadline = time.monotonic() + timeout_s
        frames: list[np.ndarray] = []

        while time.monotonic() < deadline:
            if cancel_event.is_set():
                return None
            frame = await asyncio.to_thread(self.capture.read_block, 0.1)
            if frame is None:
                continue
            frames.append(frame)
            state = self.vad.process_frame(frame)
            if state == "endpoint":
                break

        if cancel_event.is_set() or not frames:
            return None
        audio = np.concatenate(frames)
        text, _rtf = await asyncio.to_thread(self.stt.transcribe, audio)
        return text

    async def request_confirmation(
        self,
        prompt: ConfirmationPrompt,
        cancel_event: asyncio.Event,
    ) -> ConfirmationOutcome:
        if cancel_event.is_set():
            return "cancelled"

        spoken = prompt.format_spoken_prompt()
        print(f"[CONFIRMATION REQUIRED] {spoken}")
        await self.tts.speak_stream(_single_sentence_iter(spoken), cancel_event)
        if cancel_event.is_set():
            return "cancelled"

        sm = ConfirmationStateMachine()
        sm.begin(prompt)

        while sm.remaining_seconds() > 0:
            if cancel_event.is_set():
                sm.cancel()
                return "cancelled"
            heard = await self._listen_short_utterance(sm.remaining_seconds(), cancel_event)
            if cancel_event.is_set():
                sm.cancel()
                return "cancelled"
            if heard is None:
                if sm.check_timeout():
                    return "timeout"
                continue
            print(f"Confirm heard> {heard}")
            outcome = sm.handle_utterance(heard)
            if outcome in {"confirmed", "denied", "timeout", "cancelled"}:
                return outcome
            await self.tts.speak_stream(
                _single_sentence_iter("Please say confirm or cancel."),
                cancel_event,
            )

        sm.check_timeout()
        return "timeout"


class VoicePipeline:
    """Wake-word -> VAD -> STT -> Agent -> sentence-streamed TTS with wake barge-in."""

    def __init__(
        self,
        *,
        cfg: AssistantConfig,
        agent: AssistantAgent,
        kill_switch: KillSwitch,
        timer_watcher: TimerWatcher,
        capture: SoundDeviceCapture | None = None,
        wakeword: OpenWakeWordDetector | WhisperWakeWordDetector | None = None,
        vad: SileroOnnxVAD | None = None,
        stt: FasterWhisperSTT | None = None,
        tts: TTSEngine | None = None,
        observer: PipelineObserver | None = None,
    ) -> None:
        self.cfg = cfg
        self.agent = agent
        self.kill_switch = kill_switch
        self.timer_watcher = timer_watcher
        self.observer = observer
        self._last_audio_notify = 0.0
        self._pending_command: str | None = None

        self.capture = capture or SoundDeviceCapture(
            sample_rate=cfg.audio.sample_rate,
            channels=cfg.audio.channels,
            block_size=cfg.audio.block_size,
            ring_buffer_seconds=cfg.audio.ring_buffer_seconds,
            input_device_name=cfg.audio.input_device_name,
            input_gain=cfg.audio.input_gain,
            agc=cfg.audio.agc,
            agc_target_peak=cfg.audio.agc_target_peak,
            agc_max_gain=cfg.audio.agc_max_gain,
            agc_noise_gate=cfg.audio.agc_noise_gate,
        )
        self.vad = vad or SileroOnnxVAD(
            model_path=expand_path(cfg.vad.model_path, cfg.base_dir),
            sample_rate=cfg.audio.sample_rate,
            threshold=cfg.vad.threshold,
            silence_endpoint_ms=cfg.vad.silence_endpoint_ms,
        )
        self.stt = stt or FasterWhisperSTT(
            model_name=cfg.stt.model,
            device=cfg.stt.device,
            cpu_compute_type=cfg.stt.cpu_compute_type,
            cuda_compute_type=cfg.stt.cuda_compute_type,
            beam_size=cfg.stt.beam_size,
            sample_rate=cfg.audio.sample_rate,
        )
        if wakeword is not None:
            self.wakeword = wakeword
        else:
            wake_key = normalize_wake_phrase(cfg.wakeword.phrase)
            if cfg.wakeword.engine == "whisper":
                use_openwakeword = False
            elif cfg.wakeword.engine == "openwakeword":
                use_openwakeword = True
            else:  # auto
                use_openwakeword = bool(cfg.wakeword.model_path) or (
                    wake_key in OPENWAKEWORD_PHRASES
                )
            if (
                use_openwakeword
                and not cfg.wakeword.model_path
                and wake_key not in OPENWAKEWORD_PHRASES
            ):
                raise RuntimeError(
                    f"openWakeWord has no pretrained model for "
                    f"'{cfg.wakeword.phrase}'. Set wakeword.engine to 'auto' "
                    "or 'whisper', or provide wakeword.model_path."
                )
            if use_openwakeword:
                self.wakeword = OpenWakeWordDetector(
                    phrase=cfg.wakeword.phrase,
                    model_path=(
                        str(expand_path(cfg.wakeword.model_path, cfg.base_dir))
                        if cfg.wakeword.model_path
                        else None
                    ),
                    threshold=cfg.wakeword.threshold,
                    cooldown_s=cfg.wakeword.cooldown_s,
                )
            else:
                wake_vad = SileroOnnxVAD(
                    model_path=expand_path(cfg.vad.model_path, cfg.base_dir),
                    sample_rate=cfg.audio.sample_rate,
                    threshold=max(0.35, cfg.vad.threshold - 0.1),
                    silence_endpoint_ms=cfg.wakeword.trailing_silence_ms,
                )
                self.wakeword = WhisperWakeWordDetector(
                    phrase=cfg.wakeword.phrase,
                    engine=self.stt,
                    vad=wake_vad,
                    energy_threshold=cfg.wakeword.energy_threshold,
                    cooldown_s=cfg.wakeword.cooldown_s,
                    min_voiced_s=cfg.wakeword.min_speech_s,
                    trailing_silence_ms=cfg.wakeword.trailing_silence_ms,
                    max_segment_s=cfg.wakeword.max_segment_s,
                    sample_rate=cfg.audio.sample_rate,
                    debug=cfg.wakeword.debug,
                )
        out_dev = resolve_audio_device(cfg.audio.output_device_name, kind="output")
        self._output_device_index = out_dev
        self.tts = tts or create_tts_engine(cfg, output_device=out_dev)

    def build_confirmation_provider(self) -> VoiceConfirmationProvider:
        return VoiceConfirmationProvider(
            capture=self.capture,
            vad=self.vad,
            stt=self.stt,
            tts=self.tts,
        )

    def _emit_state(self, state: str, detail: str = "") -> None:
        if self.observer is not None:
            self.observer.set_state(state, detail)

    def _log_voice(self, message: str, *, tag: str = "status") -> None:
        print(f"[Voice] {message}")
        if self.observer is not None:
            self.observer.log("SYS", message, tag)

    def _describe_output_device(self) -> str | None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]

            idx = getattr(self, "_output_device_index", None)
            if idx is None:
                default_out = getattr(sd.default, "device", (None, None))[1]
                if default_out is None or int(default_out) < 0:
                    return None
                idx = int(default_out)
            info = dict(sd.query_devices(idx))
            name = str(info.get("name", f"device {idx}"))
            print(f"[Audio] Using output [{idx}] {name}")
            return name
        except Exception:
            return None

    def _emit_audio(self, frame: np.ndarray) -> None:
        if self.observer is None:
            return
        now = time.monotonic()
        if now - self._last_audio_notify < 0.08:
            return
        self._last_audio_notify = now
        samples = np.asarray(frame, dtype=np.float32) / 32768.0
        if samples.size == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(samples))))
        self.observer.set_audio_level(min(1.0, rms * 7.0))

    def _notify_model(self, backend: str, model: str) -> None:
        if self.observer is not None and model:
            self.observer.set_model(f"{backend} // {model}")

    async def _wait_for_wake_word(self) -> bool:
        if not self.cfg.wakeword.enabled:
            self._emit_state("LISTENING", "Continuous listening (wake word disabled)")
            return True

        self._emit_state("LISTENING", f"Say '{self.cfg.wakeword.phrase}' or type a command")
        print(f"[Wake] Listening for '{self.cfg.wakeword.phrase}'...")
        self.wakeword.reset()
        self.capture.drain()
        try:
            while True:
                frame = await asyncio.to_thread(self.capture.read_block, 0.2)
                if frame is None:
                    continue
                self._emit_audio(frame)
                # Run detection off the event loop: Whisper wake checks can take
                # a few hundred milliseconds without freezing the HUD.
                t0 = time.monotonic()
                detected = await asyncio.to_thread(self.wakeword.process_frame, frame)
                if detected:
                    consume = getattr(self.wakeword, "consume_pending_command", None)
                    pending = consume() if callable(consume) else None
                    if pending:
                        self._pending_command = pending
                        print(f"[Wake] Command captured with wake word: {pending!r}")
                    print("[Wake] Wake word detected.")
                    return True
                if time.monotonic() - t0 > 0.25:
                    # Drop stale audio buffered during Whisper decode so detection stays live.
                    self.capture.drain()
        except Exception as exc:
            self._log_voice(f"Wake-word loop error: {exc}", tag="error")
            raise

    async def wait_for_wake_word(self) -> bool:
        """Public wake-word wait used by the HUD hybrid loop."""
        return await self._wait_for_wake_word()

    async def _capture_utterance(self, metrics: TurnMetrics) -> np.ndarray | None:
        self._emit_state("LISTENING", "Listening for your command")
        self.vad.reset()
        pre_roll = self.capture.get_pre_roll(self.cfg.vad.pre_roll_ms)
        chunks: list[np.ndarray] = [pre_roll] if len(pre_roll) > 0 else []

        started = time.monotonic()
        deadline = started + self.cfg.vad.max_utterance_s
        no_speech_deadline = started + self.cfg.vad.no_speech_timeout_s
        saw_speech = False
        energy_used = False
        energy_frames = 0
        energy_silence_s = 0.0
        last_debug = 0.0
        energy_threshold = float(self.cfg.vad.energy_threshold)
        debug = self.cfg.vad.debug

        try:
            while time.monotonic() < deadline:
                frame = await asyncio.to_thread(self.capture.read_block, 0.1)
                now = time.monotonic()
                if frame is None:
                    if not saw_speech and now >= no_speech_deadline:
                        self._log_voice(
                            f"No speech detected within {self.cfg.vad.no_speech_timeout_s:.1f}s; listening for the wake word again."
                        )
                        return None
                    continue

                self._emit_audio(frame)
                chunks.append(frame)
                samples = np.asarray(frame, dtype=np.float32)
                rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
                loud = rms >= energy_threshold
                energy_frames = energy_frames + 1 if loud else 0
                frame_s = samples.size / float(self.cfg.audio.sample_rate)

                vad_state = self.vad.process_frame(frame)
                if vad_state == "speech":
                    if not saw_speech:
                        prob = getattr(self.vad, "last_prob", 0.0)
                        print(f"[Voice] Speech detected (rms={rms:.0f}, vad={prob:.2f}).")
                    saw_speech = True
                    metrics.mark_speech_end()
                elif vad_state == "endpoint":
                    metrics.mark_endpoint()
                    print(f"[Voice] End of speech detected after {now - started:.1f}s.")
                    break

                # Energy fallback: use mic level if the VAD model is missing or silent.
                if loud and not saw_speech and energy_frames >= 2:
                    saw_speech = True
                    energy_used = True
                    metrics.mark_speech_end()
                    self._log_voice(
                        f"Speech detected by microphone energy (rms={rms:.0f}); VAD={vad_state}."
                    )

                if saw_speech and energy_used:
                    energy_silence_s = 0.0 if loud else energy_silence_s + frame_s
                    if energy_silence_s * 1000.0 >= self.cfg.vad.silence_endpoint_ms:
                        metrics.mark_endpoint()
                        print(f"[Voice] End of speech detected by energy after {now - started:.1f}s.")
                        break

                if debug and now - last_debug >= 0.5:
                    last_debug = now
                    print(
                        f"[Voice] rms={rms:.0f} vad={vad_state} "
                        f"prob={getattr(self.vad, 'last_prob', 0.0):.2f} "
                        f"speech={saw_speech} elapsed={now - started:.1f}s"
                    )

                if not saw_speech and now >= no_speech_deadline:
                    self._log_voice(
                        f"No speech detected within {self.cfg.vad.no_speech_timeout_s:.1f}s; listening for the wake word again."
                    )
                    return None
        except Exception as exc:
            self._log_voice(f"Microphone capture error: {exc}", tag="error")
            raise

        if not saw_speech:
            self._log_voice("No speech detected; ignoring silent audio.")
            return None
        if metrics.endpoint_ts is None:
            metrics.mark_endpoint()
        return np.concatenate(chunks)

    async def _monitor_barge_in(
        self, cancel_event: asyncio.Event, barge_in_flag: list[bool]
    ) -> None:
        self.capture.drain()
        while not cancel_event.is_set():
            frame = await asyncio.to_thread(self.capture.read_block, 0.1)
            if frame is None:
                continue
            if self.wakeword.process_frame(frame):
                barge_in_flag[0] = True
                cancel_event.set()
                self.tts.interrupt()
                print("\n[Barge-in] Wake word detected during speech; interrupting playback.")
                return

    async def run_once_after_wake(self, stop_words: set[str]) -> bool:
        """Executes one wake-triggered turn; returns True if barge-in should skip waiting for wake."""
        metrics = TurnMetrics(turn_id=f"voice-{int(time.time() * 1000) & 0xFFFF:04x}")
        self._emit_state(
            "LISTENING",
            "Wake word detected" if self.cfg.wakeword.enabled else "Listening for your command",
        )
        pending = self._pending_command
        self._pending_command = None
        if pending:
            # The wake detector already heard "Nova, <command>" in one breath;
            # don't make the user repeat it after a second capture window.
            metrics.mark_speech_end()
            metrics.mark_endpoint()
            utterance = pending
            print(f"You> {utterance} (captured with wake word)")
            if self.observer is not None:
                self.observer.log("YOU", utterance, "user")
        else:
            audio = await self._capture_utterance(metrics)
            if audio is None or len(audio) == 0:
                self._emit_state("LISTENING", "No speech detected")
                return False

            print(
                f"[STT] Transcribing {len(audio) / self.cfg.audio.sample_rate:.2f}s of audio..."
            )
            t_stt0 = time.perf_counter()
            utterance, rtf = await asyncio.to_thread(self.stt.transcribe, audio)
            metrics.record_stt((time.perf_counter() - t_stt0) * 1000.0, rtf)
            if not utterance:
                self._emit_state("LISTENING", "No speech recognized")
                self._log_voice("Speech-to-text returned no text; ignoring this turn.")
                return False

            print(f"You> {utterance}")
            if self.observer is not None:
                self.observer.log("YOU", utterance, "user")

        if utterance.strip().lower() in stop_words:
            self.kill_switch.trigger("voice:stop")
            self.tts.interrupt()
            return False

        return await self._execute_turn(utterance, metrics)

    async def run_text_turn(self, utterance: str) -> bool:
        """Executes a typed HUD command with the same agent, tools, and spoken reply."""
        text = utterance.strip()
        if not text:
            return False
        if text.lower() in set(self.cfg.safety.stop_words):
            self.kill_switch.trigger("text:stop")
            self.tts.interrupt()
            return False
        if self.observer is not None:
            self.observer.log("YOU", text, "user")
        metrics = TurnMetrics(turn_id=f"hud-{int(time.time() * 1000) & 0xFFFF:04x}")
        return await self._execute_turn(text, metrics)

    async def _execute_turn(self, utterance: str, metrics: TurnMetrics) -> bool:
        self._emit_state("THINKING", "Planning response")
        cancel_event = asyncio.Event()
        self.kill_switch.bind_turn(asyncio.get_running_loop(), cancel_event)

        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        splitter = SentenceSplitter()
        barge_in_flag = [False]
        streamed_chars = [0]

        async def _on_delta(chunk: str) -> None:
            streamed_chars[0] += len(chunk)
            for sent in splitter.feed(chunk):
                await sentence_queue.put(sent)

        async def _on_tool_start(tool_name: str, arguments_json: str) -> None:
            self._emit_state("EXECUTING", tool_name)
            if self.observer is not None:
                self.observer.set_active_tool(
                    tool_name, arguments_json[:120], "RUNNING"
                )

        async def _on_tool_end(tool_name: str, ok: bool) -> None:
            if self.observer is not None:
                self.observer.set_active_tool(
                    tool_name, "", "COMPLETE" if ok else "FAILED"
                )
            self._emit_state("THINKING", "Processing tool result")

        async def _sentence_iter() -> AsyncIterator[str]:
            while True:
                item = await sentence_queue.get()
                if item is None:
                    break
                yield item

        def _on_tts_first_chunk() -> None:
            metrics.mark_tts_first_chunk()
            self._emit_state("SPEAKING", "Speaking")

        tts_task = asyncio.create_task(
            self.tts.speak_stream(
                _sentence_iter(),
                cancel_event,
                on_first_chunk=_on_tts_first_chunk,
            )
        )
        barge_task = (
            asyncio.create_task(self._monitor_barge_in(cancel_event, barge_in_flag))
            if self.cfg.tts.barge_in
            and getattr(self.wakeword, "supports_barge_in", True)
            else None
        )

        try:
            turn_res = await self.agent.handle_turn(
                utterance,
                metrics=metrics,
                cancel_event=cancel_event,
                on_text_delta=_on_delta,
                on_tool_start=_on_tool_start,
                on_tool_end=_on_tool_end,
            )
            self._notify_model(turn_res.backend, turn_res.model)
            for tail in splitter.flush():
                await sentence_queue.put(tail)
            if streamed_chars[0] == 0 and turn_res.reply:
                await sentence_queue.put(turn_res.reply)
            await sentence_queue.put(None)
            await tts_task
            if turn_res.reply:
                print(f"{self.cfg.app.name}> {turn_res.reply}")
                if self.observer is not None:
                    self.observer.log(self.cfg.app.name.upper(), turn_res.reply, "nova")
            print(turn_res.metrics.format_summary(voice_mode=True))
        finally:
            cancel_event.set()
            if barge_task is not None:
                barge_task.cancel()
                try:
                    await barge_task
                except asyncio.CancelledError:
                    pass
            if not tts_task.done():
                self.tts.interrupt()
                tts_task.cancel()
                try:
                    await tts_task
                except asyncio.CancelledError:
                    pass
            self.kill_switch.clear_turn()
            self._emit_state("LISTENING", f"Say '{self.cfg.wakeword.phrase}' or type a command")

        return barge_in_flag[0]

    async def start(self) -> None:
        """Starts timers, hotkey handling, capture, and local model warm-up."""
        self.timer_watcher.start()
        self.kill_switch.start()
        self.capture.start()
        mic_name = getattr(self.capture, "selected_device_name", None)
        if mic_name:
            self._log_voice(f"Microphone ready: {mic_name}")
        speaker_name = self._describe_output_device()
        if speaker_name:
            self._log_voice(f"Speaker ready: {speaker_name}")
        print(
            f"[Wake] Wake word {'enabled' if self.cfg.wakeword.enabled else 'disabled'}; "
            f"phrase='{self.cfg.wakeword.phrase}'; "
            f"detector={type(self.wakeword).__name__}"
        )
        await asyncio.to_thread(self.wakeword._ensure_model)
        await asyncio.to_thread(self.vad._ensure_session)
        await asyncio.to_thread(self.stt.ensure_loaded)
        ollama_backend = self.agent.router.backends.get("ollama")
        if ollama_backend is not None and hasattr(ollama_backend, "warm_up"):
            await ollama_backend.warm_up()  # type: ignore[attr-defined]

        # Startup mic sanity check: a dead/muted mic is the most common cause of
        # "Nova doesn't hear me" and is invisible without a level reading.
        await asyncio.sleep(0.4)
        probe = self.capture.get_pre_roll(600)
        if len(probe) > 0:
            samples = probe.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(np.square(samples))))
            peak = float(np.max(np.abs(samples)))
            gain = float(getattr(self.capture, "last_gain", 1.0))
            print(
                f"[Audio] Input level: rms={rms:.5f} peak={peak:.3f} gain={gain:.1f}x"
            )
            if peak < 0.002:
                print(
                    "[Audio] WARNING: microphone is nearly silent. Check the Windows "
                    "mic mute key, Settings > Privacy > Microphone, and "
                    "audio.input_device_name."
                )
        self._emit_state("LISTENING", f"Say '{self.cfg.wakeword.phrase}' or type a command")

    async def stop(self) -> None:
        """Stops audio capture and background services."""
        self.capture.stop()
        await self.timer_watcher.stop()
        self.kill_switch.stop()

    async def run(self) -> int:
        await self.start()
        stop_words = set(self.cfg.safety.stop_words)
        skip_wake = False

        print(
            f"{self.cfg.app.name} voice mode online (wake='{self.cfg.wakeword.phrase}', "
            f"backend={self.agent.router.active_backend}, hotkey={self.cfg.safety.kill_switch_hotkey})."
        )
        try:
            while True:
                try:
                    if not skip_wake:
                        await self._wait_for_wake_word()
                    skip_wake = await self.run_once_after_wake(stop_words)
                except Exception as exc:
                    # A transient mic/STT/TTS failure should not kill voice mode.
                    self._log_voice(
                        f"Voice turn failed ({type(exc).__name__}: {exc}); "
                        "recovering and listening again.",
                        tag="error",
                    )
                    self._emit_state("ERROR", "Voice error; listening again")
                    skip_wake = False
                    await asyncio.sleep(0.5)
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nStopping voice assistant.")
            return 0
        finally:
            await self.stop()
