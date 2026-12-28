"""Audio capture, wake word, Silero VAD, faster-whisper STT, and streaming TTS."""

from audio.capture import AudioRingBuffer, SoundDeviceCapture, resolve_audio_device
from audio.pipeline import VoiceConfirmationProvider, VoicePipeline
from audio.stt import FasterWhisperSTT, detect_stt_device
from audio.tts import KokoroTTS, PiperTTS, SentenceSplitter, create_tts_engine
from audio.vad import SileroOnnxVAD
from audio.wakeword import OpenWakeWordDetector

__all__ = [
    "AudioRingBuffer",
    "FasterWhisperSTT",
    "KokoroTTS",
    "OpenWakeWordDetector",
    "PiperTTS",
    "SentenceSplitter",
    "SileroOnnxVAD",
    "SoundDeviceCapture",
    "VoiceConfirmationProvider",
    "VoicePipeline",
    "create_tts_engine",
    "detect_stt_device",
    "resolve_audio_device",
]
