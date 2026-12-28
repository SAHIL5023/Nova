# Nova — Local Voice-Driven Windows 11 Personal Assistant

Nova is a local-first, voice-controlled personal assistant built exclusively for **Windows 11** (Python 3.11+). It listens for the wake word **“Nova”**, detects end-of-speech with Silero VAD, transcribes with `faster-whisper`, plans and calls Windows tools using an OpenAI-compatible LLM (**Ollama** locally, with optional direct **Google Gemini** and **OpenRouter** fallback), enforces deterministic permission tiers, and speaks replies sentence-by-sentence. It ships with a full animated **Nova desktop HUD**.

---

## Architecture Overview

- **Audio & Wake Word**: `sounddevice` (16 kHz mono ring buffer, named device selection) -> `openWakeWord` (CPU) -> Silero VAD (ONNX Runtime, 600 ms silence endpoint) -> `faster-whisper` (`base.en`, auto CUDA `float16` or CPU `int8`) -> Piper / Kokoro-ONNX sentence-streamed TTS with barge-in.
- **LLM Routing**:
  - Primary: **Ollama** (`http://localhost:11434/v1`, 3 s TTFT timeout).
  - Direct cloud: **Google Gemini** via `google-genai` when `GEMINI_API_KEY` is set (`llm.gemini.model`, default `gemini-2.5-flash`).
  - Fallback: **OpenRouter** when `OPENROUTER_API_KEY` is set (`llm.openrouter.model`, default `google/gemini-2.5-flash`).
  - Say **"use gemini"** to switch to direct Gemini when configured, otherwise OpenRouter. Say **"use local"** to switch back to Ollama.
  - Automatic fallback: Ollama -> Gemini -> OpenRouter (whichever cloud backends have keys configured).
- **Desktop HUD**: `assistant.py --gui` launches the animated arc-reactor interface in `hud.py`: live state, transcript, tool execution card, model badge, quick-action chips, typed command console, mic mute, always-on-top pin, and a themed authorization dialog for destructive actions.
- **Windows Adapter Isolation**: All Windows-specific calls (`pywin32`, `pycaw`, `WMI`, `psutil`, `keyring`, `winotify`, `rundll32`, Start Menu `.lnk` indexing, allowlisted PowerShell) sit behind the `DesktopAdapter` protocol in `adapters/windows.py`.
- **Safety & Audit**:
  - Tiers enforced deterministically in Python (`safety/gate.py`), never in prompts:
    - `READ`: auto-approved.
    - `WRITE`: auto-approved inside sandbox roots (`Documents`, `Downloads`, `Desktop`) and safe local state.
    - `DESTRUCTIVE`: delete, overwrite, window close, lock/sleep, Wi-Fi/Bluetooth toggle, side-effect PowerShell — requires spoken (or typed) confirmation naming the exact action & targets, timing out after 15 s. In the HUD this is a themed **AUTHORIZE / DENY** dialog with an auto-deny countdown.
  - Kill switch: `Ctrl+Alt+Shift+K` or saying **"stop"** cancels the active turn, pending tool calls, and TTS playback.
  - Append-only audit log: `%LOCALAPPDATA%\assistant\audit.jsonl` (never records API keys).

---

## Quick Setup (Windows 11 PowerShell)

### Option A: Automated Setup Script
```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```
`setup.ps1` checks Python 3.11+ and Ollama via `winget`, creates `.venv`, installs `requirements.txt`, pulls the default Ollama model, downloads `openWakeWord` and Silero VAD ONNX models, optionally saves `GEMINI_API_KEY` and `OPENROUTER_API_KEY` to `.env` (gitignored), and prints your audio input device names.

### Option B: Manual Setup
1. **Create and activate the virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure cloud keys (both optional; Ollama works offline)**:
   ```powershell
   Copy-Item .env.example .env
   # Edit .env and set either or both:
   #   GEMINI_API_KEY=...          direct Google Gemini backend
   #   OPENROUTER_API_KEY=...      OpenRouter fallback
   ```
   Or set them directly in PowerShell:
   ```powershell
   $env:GEMINI_API_KEY = "AIza..."
   $env:OPENROUTER_API_KEY = "sk-or-v1-..."
   ```
   Never put API keys in `config.yaml`; the loader rejects embedded keys.
3. **Select your microphone in `config.yaml`**:
   Windows default communication/recording devices are often wrong for headsets. List input devices:
   ```powershell
   python -c "import sounddevice as sd; print(sd.query_devices())"
   ```
   Set `audio.input_device_name` in `config.yaml` to a unique substring of your headset microphone name (e.g., `"Headset"` or `"Logitech"`), or `null` to use the Windows default.
4. **Download TTS voice models**:
   - **Piper (default)**: Download the Windows `piper.exe` release and a voice `.onnx` + `.onnx.json` (e.g. `en_US-lessac-medium.onnx`) into `models/piper/` matching `config.yaml`.
   - **Kokoro-ONNX**: Download `kokoro-v1.0.onnx` and `voices-v1.0.bin` into `models/kokoro/` and set `tts.engine: "kokoro"` in `config.yaml`.

---

## Pulling & Verifying Models

Inspect installed Ollama models and verify their tool-calling capabilities before updating `config.yaml`:

```powershell
ollama list
ollama show llama3.2:latest
```

Pull additional models (for example on higher-VRAM GPUs):
```powershell
ollama pull llama3.2:latest        # 2.0 GB — fast tool calling, fits 4 GB VRAM
ollama pull qwen2.5:7b-instruct    # 4.7 GB — strong tool calling (8 GB+ VRAM recommended)
ollama pull llama3.1:8b            # 4.9 GB — strong tool calling (8 GB+ VRAM recommended)
```

Update `llm.ollama.model`, `llm.gemini.model`, or `llm.openrouter.model` in `config.yaml` to match the verified tag or cloud model slug.

---

## Wake Word Phrase & Barge-In

- **Default wake phrase**: **`hey nova`** (configured under `wakeword.phrase` in `config.yaml`).
- **How “Nova” is detected**: openWakeWord has no pretrained Nova model, so `wakeword.engine: auto` uses a fully local faster-whisper fallback. It segments speech by energy, transcribes only short segments, and checks for “Nova”. Idle CPU cost is near zero; detection adds roughly 0.3–0.7 s after you stop saying the name.
- **One-breath commands**: you can say **“Nova, open Chrome”** in a single breath. The wake detector passes the remaining words straight to the agent without a second capture window.
- Pretrained openWakeWord phrases (`hey jarvis`, `alexa`, `hey mycroft`, `hey rhasspy`) still use the faster openWakeWord engine; set `wakeword.engine: openwakeword` explicitly if desired. A custom `.onnx` model can be supplied via `wakeword.model_path`.
- Adjust `wakeword.energy_threshold` (Whisper detector speech gate), `wakeword.threshold` (openWakeWord score), and `wakeword.cooldown_s` if room noise causes false triggers.
- **Barge-in**: for openWakeWord phrases, saying the wake phrase while Nova speaks interrupts TTS. The Whisper-based Nova detector does not run during playback; say **“stop”** or use the kill switch instead.
- **No wake word needed**: set `wakeword.enabled: false` in `config.yaml` or run `assistant.py --gui --no-wake`. Nova then listens continuously, using Silero VAD to isolate each spoken command.
- **No-speech timeout**: if nothing is said within `vad.no_speech_timeout_s` (default `5.0` s) after the wake word, Nova returns to wake listening instead of recording 15 s of silence and hallucinating text.
- **Voice diagnostics**: startup prints every available input device, the selected microphone, an input level reading, and whether AGC is active. Set `wakeword.debug: true` to print what the Nova detector heard, or `vad.debug: true` for per-frame RMS/VAD probabilities.

---

## Running Nova

```powershell
# Nova HUD with voice (wake word -> VAD -> STT -> LLM -> TTS)
.\.venv\Scripts\python.exe assistant.py --gui

# Nova HUD keyboard-only (no microphone; quick-action chips and typed commands)
.\.venv\Scripts\python.exe assistant.py --gui --text

# Voice HUD without the wake word (continuous VAD-gated listening)
.\.venv\Scripts\python.exe assistant.py --gui --no-wake

# Interactive text development mode (recommended first test)
.\.venv\Scripts\python.exe assistant.py --text

# Dry-run mode (logs intended tools to audit.jsonl without executing)
.\.venv\Scripts\python.exe assistant.py --text --dry-run

# Force a backend for a session
.\.venv\Scripts\python.exe assistant.py --text --backend gemini
.\.venv\Scripts\python.exe assistant.py --text --backend openrouter

# Terminal voice mode (no HUD)
.\.venv\Scripts\python.exe assistant.py
```

### HUD Controls
- **MIC: LIVE / MUTED** pauses wake-word listening; typed commands still work.
- **PIN: ON / OFF** keeps the window always on top.
- **CLEAR** clears the transcript; **EXIT** shuts down cleanly.
- Quick-action chips run common commands (`open chrome`, `take a screenshot`, `volume up`, `list files on desktop`, ...).
- Destructive actions open an **AUTHORIZATION REQUIRED** dialog with a 15 s auto-deny countdown.

### Global Hotkey Note (`Ctrl+Alt+Shift+K`)
Nova uses `pynput` by default (`safety.kill_switch_backend: "pynput"`), which works in a standard non-elevated PowerShell window. If you switch `kill_switch_backend` to `"keyboard"` in `config.yaml`, Windows may require running PowerShell as **Administrator** for global low-level hooks to register.

---

## Configuration Reference

### Environment variables
| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Direct Google Gemini backend (`llm.gemini`) |
| `OPENROUTER_API_KEY` | OpenRouter fallback (`llm.openrouter`) |
| `TAVILY_API_KEY` | Optional Tavily web search instead of DuckDuckGo |
| `LOCALAPPDATA` | Base for the SQLite store and audit log on Windows |

### Important `config.yaml` sections
- `llm.default_backend`: `ollama`, `gemini`, or `openrouter`.
- `llm.gemini.model` / `llm.openrouter.model`: cloud model slugs.
- `llm.max_tool_iterations`, `llm.max_identical_calls`: tool-loop guards.
- `audio.input_device_name`: microphone name substring or `null`.
- `audio.agc`, `audio.agc_max_gain`, `audio.input_gain`: automatic/fixed boost for quiet microphones.
- `wakeword.phrase`, `wakeword.engine`: wake phrase and engine (`auto`, `openwakeword`, `whisper`).
- `wakeword.enabled`: set `false` for continuous VAD-gated listening without the wake phrase.
- `wakeword.energy_threshold`, `wakeword.debug`: Nova wake detection sensitivity/diagnostics.
- `vad.no_speech_timeout_s`, `vad.energy_threshold`, `vad.debug`: silence handling and voice diagnostics.
- `tts.engine`: `piper` or `kokoro`.
- `paths.allowed_roots`: sandbox roots for automatic `WRITE` approval.
- `shell.allowlist`: fixed PowerShell scripts; arbitrary model-generated scripts are rejected.
- `safety.confirmation_timeout_s`: destructive-action confirmation window.

---

## Testing & Evaluation

```powershell
# Run the full pytest unit-test suite (no network required)
.\.venv\Scripts\python.exe -m pytest -v

# Run the 50-utterance tool evaluation harness (all configured backends)
.\.venv\Scripts\python.exe -m evals.run_eval

# Quick smoke eval against one backend
.\.venv\Scripts\python.exe -m evals.run_eval --backends ollama --limit 10
.\.venv\Scripts\python.exe -m evals.run_eval --backends gemini --limit 10
```

The eval harness writes `evals/results/latest.json` with tool/argument accuracy plus TTFT and total-latency percentiles.

---

## Project Layout

```
assistant.py          CLI entrypoint and runtime wiring
agent.py              Streaming agent loop, fallback, tool-loop guards
hud.py                Animated Tkinter Nova HUD + thread-safe HudBridge
hud_session.py        HUD worker thread, typed/voice hybrid loop, HUD confirmations
config.py             Pydantic config schema and environment secrets
adapters/             DesktopAdapter protocol + Windows implementation
audio/                Capture, wake word, VAD, STT, TTS, voice pipeline
llm/                  Backend protocol, Ollama/OpenRouter, direct Gemini, router
safety/               Permission tiers, deterministic gate, kill switch
storage/              SQLite calendar/reminders/timers/notes
tools/                Tool registry and all tool groups
evals/                50-utterance tool-calling benchmark
tests/                Unit tests
```

---

## Troubleshooting

- **`Configured input audio device ... not found`**: set `audio.input_device_name` to `null` or a substring from the device list command above.
- **`Missing GEMINI_API_KEY` / `OPENROUTER_API_KEY`**: either add the key to `.env` or use Ollama only; cloud keys are optional. Selecting `--backend gemini` requires `GEMINI_API_KEY`.
- **HUD opens but no voice**: check the startup `[Audio] Using input [...]` and `[Audio] Input level` lines. If peak is near zero, unmute the mic (hardware key or Windows Settings > Privacy > Microphone) or change `audio.input_device_name`. Quiet microphones are boosted by `audio.agc: true` (up to 12×); raise `audio.agc_max_gain` or set `audio.input_gain` if needed. Set `wakeword.debug: true` to see what Nova heard. Try `--gui --text` to confirm the agent/tool side works, or `--no-wake` to bypass wake-word timing.
- **Wake word detected but command missed**: speak your command immediately after “Nova”, or say both in one breath (“Nova, what time is it”). Nova now uses the wake-detector transcript when it already contains a command.
- **Testing by playing “hey nova” through speakers**: Windows mic arrays apply echo cancellation, so speaker playback can be cancelled before the wake detector sees it. Speak directly into the microphone for a valid test.
- **Volume sounds too quiet/loud**: Nova maps `volume up`/`volume down` to `adjust_volume` in ±10% steps; use `set the volume to 40 percent` for an absolute level.
- **App name misheard**: common speech-to-text errors are corrected (`crome` → Chrome, `vscode` → Visual Studio Code, `notpad` → Notepad) before the app index is searched.
- **Destructive action denied immediately**: the confirmation dialog times out after 15 s; click **AUTHORIZE** or say **yes/confirm** in terminal voice mode.
- **Kill switch not registering**: use the default `pynput` backend in a non-elevated window, or run as Administrator with `"keyboard"`.
- **Audit/log location**: `%LOCALAPPDATA%\assistant\audit.jsonl` and `%LOCALAPPDATA%\assistant\assistant.db`.
