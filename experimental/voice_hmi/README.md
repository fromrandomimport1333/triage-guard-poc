# Voice HMI (experimental)

Owner: Houssein. Status: experimental. Synthetic tests and replays of synthetic (TTS) speech only; not yet tested with a real driver in a car.

Plays a car alert chime and a spoken prompt to the driver, listens, and reports **answered / no answer / unknown**
using voice activity detection (VAD). It replaces the simulated `hmi_button` source with `hmi_voice`
in `DriverResponse` (`src/triage_guard_cr01.py`).

| File | Role |
|---|---|
| `voice_hmi.py` | Rules engine: speech-band energy VAD with adaptive noise floor, prompt/listen state machine, policy adapter. Explicit timestamps, numpy only. |
| `voice_hmi_prototype.py` | Live loop (mic via `arecord` on a reader thread, prompt WAV via `pw-play`) or offline `--wav` replay. Stage log with `time.monotonic_ns()`. |
| `hmi_trigger.py` | **Gate entry point:** `run_prompt() -> DriverResponse` (blocking) and `VoicePrompt` (non-blocking `start / poll / cancel`). |
| `make_prompts.py` | Builds `prompts/prompt_<lang>.wav` once, offline: synthesised chime + Piper voice. |
| `prompts/` | `chime.wav`, `prompt_en.wav` (5.0 s), `prompt_fr.wav` (6.2 s), `prompt_fr+en.wav` (9.7 s). |
| `tests/test_voice_hmi.py` | 28 tests: VAD, state machine, detection robustness, policy mapping, offline replay. |
| `tests/test_voice_hmi_live.py` | 10 tests: live loop (process pause, mic stall, end of stream), chime, playback. |
| `tests/test_voice_hmi_trigger.py` | 7 tests: `run_prompt`, non-blocking use, cancel, errors, stage log. |

## Run it

```bash
# tests (no microphone needed)
python3 -m pytest -q tests/test_voice_hmi.py tests/test_voice_hmi_live.py tests/test_voice_hmi_trigger.py

# live: chime + prompt, then listen (needs arecord + pw-play/aplay)
python3 experimental/voice_hmi/voice_hmi_prototype.py --lang en
python3 experimental/voice_hmi/voice_hmi_prototype.py --lang fr --log results/voice_hmi_live.jsonl --log-events results/voice_hmi_events.jsonl
python3 experimental/voice_hmi/voice_hmi_prototype.py --device plughw:1,0     # other microphone (see arecord -l)
python3 experimental/voice_hmi/voice_hmi_prototype.py --no-chime              # old robotic spd-say voice

# offline replay of a 16-bit mono WAV (simulated prompt from 1.0 s to 3.5 s)
python3 experimental/voice_hmi/voice_hmi_prototype.py --wav rec.wav --prompt-at-ms 1000 --prompt-ms 2500
```

Prints one JSON line:

```json
{"hmi": {"state": "responded|no_response|unknown", "source_id": "hmi_voice",
         "at_ms": 16580, "valid": true}, "reason": "...", "attempts": 2, "speech_ms": 0}
```

### Rebuild the prompts (only if you change the text or the voice)

```bash
python3 -m venv /tmp/piper-venv && /tmp/piper-venv/bin/pip install piper-tts
/tmp/piper-venv/bin/python -m piper.download_voices --download-dir /tmp/voices en_US-ljspeech-medium fr_FR-siwis-medium
/tmp/piper-venv/bin/python experimental/voice_hmi/make_prompts.py --voices-dir /tmp/voices --lang en fr fr+en
```

Piper and the voice models stay outside the repo; only the rendered WAVs are kept.

## Use from the gate (integration)

```python
from hmi_trigger import VoicePrompt, run_prompt   # experimental/voice_hmi on sys.path

resp = run_prompt(lang="fr")          # blocking, DriverResponse

p = VoicePrompt(lang="fr+en", log_path="results/voice_hmi_events.jsonl").start()
while gate_running:
    resp = p.poll()                   # None until finished; the gate loop keeps running
    if resp is not None:
        obs = replace(obs, hmi=resp)  # read at once: trusted for 1.5 s only
        break
p.cancel()                            # if the event clears -> unknown / cancelled
```

* `at_ms` is `time.monotonic()` in ms. If the gate uses another clock, pass `gate_clock=lambda: gate_ms()`.
* `VoicePrompt` is single-use: create a new one to ask again.
* Any error (no `arecord`, broken mic, prompt not played, cancelled) returns `unknown`, `valid=False`.

## Flow

```
idle ─calibrate 1 s─→ prompting (chime + voice) ─done→ [echo guard 300 ms] listening (5 s)
                                                                │
   100 ms quiet, then voiced segment ≥ 250 ms ──────────────────┼──→ responded
   window ends, attempts < 2 ──→ prompting again (re-prompt)
   window ends, attempts = 2 ───────────────────────────────────┼──→ no_response
   mic fault / stall / stream end / prompt failed / cancelled ──┴──→ unknown
```

Full no-answer cycle: **21.8 s measured** (en, live run 2026-12-04); about 24 s (fr) and 31 s (fr+en) computed.

## Stage log (latency)

`--log-events` / `log_path` writes one JSON line per stage, all with `mono_ns` (`time.monotonic_ns()`) and
`t_ms` (audio time, same clock as `at_ms`): `calibration_start`, `prompt_start`, `prompt_end`,
`listen_start`, `result` (with `voice_onset_ms` when answered).

## Safety-relevant choices

* **Mic fault is not silence.** Digital zeros ≥ 500 ms, a microphone stuck at full scale, NaN frames,
  > 200 ms of missing audio, > 500 ms of invalid audio in a window, no audio delivered for 1 s
  (`mic_stalled`) or the stream ending all give `unknown`.
* **The loop never blocks on a dead microphone.** Audio is read on a separate thread; a watchdog ends the session.
* **A pause in our own process is not lost audio.** Frames are timed by sample count, so a burst of
  buffered frames is continuous audio.
* **The prompt cannot answer itself.** Audio is ignored while the prompt plays and for a 300 ms echo guard afterwards.
* **Prompt playback failure gives `unknown`.** If the driver never heard the prompt, their silence means nothing.
* **Speech band only (250–4000 Hz, Hann-windowed).** Engine/fan rumble and a DC offset do not count as voice.
* **Fresh onset.** Sound already running when listening starts (music during the prompt) is not an answer
  until there has been 100 ms of quiet.
* **A shout is an answer.** Clipped audio that varies counts as voice; only a flat full-scale signal is a fault.

## Known limitations

* The engine detects **voice-like sound**, not words or the driver's voice. Speech from a radio or a
  passenger (it has natural pauses) still gives `responded`. That error suppresses escalation: safe
  for actuation, but it can delay help. Music that starts *after* listening has begun can do the same.
  A stronger VAD (WebRTC, Silero) or keyword spotting is a drop-in change behind `classify(frame) -> VadDecision`.
* No barge-in and no echo cancellation: an answer given while the prompt is still playing is lost.
* All timings (5 s window, 2 attempts, 250 ms speech, 100 ms quiet) are engineering defaults, not validated.
* Not yet tested live with a real microphone and real drivers; the speech checks used Piper TTS audio.

## Disclosures

| Item | Use | Licence |
|---|---|---|
| [Piper](https://github.com/OHF-Voice/piper1-gpl) `piper-tts` 1.9.0 | Build-time only: renders the prompt WAVs. Not run in the vehicle, not in the repo. | GPL-3.0-or-later |
| Voice `en_US-ljspeech-medium` ([rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)) | English prompt | Model trained on [LJ Speech](https://keithito.com/LJ-Speech-Dataset/): public domain |
| Voice `fr_FR-siwis-medium` ([rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)) | French prompt | Trained on the [SIWIS](https://datashare.is.ed.ac.uk/handle/10283/2353) dataset: CC-BY 4.0 (credit required) |
| Alert chime | Before every prompt | Synthesised in `make_prompts.py` (own work) |
| NumPy | Signal processing | BSD-3-Clause |
| `arecord` / `aplay` (alsa-utils), `pw-play` (PipeWire), `spd-say` (fallback) | Audio I/O, called as system tools | GPL-2.0 / MIT / GPL-2.0 |
