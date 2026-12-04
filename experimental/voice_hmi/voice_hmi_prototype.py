"""Voice HMI prototype: speak a prompt, listen, print answered / no answer.

Live (Linux): microphone via ``arecord``. The prompt is ``prompts/prompt_<lang>.wav``
(car chime + recorded voice, built by ``make_prompts.py``) played with ``pw-play``;
without it, falls back to ``spd-say`` (or ``espeak-ng``).
Offline:      ``--wav file.wav`` replays a 16-bit mono recording with a simulated prompt.

    python experimental/voice_hmi/voice_hmi_prototype.py
    python experimental/voice_hmi/voice_hmi_prototype.py --lang fr+en
    python experimental/voice_hmi/voice_hmi_prototype.py --wav sample.wav --prompt-at-ms 1000
    python experimental/voice_hmi/voice_hmi_prototype.py --log results/voice_hmi.jsonl

Experimental, unvalidated. Prints a JSON line in the DriverResponse format.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # project root for src/

from voice_hmi import (  # noqa: E402
    ECHO_GUARD_MS, FRAME_MS, PROMPT_TEXT, SAMPLE_RATE, SOURCE_ID, AudioFrame, VoicePromptSession,
    VoiceResult, pcm16_to_float, run_offline)


def now_ms() -> int:
    return int(time.monotonic() * 1000)


def tts_command(text: str) -> list[str] | None:
    if shutil.which("spd-say"):
        return ["spd-say", "-w", text]          # -w waits until speech has finished
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return [exe, text]
    return None


PROMPT_DIR = os.path.join(HERE, "prompts")


def prompt_wav(lang: str, prompt_dir: str = PROMPT_DIR) -> str | None:
    """Pre-rendered prompt (chime + speech) built by make_prompts.py, if present."""
    path = os.path.join(prompt_dir, f"prompt_{lang}.wav")
    return path if os.path.isfile(path) else None


def wav_duration_ms(path: str) -> int:
    with wave.open(path, "rb") as w:
        return int(1000 * w.getnframes() / w.getframerate())


def play_command(path: str) -> list[str] | None:
    for exe in ("pw-play", "paplay", "aplay"):     # all block until playback ends
        if shutil.which(exe):
            return [exe, path] if exe != "aplay" else [exe, "-q", path]
    return None


def speak_async(text: str, on_done, wav: str | None = None) -> None:
    cmd = (play_command(wav) if wav else None) or tts_command(text)

    def run():
        ok = False
        if cmd:
            try:
                ok = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=20).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
        on_done(ok, now_ms())
    threading.Thread(target=run, daemon=True).start()


FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2
MIC_STALL_MS = 1000     # no audio delivered for this long (wall clock) -> microphone stalled
POLL_S = 0.05           # how often the loop wakes up when no audio arrives


class MicReader:
    """Reads fixed-size PCM frames from a byte stream on a background thread.

    The blocking ``read()`` lives here, so the session loop never blocks on a
    dead microphone: ``get()`` returns None after ``timeout_s`` and the loop
    can notice the stall. End of stream is reported as ``b""``.
    """

    def __init__(self, stream, frame_bytes: int = FRAME_BYTES) -> None:
        self._q: queue.Queue[bytes] = queue.Queue()
        self._stream = stream
        self._frame_bytes = frame_bytes
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            while True:
                buf = self._stream.read(self._frame_bytes)
                if len(buf) < self._frame_bytes:
                    break
                self._q.put(buf)
        except (OSError, ValueError):
            pass
        self._q.put(b"")

    def get(self, timeout_s: float) -> bytes | None:
        try:
            return self._q.get(timeout=timeout_s)
        except queue.Empty:
            return None


class EventLog:
    """Appends one JSON line per stage, stamped with ``time.monotonic_ns()``.

    Stages: calibration_start, prompt_start, prompt_end, listen_start, result
    (with voice_onset_ms when answered). ``t_ms`` is audio-stream time, the
    same clock as ``DriverResponse.at_ms``.
    """

    def __init__(self, path: str | None = None, session_id: str | None = None) -> None:
        self.path = path
        self.session_id = session_id or f"{time.time_ns():x}"
        self.events: list[dict] = []

    def __call__(self, stage: str, t_ms: int, **fields) -> None:
        ev = {"session": self.session_id, "stage": stage, "t_ms": int(t_ms),
              "mono_ns": time.monotonic_ns(), **fields}
        self.events.append(ev)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(ev) + "\n")


def run_session(get_chunk, speak, clock=now_ms, calibrate_ms: int = 1000,
                stall_ms: int = MIC_STALL_MS, session: VoicePromptSession | None = None,
                on_event=None, stop: threading.Event | None = None) -> VoiceResult:
    """Drive one prompt-and-listen session from a live frame source.

    ``get_chunk(timeout_s)`` returns one PCM16 frame, ``b""`` at end of stream,
    or None if nothing arrived in time. ``speak(on_done)`` plays the prompt and
    later calls ``on_done(ok, t_ms)`` from any thread.

    Timing: frames are stamped from the sample count, anchored at the first
    frame's arrival. A pause in this process only delays frames, so a burst of
    buffered frames is still continuous audio and is not an ``audio_gap``.
    Real stalls are caught by a wall-clock watchdog (``stall_ms``) -> unknown.

    ``on_event(stage, t_ms, **fields)`` is called at each stage (see EventLog).
    Setting ``stop`` ends the session as ``unknown`` / ``cancelled``.
    """
    s = session or VoicePromptSession()
    emit = on_event or (lambda *a, **k: None)
    events: list[tuple[bool, int]] = []
    lock = threading.Lock()

    def prompt_done(ok: bool, t: int) -> None:
        with lock:
            events.append((ok, t))

    anchor: int | None = None       # stream time of sample 0
    n_frames = 0
    last_arrival = clock()

    def prompt(t: int) -> None:
        emit("prompt_start", t, attempt=s.attempts)
        speak(prompt_done)

    def report(r: VoiceResult) -> VoiceResult:
        extra = {"voice_onset_ms": r.at_ms - r.speech_ms} if r.state == "responded" else {}
        emit("result", r.at_ms, state=r.state, reason=r.reason, attempts=r.attempts,
             speech_ms=r.speech_ms, **extra)
        return r

    def finish(reason: str, t: int) -> VoiceResult:
        if s.state == s.IDLE:
            return report(VoiceResult("unknown", t, reason, 0))
        s.cancel(t, reason)
        return report(s.result)

    while s.state != s.DONE:
        if stop is not None and stop.is_set():
            return finish("cancelled", clock())
        buf = get_chunk(POLL_S)
        wall = clock()
        if buf is None:
            if wall - last_arrival > stall_ms:
                return finish("mic_stalled", wall)
            continue
        if len(buf) < FRAME_BYTES:
            return finish("mic_stream_ended", wall)
        last_arrival = wall
        if anchor is None:
            anchor = wall - FRAME_MS
            emit("calibration_start", anchor)
        t = anchor + n_frames * FRAME_MS
        n_frames += 1
        frame = AudioFrame(t, pcm16_to_float(buf))

        if s.state == s.IDLE:
            if t - anchor < calibrate_ms:
                s.observe_background(frame)
                continue
            s.start(t)
            prompt(t)
        with lock:
            pending, events[:] = list(events), []
        for ok, te in pending:
            emit("prompt_end", te, ok=ok, attempt=s.attempts)
            if ok:
                s.prompt_finished(te)
                if s.state == s.LISTENING:
                    emit("listen_start", te + ECHO_GUARD_MS, attempt=s.attempts)
            else:
                s.prompt_failed(te)
        if s.feed(frame) == "play_prompt":
            prompt(t)
    return report(s.result)


def run_live(text: str, calibrate_ms: int, device: str | None,
             wav: str | None = None, on_event=None,
             stop: threading.Event | None = None) -> VoiceResult:
    if not shutil.which("arecord"):
        sys.exit("arecord not found (install alsa-utils) -- or use --wav")
    cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(SAMPLE_RATE)]
    if device:
        cmd += ["-D", device]
    rec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    mic = MicReader(rec.stdout)
    attempt = [0]

    def speak(on_done) -> None:
        attempt[0] += 1
        what = os.path.basename(wav) if wav else repr(text)
        print(f"[voice-hmi] prompt #{attempt[0]}: {what}", file=sys.stderr)
        speak_async(text, on_done, wav)

    try:
        return run_session(mic.get, speak, calibrate_ms=calibrate_ms, on_event=on_event, stop=stop)
    finally:
        rec.terminate()


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            sys.exit("need 16-bit mono WAV")
        return pcm16_to_float(w.readframes(w.getnframes())), w.getframerate()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default=PROMPT_TEXT, help="spoken with spd-say if no prompt WAV is found")
    ap.add_argument("--lang", default="en",
                    help="prompt language: plays prompts/prompt_<lang>.wav (chime + voice), en, fr or fr+en")
    ap.add_argument("--prompt-dir", default=PROMPT_DIR, help="folder with prompt_<lang>.wav files")
    ap.add_argument("--no-chime", action="store_true", help="ignore prompt WAVs and use spd-say")
    ap.add_argument("--wav", help="replay a 16-bit mono WAV instead of the microphone")
    ap.add_argument("--prompt-at-ms", type=int, default=1000, help="(--wav) when the prompt starts")
    ap.add_argument("--prompt-ms", type=int, default=2500, help="(--wav) simulated prompt length")
    ap.add_argument("--calibrate-ms", type=int, default=1000, help="(live) background noise calibration")
    ap.add_argument("--device", help="(live) ALSA capture device, e.g. hw:1,0")
    ap.add_argument("--log", help="append the JSON result to this file")
    ap.add_argument("--log-events", help="(live) append one JSON line per stage (monotonic_ns) for latency")
    a = ap.parse_args()

    if a.wav:
        samples, sr = read_wav(a.wav)
        r = run_offline(samples, a.prompt_at_ms, a.prompt_ms, sr)
    else:
        wav = None if a.no_chime else prompt_wav(a.lang, a.prompt_dir)
        if wav is None and not a.no_chime:
            print(f"[voice-hmi] no prompt_{a.lang}.wav in {a.prompt_dir}: falling back to spd-say "
                  "(build it with make_prompts.py)", file=sys.stderr)
        r = run_live(a.text, a.calibrate_ms, a.device, wav, on_event=EventLog(a.log_events))

    out = {"hmi": {"state": r.state, "source_id": SOURCE_ID, "at_ms": r.at_ms,
                   "valid": r.state != "unknown"},
           "reason": r.reason, "attempts": r.attempts, "speech_ms": r.speech_ms}
    line = json.dumps(out)
    print(line)
    if a.log:
        with open(a.log, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
