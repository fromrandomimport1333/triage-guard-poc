"""Voice HMI rules engine: spoken prompt + "answered / no answer" via VAD.

Status: experimental, unvalidated. All constants are illustrative engineering
defaults, NOT validated timings.

What it decides: whether the driver produced *any voice activity* after a
spoken prompt. It does not recognise words, verify the speaker, or judge
alertness. Its output maps onto ``DriverResponse`` in
``src/triage_guard_cr01.py`` with source id ``hmi_voice``.

Design rules (mirroring the camera front end):
* explicit timestamps on every frame; no audio-library import here;
* a microphone fault is ``unknown``, never ``no_response`` -- silence from a
  dead or muted microphone must not be read as an unresponsive driver;
* the prompt's own audio is never counted as an answer (echo guard).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import math

import numpy as np

# ------------------------------------------------------------------ constants
SAMPLE_RATE = 16_000
FRAME_MS = 20                       # 320 samples at 16 kHz
LISTEN_WINDOW_MS = 5_000            # time the driver has to answer after each prompt
ECHO_GUARD_MS = 300                 # ignore audio right after the prompt ends (TTS tail / reverb)
MAX_ATTEMPTS = 2                    # prompt is spoken up to this many times
MIN_SPEECH_MS = 250                 # one voiced segment this long counts as an answer (a short "yes")
SPEECH_HANGOVER_MS = 150            # voiced frames separated by <= this belong to one segment
ONSET_QUIET_MS = 100                # a segment counts only after this much quiet in the window:
                                    # sound already running when listening starts is not an answer
MAX_FRAME_GAP_MS = 200              # missing audio longer than this -> unknown
INVALID_BUDGET_MS = 500             # invalid audio in one window beyond this -> unknown
DIGITAL_SILENCE_MS = 500            # exact zeros this long -> microphone muted / disconnected
CLIP_LEVEL = 0.99
CLIP_FRACTION = 0.3                 # frame with more clipped samples than this is clipped
STUCK_STD = 0.01                    # clipped AND flat (std below this) = stuck microphone -> invalid;
                                    # clipped but varying = a shout -> voiced
VAD_BAND_HZ = (250.0, 4000.0)       # loudness is measured in the speech band only (no fan / road rumble)

VAD_MARGIN_DB = 10.0                # speech must exceed the noise floor by this much
VAD_ABS_MIN_DBFS = -45.0            # and be at least this loud in absolute terms
NOISE_FLOOR_INIT_DBFS = -60.0
NOISE_FLOOR_RANGE_DBFS = (-70.0, -20.0)
NOISE_FLOOR_ALPHA = 0.05

SOURCE_ID = "hmi_voice"

PROMPT_TEXT = "Driver, are you okay? Please answer out loud."


# ------------------------------------------------------------------ frames
@dataclass(frozen=True)
class AudioFrame:
    """One block of mono audio. ``samples`` are floats in [-1, 1]; None = frame lost."""
    t_ms: int
    samples: Optional[np.ndarray]
    sample_rate: int = SAMPLE_RATE

    @property
    def duration_ms(self) -> int:
        if self.samples is None or len(self.samples) == 0:
            return FRAME_MS
        return int(round(1000 * len(self.samples) / self.sample_rate))


def pcm16_to_float(buf: bytes) -> np.ndarray:
    return np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0


def frame_dbfs(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20.0 * math.log10(rms) if rms > 0 else -math.inf


def band_dbfs(samples: np.ndarray, sample_rate: int = SAMPLE_RATE,
              band: tuple[float, float] = VAD_BAND_HZ) -> float:
    """RMS level (dBFS) of the speech band only. DC offset and rumble do not count."""
    x = np.asarray(samples, dtype=np.float64)
    w = np.hanning(len(x))                            # limits leakage of low rumble into the band
    power = np.abs(np.fft.rfft(x * w)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sample_rate)
    inband = float(power[(freqs >= band[0]) & (freqs <= band[1])].sum())
    mean_square = 2.0 * inband / (len(x) * float(np.sum(w ** 2)))   # Parseval, windowed, one-sided
    return 10.0 * math.log10(mean_square) if mean_square > 0 else -math.inf


# ------------------------------------------------------------------ VAD
@dataclass
class VadDecision:
    valid: bool
    voiced: bool
    dbfs: float
    reason: str = ""


class EnergyVad:
    """Energy VAD with an adaptive noise floor.

    Deliberately simple and dependency-free. A stronger VAD (WebRTC, Silero)
    can replace it: anything with ``classify(frame) -> VadDecision`` works.
    Known weakness: any loud sound (radio, passenger, road bump) counts as voice.
    """

    def __init__(self) -> None:
        self.noise_floor = NOISE_FLOOR_INIT_DBFS
        self.zero_run_ms = 0

    def classify(self, frame: AudioFrame) -> VadDecision:
        s = frame.samples
        if s is None or len(s) == 0 or not np.all(np.isfinite(s)):
            return VadDecision(False, False, -math.inf, "frame_missing")
        if np.mean(np.abs(s) >= CLIP_LEVEL) > CLIP_FRACTION:
            if np.std(s) < STUCK_STD:
                return VadDecision(False, False, 0.0, "clipped")    # stuck at full scale
            self.zero_run_ms = 0
            return VadDecision(True, True, 0.0, "clipped_voice")   # overloaded by a shout
        if not np.any(s):
            self.zero_run_ms += frame.duration_ms
            if self.zero_run_ms >= DIGITAL_SILENCE_MS:
                return VadDecision(False, False, -math.inf, "digital_silence")
            return VadDecision(True, False, -math.inf)
        self.zero_run_ms = 0
        db = band_dbfs(s, frame.sample_rate)
        voiced = db > max(self.noise_floor + VAD_MARGIN_DB, VAD_ABS_MIN_DBFS)
        if not voiced:
            self.update_noise(db)
        return VadDecision(True, voiced, db)

    def update_noise(self, db: float) -> None:
        if math.isfinite(db):
            lo, hi = NOISE_FLOOR_RANGE_DBFS
            nf = self.noise_floor + NOISE_FLOOR_ALPHA * (db - self.noise_floor)
            self.noise_floor = min(max(nf, lo), hi)


# ------------------------------------------------------------------ session
@dataclass(frozen=True)
class VoiceResult:
    state: str                      # 'responded' | 'no_response' | 'unknown'
    at_ms: int
    reason: str
    attempts: int
    speech_ms: int = 0


@dataclass
class _Window:
    listen_from: int
    listen_until: int
    last_frame_end: Optional[int] = None
    invalid_ms: int = 0
    seg_start: Optional[int] = None
    last_voiced_end: Optional[int] = None
    best_speech_ms: int = 0
    quiet_ms: int = 0
    armed: bool = False             # True once ONSET_QUIET_MS of quiet was heard in this window


class VoicePromptSession:
    """One prompt-and-listen exchange.

    Usage::

        s = VoicePromptSession()
        action = s.start(now)            # -> 'play_prompt'
        ... speak PROMPT_TEXT ...
        s.prompt_finished(now)           # or s.prompt_failed(now)
        for frame in mic: action = s.feed(frame)   # may return 'play_prompt' again
        s.tick(now)                      # call periodically so missing audio is noticed
        s.result                         # VoiceResult once finished

    States: idle -> prompting -> listening -> (prompting -> listening)* -> done.
    """
    IDLE, PROMPTING, LISTENING, DONE = "idle", "prompting", "listening", "done"

    def __init__(self, vad: Optional[EnergyVad] = None, max_attempts: int = MAX_ATTEMPTS,
                 listen_window_ms: int = LISTEN_WINDOW_MS) -> None:
        self.vad = vad or EnergyVad()
        self.max_attempts = max_attempts
        self.listen_window_ms = listen_window_ms
        self.state = self.IDLE
        self.attempts = 0
        self.result: Optional[VoiceResult] = None
        self._w: Optional[_Window] = None

    # -- background calibration (before the prompt) --
    def observe_background(self, frame: AudioFrame) -> None:
        """Feed cabin audio before the prompt so the noise floor is realistic."""
        d = self.vad.classify(frame)
        if d.valid and d.voiced:
            self.vad.update_noise(d.dbfs)  # sustained loud background raises the floor

    # -- prompt lifecycle --
    def start(self, now_ms: int) -> str:
        if self.state != self.IDLE:
            raise RuntimeError(f"start() in state {self.state}")
        return self._prompt()

    def _prompt(self) -> str:
        self.attempts += 1
        self.state = self.PROMPTING
        self._w = None
        return "play_prompt"

    def prompt_finished(self, now_ms: int) -> None:
        if self.state != self.PROMPTING:
            return
        start = now_ms + ECHO_GUARD_MS
        self._w = _Window(listen_from=start, listen_until=start + self.listen_window_ms)
        self.state = self.LISTENING

    def prompt_failed(self, now_ms: int, reason: str = "prompt_playback_failed") -> None:
        """The driver never heard the prompt, so silence means nothing."""
        if self.state == self.PROMPTING:
            self._finish("unknown", now_ms, reason)

    def cancel(self, now_ms: int, reason: str = "cancelled") -> None:
        if self.state != self.DONE:
            self._finish("unknown", now_ms, reason)

    # -- audio --
    def feed(self, frame: AudioFrame) -> Optional[str]:
        if self.state != self.LISTENING:
            return None
        w = self._w
        end = frame.t_ms + frame.duration_ms
        if end <= w.listen_from:
            return None  # still inside the echo guard
        if w.last_frame_end is not None and frame.t_ms - w.last_frame_end > MAX_FRAME_GAP_MS:
            self._finish("unknown", frame.t_ms, "audio_gap")
            return None
        w.last_frame_end = end

        d = self.vad.classify(frame)
        if not d.valid:
            w.invalid_ms += frame.duration_ms
            if w.invalid_ms > INVALID_BUDGET_MS or d.reason == "digital_silence":
                self._finish("unknown", end, f"mic_{d.reason}")
                return None
        elif d.voiced and not w.armed:
            w.quiet_ms = 0                  # sound carried over from before listening: wait for quiet
        elif d.voiced:
            if w.seg_start is None or frame.t_ms - w.last_voiced_end > SPEECH_HANGOVER_MS:
                w.seg_start = max(frame.t_ms, w.listen_from)
            w.last_voiced_end = end
            seg = w.last_voiced_end - w.seg_start
            w.best_speech_ms = max(w.best_speech_ms, seg)
            if seg >= MIN_SPEECH_MS:
                self._finish("responded", end, "voice_activity", seg)
                return None
        else:
            w.quiet_ms += frame.duration_ms
            if w.quiet_ms >= ONSET_QUIET_MS:
                w.armed = True
        return self._check_timeout(end)

    def tick(self, now_ms: int) -> Optional[str]:
        """Advance time without audio; detects a stalled microphone."""
        if self.state != self.LISTENING:
            return None
        w = self._w
        ref = w.last_frame_end if w.last_frame_end is not None else w.listen_from
        if now_ms - ref > MAX_FRAME_GAP_MS:
            self._finish("unknown", now_ms, "audio_gap")
            return None
        return self._check_timeout(now_ms)

    def _check_timeout(self, now_ms: int) -> Optional[str]:
        w = self._w
        if now_ms < w.listen_until:
            return None
        if self.attempts < self.max_attempts:
            return self._prompt()
        self._finish("no_response", w.listen_until, "no_voice_activity", w.best_speech_ms)
        return None

    def _finish(self, state: str, at_ms: int, reason: str, speech_ms: int = 0) -> None:
        self.result = VoiceResult(state, int(at_ms), reason, self.attempts, int(speech_ms))
        self.state = self.DONE


# ------------------------------------------------------------------ policy adapter
def to_driver_response(result: VoiceResult, source_id: str = SOURCE_ID):
    """Map a session result onto the supervisor's ``DriverResponse``.

    ``unknown`` is marked invalid so the policy treats it as missing evidence,
    never as non-response. Freshness (MAX_EVIDENCE_AGE_MS) is enforced by the
    policy against ``at_ms``.
    """
    from src.triage_guard_cr01 import DriverResponse
    return DriverResponse(result.state, source_id, result.at_ms, valid=result.state != "unknown")


def run_offline(samples: np.ndarray, prompt_at_ms: int, prompt_ms: int,
                sample_rate: int = SAMPLE_RATE, session: Optional[VoicePromptSession] = None,
                ) -> VoiceResult:
    """Replay a recording through a session. The prompt is simulated: it starts at
    ``prompt_at_ms`` and lasts ``prompt_ms`` each time it is (re)played."""
    s = session or VoicePromptSession()
    n = sample_rate * FRAME_MS // 1000
    prompt_end: Optional[int] = None
    for i in range(0, len(samples) - n + 1, n):
        t = i * 1000 // sample_rate
        f = AudioFrame(t, samples[i:i + n], sample_rate)
        if s.state == s.IDLE:
            if t >= prompt_at_ms:
                s.start(t)
                prompt_end = t + prompt_ms
            else:
                s.observe_background(f)
                continue
        if s.state == s.PROMPTING and prompt_end is not None and t >= prompt_end:
            s.prompt_finished(t)
        if s.feed(f) == "play_prompt":
            prompt_end = t + prompt_ms
        if s.state == s.DONE:
            break
    if s.result is None:
        last = len(samples) * 1000 // sample_rate
        s.cancel(last, "recording_ended")
    return s.result
