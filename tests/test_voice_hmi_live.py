"""Tests for the live loop of the voice HMI prototype (no real microphone).

A fake microphone delivers PCM16 frames with a scripted wall clock, so we can
reproduce a process pause (frames arrive late, in a burst) and a dead
microphone (no frames at all) deterministically.
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experimental", "voice_hmi"))
sys.path.insert(0, ROOT)

from voice_hmi import FRAME_MS, LISTEN_WINDOW_MS, SAMPLE_RATE  # noqa: E402
from voice_hmi_prototype import MIC_STALL_MS, POLL_S, MicReader, run_session  # noqa: E402

N = SAMPLE_RATE * FRAME_MS // 1000
rng = np.random.default_rng(1)


def noise(ms, level=0.003):
    return rng.standard_normal(SAMPLE_RATE * ms // 1000) * level


def voice(ms, amp=0.2):
    t = np.arange(SAMPLE_RATE * ms // 1000) / SAMPLE_RATE
    sig = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in (1, 2, 3))
    return amp * sig / 1.8 + noise(ms)


def pcm_frames(samples):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    return [pcm[i:i + N].tobytes() for i in range(0, len(pcm) - N + 1, N)]


class FakeMic:
    """Scripted source. Each step is (wall_ms_to_advance, payload)."""

    def __init__(self, steps, then_stall=False):
        self.t = 0
        self.steps = list(steps)
        self.then_stall = then_stall

    def clock(self):
        return self.t

    def get(self, timeout_s):
        if self.steps:
            adv, payload = self.steps.pop(0)
            self.t += adv
            return payload
        if self.then_stall:
            self.t += int(timeout_s * 1000)
            return None
        return b""


def steady(frames):
    return [(FRAME_MS, f) for f in frames]


def speaker(mic, log):
    def speak(on_done):
        log.append(mic.clock())
        on_done(True, mic.clock())   # prompt takes no time in this harness
    return speak


def test_answer_after_prompt_is_responded():
    frames = pcm_frames(np.concatenate([noise(1500), voice(800), noise(500)]))
    mic, prompts = FakeMic(steady(frames)), []
    r = run_session(mic.get, speaker(mic, prompts), clock=mic.clock)
    assert r.state == "responded" and len(prompts) == 1


def test_process_pause_with_buffered_burst_is_not_an_audio_gap():
    # The process freezes for 400 ms; arecord keeps buffering, so the next 20
    # frames arrive at once. No audio was lost -> must not be 'unknown'.
    frames = pcm_frames(np.concatenate([noise(1600), noise(400), voice(800), noise(500)]))
    pause_at = 1600 // FRAME_MS
    steps = steady(frames[:pause_at])
    steps.append((400 + FRAME_MS, frames[pause_at]))
    steps += [(0, f) for f in frames[pause_at + 1:pause_at + 20]]
    steps += steady(frames[pause_at + 20:])
    mic, prompts = FakeMic(steps), []
    r = run_session(mic.get, speaker(mic, prompts), clock=mic.clock)
    assert r.state == "responded", r


def test_pause_then_silence_still_reaches_no_response():
    total = 1000 + 2 * (LISTEN_WINDOW_MS + 400) + 500
    frames = pcm_frames(noise(total))
    pause_at = 2000 // FRAME_MS
    steps = steady(frames[:pause_at]) + [(500, frames[pause_at])]
    steps += [(0, f) for f in frames[pause_at + 1:pause_at + 24]] + steady(frames[pause_at + 24:])
    mic, prompts = FakeMic(steps), []
    r = run_session(mic.get, speaker(mic, prompts), clock=mic.clock)
    assert r.state == "no_response" and r.attempts == 2 and len(prompts) == 2


def test_microphone_stall_while_listening_is_unknown_and_returns():
    frames = pcm_frames(noise(2000))
    mic, prompts = FakeMic(steady(frames), then_stall=True), []
    r = run_session(mic.get, speaker(mic, prompts), clock=mic.clock)
    assert r.state == "unknown" and r.reason == "mic_stalled"
    # gave up within the stall budget (+ one poll), not at the end of the window
    assert mic.t - 2000 <= MIC_STALL_MS + POLL_S * 1000 + FRAME_MS


def test_microphone_stall_before_prompt_is_unknown():
    frames = pcm_frames(noise(400))
    mic, prompts = FakeMic(steady(frames), then_stall=True), []
    r = run_session(mic.get, speaker(mic, prompts), clock=mic.clock)
    assert r.state == "unknown" and r.reason == "mic_stalled" and prompts == []


def test_stream_end_is_unknown():
    frames = pcm_frames(noise(1500))
    mic, prompts = FakeMic(steady(frames)), []
    r = run_session(mic.get, speaker(mic, prompts), clock=mic.clock)
    assert r.state == "unknown" and r.reason == "mic_stream_ended"


def test_mic_reader_does_not_block_on_a_silent_pipe():
    rfd, wfd = os.pipe()
    with os.fdopen(rfd, "rb", buffering=0) as rd, os.fdopen(wfd, "wb", buffering=0) as wr:
        mic = MicReader(rd)
        frame = pcm_frames(noise(40))[0]
        wr.write(frame)
        assert mic.get(1.0) == frame
        t0 = time.monotonic()
        assert mic.get(0.1) is None            # nothing written: returns, doesn't hang
        assert time.monotonic() - t0 < 0.5
        wr.close()
        assert mic.get(1.0) == b""             # writer closed -> end of stream


# ------------------------------------------------------------ prompt audio
import wave  # noqa: E402

from make_prompts import OUT_RATE, chime, write_wav  # noqa: E402
from voice_hmi_prototype import play_command, prompt_wav, wav_duration_ms  # noqa: E402


def test_chime_is_short_clean_and_not_clipped():
    x = chime()
    assert 1.0 < len(x) / OUT_RATE < 2.0
    assert 0.3 < np.max(np.abs(x)) <= 0.5          # headroom, no clipping
    assert abs(x[0]) < 1e-3 and abs(x[-1]) < 0.05  # no click at start, decayed at end


def test_prompt_wav_lookup_and_duration(tmp_path):
    assert prompt_wav("fr", str(tmp_path)) is None
    write_wav(str(tmp_path / "prompt_fr.wav"), chime())
    path = prompt_wav("fr", str(tmp_path))
    assert path and abs(wav_duration_ms(path) - 1000 * len(chime()) / OUT_RATE) < 2
    with wave.open(path) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, OUT_RATE)


def test_play_command_blocks_until_done(monkeypatch):
    import voice_hmi_prototype as p
    monkeypatch.setattr(p.shutil, "which", lambda exe: "/usr/bin/aplay" if exe == "aplay" else None)
    assert play_command("x.wav") == ["aplay", "-q", "x.wav"]
    monkeypatch.setattr(p.shutil, "which", lambda exe: None)
    assert play_command("x.wav") is None   # caller then falls back to spd-say
