"""Tests for the gate entry point (run_prompt / VoicePrompt) and the stage log."""
import json
import os
import sys
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experimental", "voice_hmi"))
sys.path.insert(0, ROOT)

from voice_hmi import FRAME_MS, SAMPLE_RATE, VoiceResult  # noqa: E402
from voice_hmi_prototype import EventLog, run_session  # noqa: E402
from hmi_trigger import VoicePrompt, run_prompt  # noqa: E402
from src.triage_guard_cr01 import DriverResponse  # noqa: E402

N = SAMPLE_RATE * FRAME_MS // 1000
rng = np.random.default_rng(2)


def pcm(samples):
    x = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    return [x[i:i + N].tobytes() for i in range(0, len(x) - N + 1, N)]


def noise(ms):
    return rng.standard_normal(SAMPLE_RATE * ms // 1000) * 0.003


def voice(ms):
    t = np.arange(SAMPLE_RATE * ms // 1000) / SAMPLE_RATE
    return 0.2 * sum(np.sin(2 * np.pi * 150 * k * t) / k for k in (1, 2, 3)) / 1.8 + noise(ms)


def scripted_runner(samples, block=None):
    """A runner with the same signature as run_live, fed from a fake microphone."""
    frames = pcm(samples)

    def runner(text, calibrate_ms, device, wav, on_event=None, stop=None):
        clock = {"t": 0}

        def get(timeout_s):
            if block is not None:
                block.wait()
            if stop is not None and stop.is_set():
                return None
            clock["t"] += FRAME_MS
            return frames.pop(0) if frames else b""

        def speak(on_done):
            on_done(True, clock["t"])

        return run_session(get, speak, clock=lambda: clock["t"], calibrate_ms=calibrate_ms,
                           on_event=on_event, stop=stop)
    return runner


ANSWER = np.concatenate([noise(1500), voice(800), noise(300)])


def test_run_prompt_returns_driver_response():
    r = run_prompt(runner=scripted_runner(ANSWER))
    assert isinstance(r, DriverResponse)
    assert (r.state, r.source_id, r.valid) == ("responded", "hmi_voice", True)


def test_gate_clock_offset_is_applied():
    r = run_prompt(runner=scripted_runner(ANSWER), gate_clock=lambda: 10**9)
    base = run_prompt(runner=scripted_runner(ANSWER))
    assert r.at_ms > 10**8 and base.at_ms < 10**8


def test_non_blocking_poll_and_cancel_gives_unknown():
    gate = threading.Event()
    p = VoicePrompt(runner=scripted_runner(noise(30_000), block=gate)).start()
    assert p.poll() is None and not p.done        # gate loop is not blocked
    p.cancel()
    gate.set()
    r = p.wait(5.0)
    assert r is not None and r.state == "unknown" and r.valid is False
    assert p.result.reason == "cancelled"


def test_internal_error_is_unknown_never_no_response():
    def broken(*a, **k):
        raise SystemExit("arecord not found")
    r = run_prompt(runner=broken)
    assert r.state == "unknown" and r.valid is False


def test_cannot_start_twice():
    p = VoicePrompt(runner=scripted_runner(ANSWER)).start()
    p.wait(5.0)
    try:
        p.start()
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_stage_log_has_monotonic_timestamps_in_order(tmp_path):
    path = tmp_path / "events.jsonl"
    r = run_prompt(runner=scripted_runner(ANSWER), log_path=str(path))
    assert r.state == "responded"
    ev = [json.loads(line) for line in path.read_text().splitlines()]
    stages = [e["stage"] for e in ev]
    assert stages == ["calibration_start", "prompt_start", "prompt_end", "listen_start", "result"]
    assert all(a["mono_ns"] <= b["mono_ns"] for a, b in zip(ev, ev[1:]))
    assert len({e["session"] for e in ev}) == 1
    res = ev[-1]
    assert res["voice_onset_ms"] <= res["t_ms"] and res["state"] == "responded"


def test_event_log_without_file_keeps_events_in_memory():
    log = EventLog()
    log("prompt_start", 5, attempt=1)
    assert log.events[0]["stage"] == "prompt_start" and "mono_ns" in log.events[0]
