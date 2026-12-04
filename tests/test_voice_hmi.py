"""Synthetic tests for the experimental voice HMI.

They check the state machine and fail-safe mapping on constructed audio.
They say nothing about detection performance on real voices in a real cabin.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experimental", "voice_hmi"))
sys.path.insert(0, ROOT)

from voice_hmi import (  # noqa: E402
    AudioFrame, EnergyVad, VoicePromptSession, VoiceResult, run_offline, to_driver_response,
    ECHO_GUARD_MS, FRAME_MS, LISTEN_WINDOW_MS, MAX_ATTEMPTS, MIN_SPEECH_MS, SAMPLE_RATE)
from src.triage_guard_cr01 import MAX_EVIDENCE_AGE_MS  # noqa: E402

N = SAMPLE_RATE * FRAME_MS // 1000
rng = np.random.default_rng(0)


def noise(ms, level=0.003):
    return (rng.standard_normal(SAMPLE_RATE * ms // 1000) * level).astype(np.float32)


def voice(ms, amp=0.2):
    t = np.arange(SAMPLE_RATE * ms // 1000) / SAMPLE_RATE
    # 150 Hz fundamental with harmonics and a syllable-rate envelope
    sig = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in (1, 2, 3))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)
    return (amp * sig * env / 1.8).astype(np.float32) + noise(ms)


def cat(*parts):
    return np.concatenate(parts)


def listening_session():
    s = VoicePromptSession()
    assert s.start(0) == "play_prompt"
    s.prompt_finished(0)
    return s


def feed_all(s, samples, t0):
    action = None
    for i in range(0, len(samples) - N + 1, N):
        action = s.feed(AudioFrame(t0 + i * 1000 // SAMPLE_RATE, samples[i:i + N])) or action
        if s.state == s.DONE:
            break
    return action


# ------------------------------------------------------------------ VAD

def test_vad_separates_voice_from_cabin_noise():
    v = EnergyVad()
    for i in range(50):
        assert not v.classify(AudioFrame(i * 20, noise(20))).voiced
    assert v.classify(AudioFrame(1000, voice(20))).voiced


def test_vad_flags_clipping_and_missing_frames_invalid():
    v = EnergyVad()
    assert not v.classify(AudioFrame(0, np.ones(N, np.float32))).valid
    assert not v.classify(AudioFrame(0, None)).valid
    assert not v.classify(AudioFrame(0, np.full(N, np.nan, np.float32))).valid


def test_short_digital_zero_is_tolerated_long_is_a_fault():
    v = EnergyVad()
    z = np.zeros(N, np.float32)
    assert v.classify(AudioFrame(0, z)).valid
    results = [v.classify(AudioFrame(i * 20, z)).valid for i in range(1, 30)]
    assert results[-1] is False


# ------------------------------------------------------------------ session

def test_answer_after_prompt_is_responded():
    s = listening_session()
    feed_all(s, cat(noise(ECHO_GUARD_MS + 500), voice(600)), 0)
    assert s.result.state == "responded" and s.result.attempts == 1
    assert s.result.speech_ms >= MIN_SPEECH_MS


def test_short_click_is_not_an_answer():
    s = listening_session()
    feed_all(s, cat(noise(ECHO_GUARD_MS + 500), voice(100), noise(1000)), 0)
    assert s.state == s.LISTENING


def test_audio_during_echo_guard_is_ignored():
    s = listening_session()
    feed_all(s, voice(ECHO_GUARD_MS - FRAME_MS), 0)
    assert s.state == s.LISTENING


def test_silence_reprompts_then_no_response():
    s = listening_session()
    action = feed_all(s, noise(ECHO_GUARD_MS + LISTEN_WINDOW_MS + 40), 0)
    assert action == "play_prompt" and s.state == s.PROMPTING and s.attempts == 2
    t = ECHO_GUARD_MS + LISTEN_WINDOW_MS + 1000
    s.prompt_finished(t)
    feed_all(s, noise(ECHO_GUARD_MS + LISTEN_WINDOW_MS + 40), t)
    assert s.result.state == "no_response"
    assert s.result.attempts == MAX_ATTEMPTS
    assert s.result.at_ms == t + ECHO_GUARD_MS + LISTEN_WINDOW_MS


def test_answer_on_second_attempt():
    s = listening_session()
    feed_all(s, noise(ECHO_GUARD_MS + LISTEN_WINDOW_MS + 40), 0)
    t = 8000
    s.prompt_finished(t)
    feed_all(s, cat(noise(ECHO_GUARD_MS + 200), voice(500)), t)
    assert s.result.state == "responded" and s.result.attempts == 2


@pytest.mark.parametrize("bad, reason", [
    (np.zeros, "mic_digital_silence"),
    (lambda n, dtype=np.float32: np.ones(n, dtype), "mic_clipped"),
])
def test_microphone_fault_is_unknown_never_no_response(bad, reason):
    s = listening_session()
    feed_all(s, cat(noise(ECHO_GUARD_MS), bad(SAMPLE_RATE * 2, dtype=np.float32)), 0)
    assert s.result.state == "unknown" and s.result.reason == reason


def test_stalled_audio_stream_is_unknown():
    s = listening_session()
    feed_all(s, noise(ECHO_GUARD_MS + 200), 0)
    assert s.tick(ECHO_GUARD_MS + 200 + 500) is None
    assert s.result.state == "unknown" and s.result.reason == "audio_gap"


def test_no_audio_at_all_after_prompt_is_unknown():
    s = listening_session()
    s.tick(ECHO_GUARD_MS + 1000)
    assert s.result.state == "unknown"


def test_prompt_playback_failure_is_unknown():
    s = VoicePromptSession()
    s.start(0)
    s.prompt_failed(100)
    assert s.result.state == "unknown" and s.result.reason == "prompt_playback_failed"


def test_start_twice_is_an_error():
    s = listening_session()
    with pytest.raises(RuntimeError):
        s.start(10)


# ------------------------------------------------------------------ policy mapping

@pytest.mark.parametrize("state, valid", [("responded", True), ("no_response", True), ("unknown", False)])
def test_maps_to_driver_response(state, valid):
    d = to_driver_response(VoiceResult(state, 12_000, "x", 1))
    assert (d.state, d.source_id, d.at_ms, d.valid) == (state, "hmi_voice", 12_000, valid)
    assert d.trusted(12_000 + MAX_EVIDENCE_AGE_MS) is valid
    assert not d.trusted(12_000 + MAX_EVIDENCE_AGE_MS + 1)


def test_voice_source_is_distinct_from_policy_corroboration_sources():
    d = to_driver_response(VoiceResult("no_response", 0, "x", 2))
    assert d.source_id not in {"vehicle_steering", "camera", "ecg"}


# ------------------------------------------------------------------ offline replay

def test_offline_replay_end_to_end():
    rec = cat(noise(1000), noise(2500), noise(ECHO_GUARD_MS + 400), voice(700), noise(500))
    r = run_offline(rec, prompt_at_ms=1000, prompt_ms=2500)
    assert r.state == "responded"


def test_offline_prompt_audio_is_not_mistaken_for_answer():
    # loud TTS-like audio while the prompt plays, then silence
    rec = cat(noise(1000), voice(2500, amp=0.4), noise(15_000))
    r = run_offline(rec, prompt_at_ms=1000, prompt_ms=2500)
    assert r.state == "no_response"


def test_offline_recording_too_short_is_unknown():
    r = run_offline(cat(noise(1000), noise(3000)), prompt_at_ms=1000, prompt_ms=2500)
    assert r.state == "unknown" and r.reason == "recording_ended"


# ------------------------------------------------------------------ detection robustness
from voice_hmi import ONSET_QUIET_MS, band_dbfs  # noqa: E402


def tone(ms, freq, amp):
    t = np.arange(SAMPLE_RATE * ms // 1000) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32) + noise(ms)


def test_band_level_ignores_rumble_and_dc_offset():
    assert band_dbfs(tone(20, 80, 0.5)) < -40           # engine / fan rumble below the band
    v = voice(20)
    assert abs(band_dbfs(v + 0.3) - band_dbfs(v)) < 0.5  # DC offset does not change the level


def test_loud_low_frequency_hum_is_not_an_answer():
    s = listening_session()
    feed_all(s, cat(noise(ECHO_GUARD_MS + 300), tone(LISTEN_WINDOW_MS, 90, 0.5)), 0)
    assert s.state == s.PROMPTING and s.attempts == 2   # no answer -> re-prompt


def test_sound_already_running_at_listen_start_is_not_an_answer():
    # e.g. music that was playing during the prompt: no quiet gap -> not counted
    s = listening_session()
    feed_all(s, cat(voice(ECHO_GUARD_MS), voice(LISTEN_WINDOW_MS)), 0)
    assert s.state == s.PROMPTING and s.attempts == 2


def test_answer_after_running_sound_stops_still_counts():
    s = listening_session()
    feed_all(s, cat(voice(ECHO_GUARD_MS + 600), noise(ONSET_QUIET_MS + 100), voice(400)), 0)
    assert s.result.state == "responded"


def test_short_yes_is_an_answer():
    s = listening_session()
    feed_all(s, cat(noise(ECHO_GUARD_MS + 500), voice(MIN_SPEECH_MS + 20), noise(800)), 0)
    assert s.result.state == "responded"


def test_shouted_clipped_answer_is_responded_not_a_mic_fault():
    shout = np.clip(voice(600, amp=3.0), -1, 1)
    s = listening_session()
    feed_all(s, cat(noise(ECHO_GUARD_MS + 500), shout), 0)
    assert s.result.state == "responded"


def test_microphone_stuck_at_full_scale_is_still_a_fault():
    v = EnergyVad()
    assert not v.classify(AudioFrame(0, -np.ones(N, np.float32))).valid
