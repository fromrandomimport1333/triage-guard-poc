"""Synthetic unit tests for the Phase 2 TRIAGE-GUARD Computer Vision module.

Verifies:
1. SQI & Fault Handling (dark cabin, covered lens, camera read failure -> available=False).
2. Capacity Cues (PERCLOS, head drop pitch, shoulder slump, onset_ms tracking).
3. Seizure-Like Motor Expert (2-7 Hz rhythmic burst detection, normal driving rejection,
   buffer reset on tracking loss).
4. Signal Adapter (single source_id='camera', separation of capacity vs. medical output).

Run with:
    python -m pytest tests/test_vision.py -v
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.vision.sqi import evaluate_frame_quality
from src.vision.capacity_cues import (
    CameraCapacityMonitor,
    CapacityFrameInput,
    HeadPoseMonitor,
    PERCLOSMonitor,
    SlumpMonitor,
)
from src.vision.motor_expert import RhythmicMotionMonitor
from src.vision.camera_adapter import build_camera_outputs
from experimental.camera_frontend.camera_features import Measurement


# --------------------------------------------------------------------------
# 1. SQI & Fault Tests (Invariant I02 / Hazard H09)
# --------------------------------------------------------------------------

def test_dark_cabin_is_unavailable_not_normal():
    dark_frame = np.full((240, 320, 3), 5, dtype=np.uint8)
    fq = evaluate_frame_quality(dark_frame, camera_ok=True)
    assert fq.available is False
    assert fq.sqi == 0.0
    assert fq.reason == "dark_cabin_or_covered"


def test_covered_lens_flat_frame_is_unavailable():
    flat_gray = np.full((240, 320, 3), 120, dtype=np.uint8)
    fq = evaluate_frame_quality(flat_gray, camera_ok=True)
    assert fq.available is False
    assert fq.sqi == 0.0
    assert fq.reason == "covered_lens_or_blur"


def test_camera_read_failure_is_unavailable():
    fq = evaluate_frame_quality(None, camera_ok=False)
    assert fq.available is False
    assert fq.sqi == 0.0


def _structured_frame(h=240, w=320):
    """Well-lit frame with real image structure (16 px checker blocks)."""
    yy, xx = np.indices((h, w))
    base = np.where(((yy // 16) + (xx // 16)) % 2 == 0, 80, 180).astype(np.uint8)
    return np.stack([base, base, base], axis=2)


def test_structured_well_lit_frame_is_valid():
    fq = evaluate_frame_quality(_structured_frame(), camera_ok=True)
    assert fq.available is True
    assert fq.sqi >= 0.75


def test_noisy_covered_lens_is_unavailable_not_valid():
    # Covered lens with amplified sensor noise: pixel noise must not pass as structure.
    rng = np.random.default_rng(7)
    noisy = np.clip(rng.normal(60.0, 3.0, size=(240, 320, 3)), 0, 255).astype(np.uint8)
    fq = evaluate_frame_quality(noisy, camera_ok=True)
    assert fq.available is False
    assert fq.sqi == 0.0
    assert fq.reason == "covered_lens_or_blur"


# --------------------------------------------------------------------------
# 2. Capacity Cue Tests
# --------------------------------------------------------------------------

def test_perclos_triggers_on_sustained_closed_eyes():
    mon = PERCLOSMonitor(ear_threshold=0.25, window_seconds=5.0, perclos_threshold=0.80, min_samples=10)
    for i in range(20):
        t = i * 0.1
        state = mon.update(Measurement(0.18, True), t)
    assert state == PERCLOSMonitor.HIGH_PERCLOS
    assert mon.perclos.valid and mon.perclos.value >= 0.80


def test_perclos_abandons_window_after_gap():
    mon = PERCLOSMonitor(ear_threshold=0.25, window_seconds=5.0, perclos_threshold=0.80, min_samples=10)
    for i in range(20):
        mon.update(Measurement(0.18, True), i * 0.1)
    assert mon.state == PERCLOSMonitor.HIGH_PERCLOS
    # 0.5 s of invalid frames (> 0.3 s gap rule): the old window must be abandoned
    state = mon.update(Measurement.invalid("no_face"), 2.4)
    assert state == PERCLOSMonitor.UNKNOWN
    state = mon.update(Measurement(0.18, True), 2.5)
    assert state == PERCLOSMonitor.UNKNOWN  # starts again from one sample


def test_perclos_short_invalid_gap_only_pauses():
    mon = PERCLOSMonitor(ear_threshold=0.25, window_seconds=5.0, perclos_threshold=0.80, min_samples=10)
    for i in range(20):
        mon.update(Measurement(0.18, True), i * 0.1)
    mon.update(Measurement.invalid("blink_glitch"), 2.0)  # 0.1 s after last valid
    assert mon.update(Measurement(0.18, True), 2.1) == PERCLOSMonitor.HIGH_PERCLOS


def _project_pitch(theta_deg, w=640, h=480):
    from src.vision.capacity_cues import CANONICAL_3D_FACE_POINTS as M
    a = math.radians(theta_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    r = rx @ np.diag([1.0, -1.0, -1.0])
    cam = (r @ M.T).T + np.array([0.0, 0.0, 600.0])
    k = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]])
    px = (k @ cam.T).T
    return [tuple(p) for p in (px[:, :2] / cam[:, 2:3])], w, h


def test_head_pitch_pnp_recovers_pitch_and_sign():
    pytest.importorskip("cv2")
    from src.vision.capacity_cues import compute_head_pitch_pnp
    pts0, w, h = _project_pitch(0.0)
    pts30, _, _ = _project_pitch(30.0)
    p0 = compute_head_pitch_pnp(pts0, w, h)
    p30 = compute_head_pitch_pnp(pts30, w, h)
    assert p0.valid and p30.valid
    assert (p30.value - p0.value) == pytest.approx(30.0, abs=1.0)  # positive = downward


def test_head_pitch_pnp_invalid_inputs_are_invalid():
    pytest.importorskip("cv2")
    from src.vision.capacity_cues import compute_head_pitch_pnp
    assert compute_head_pitch_pnp(None, 640, 480).valid is False
    bad, w, h = _project_pitch(0.0)
    bad[0] = (float("nan"), 0.0)
    assert compute_head_pitch_pnp(bad, w, h).valid is False


def test_head_drop_calibrates_and_triggers():
    mon = HeadPoseMonitor(pitch_delta_deg=22.0, persist_seconds=1.0, calibration_seconds=1.0)
    # 1.2 s of upright driving around 0 deg
    for i in range(13):
        assert mon.update(Measurement(0.0, True), i * 0.1) == HeadPoseMonitor.UPRIGHT
    # Head drops to +30 deg for 1.2 s
    for i in range(13, 26):
        state = mon.update(Measurement(30.0, True), i * 0.1)
    assert state == HeadPoseMonitor.HEAD_DROP


def test_slump_monitor_detects_shoulder_drop():
    mon = SlumpMonitor(drop_ratio_threshold=0.35, persist_seconds=1.0)
    # Initial upright shoulders: width = 200 px, y = 300
    assert mon.update((200.0, 300.0), (400.0, 300.0), 0.0) == SlumpMonitor.UPRIGHT
    # Shoulders drop by 90 px (0.45 > 0.35) for 1.2 s
    for i in range(1, 14):
        state = mon.update((200.0, 390.0), (400.0, 390.0), i * 0.1)
    assert state == SlumpMonitor.SLUMPED


# --------------------------------------------------------------------------
# 3. Seizure-Like Motor Expert Tests (2-7 Hz FFT)
# --------------------------------------------------------------------------

def test_motor_expert_detects_4hz_bilateral_oscillation():
    mon = RhythmicMotionMonitor(window_seconds=5.0, alarm_threshold=0.70)
    fps = 30.0
    out = None
    for i in range(int(4.0 * fps)):
        t = i / fps
        # 4 Hz rhythmic oscillation in both nose and shoulders
        osc = 12.0 * math.sin(2.0 * math.pi * 4.0 * t)
        nose = (320.0 + osc, 200.0 + osc)
        l_sh = (220.0, 350.0 + osc)
        r_sh = (420.0, 350.0 + osc)
        out = mon.update(nose, l_sh, r_sh, scale=100.0, t=t)

    assert out is not None
    assert out.valid is True
    assert out.alarm is True
    assert out.z_s >= 0.70
    assert 3.5 <= out.dominant_freq_hz <= 4.5
    assert out.onset_ms is not None


def test_jerk_count_is_one_per_cycle():
    mon = RhythmicMotionMonitor(window_seconds=6.0, alarm_threshold=0.70)
    fps = 30.0
    out = None
    for i in range(int(8.0 * fps)):
        t = i / fps
        osc = 12.0 * math.sin(2.0 * math.pi * 4.0 * t)
        out = mon.update((320.0 + osc, 200.0 + osc), (220.0, 350.0 + osc), (420.0, 350.0 + osc), scale=100.0, t=t)
    # 4 Hz over a 6 s window = about 24 cycles, not about 48
    assert 21 <= out.jerk_count <= 27


def test_motor_expert_rejects_slow_normal_head_turn():
    mon = RhythmicMotionMonitor(window_seconds=5.0, alarm_threshold=0.70)
    fps = 30.0
    out = None
    for i in range(int(4.0 * fps)):
        t = i / fps
        # 0.4 Hz slow head turn (outside 2-7 Hz convulsive band)
        slow = 20.0 * math.sin(2.0 * math.pi * 0.4 * t)
        out = mon.update((320.0 + slow, 200.0), (220.0, 350.0), (420.0, 350.0), scale=100.0, t=t)

    assert out is not None
    assert out.valid is True
    assert out.alarm is False


def test_motor_expert_clears_buffer_on_tracking_loss():
    mon = RhythmicMotionMonitor()
    mon.update((320.0, 200.0), (220.0, 350.0), (420.0, 350.0), scale=100.0, t=0.0)
    lost = mon.update(None, None, None, scale=None, t=0.1)
    assert lost.valid is False
    assert lost.alarm is False
    assert lost.reason == "tracking_lost"


# --------------------------------------------------------------------------
# 4. Adapter Contract Tests
# --------------------------------------------------------------------------

def test_adapter_emits_single_camera_source_and_handles_faults():
    cap_mon = CameraCapacityMonitor()
    mot_mon = RhythmicMotionMonitor()

    fq_bad = evaluate_frame_quality(None, camera_ok=False)
    cap_out = cap_mon.update(CapacityFrameInput(camera_ok=False), 1.0)
    mot_out = mot_mon.update(None, None, None, None, 1.0)

    vision_out = build_camera_outputs(fq_bad, cap_out, mot_out, at_ms=1000)
    assert vision_out.capacity_signal.source_id == "camera"
    assert vision_out.capacity_signal.available is False
    assert vision_out.capacity_signal.quality == 0.0
    assert vision_out.medical_observation.available is False

def _upright_capacity_frames(cap_mon, seconds, face_present):
    out = None
    for i in range(int(seconds * 10) + 1):
        out = cap_mon.update(
            CapacityFrameInput(camera_ok=True, face_present=face_present,
                               left_shoulder=(200.0, 300.0), right_shoulder=(400.0, 300.0)),
            i * 0.1,
        )
    return out


def test_face_absence_keeps_frame_quality_and_is_a_capacity_cue():
    cap_mon = CameraCapacityMonitor()
    mot_mon = RhythmicMotionMonitor()
    fq = evaluate_frame_quality(_structured_frame(), camera_ok=True)
    cap_out = _upright_capacity_frames(cap_mon, 2.0, face_present=False)
    mot_out = mot_mon.update(None, None, None, None, 2.0)
    out = build_camera_outputs(fq, cap_out, mot_out, at_ms=2000)
    assert "FACE_ABSENT" in out.active_cues
    assert out.capacity_signal.available is True
    assert out.capacity_signal.value >= 0.80
    assert out.capacity_signal.quality >= 0.75  # not lowered by the missing face


def test_camera_fault_never_advances_timers_or_emits_incapacity():
    cap_mon = CameraCapacityMonitor()
    _upright_capacity_frames(cap_mon, 1.0, face_present=False)
    out = cap_mon.update(CapacityFrameInput(camera_ok=False), 1.1)
    assert out.u_cam == 0.0
    assert out.active_cues == ()
    assert out.onset_ms is None


def test_adapter_normal_path_is_single_camera_source_and_separates_medical_output():
    cap_mon = CameraCapacityMonitor()
    mot_mon = RhythmicMotionMonitor()
    fq = evaluate_frame_quality(_structured_frame(), camera_ok=True)
    cap_out = _upright_capacity_frames(cap_mon, 0.5, face_present=True)
    mot_out = mot_mon.update((320.0, 200.0), (220.0, 350.0), (420.0, 350.0), 100.0, 0.5)
    out = build_camera_outputs(fq, cap_out, mot_out, at_ms=500)
    assert out.capacity_signal.source_id == "camera"
    assert out.medical_observation.source_id == "camera"
    assert out.capacity_signal.available is True
    assert out.capacity_signal.value == 0.0
    assert out.capacity_signal.quality == fq.sqi
    assert not hasattr(out.capacity_signal, "z_s")


# --------------------------------------------------------------------------
# 5. Contract with the real gate (src/triage_guard_cr01.py)
# --------------------------------------------------------------------------

def test_camera_signals_are_the_shared_signal_type():
    from src.triage_guard_cr01 import Signal as SharedSignal
    fq = evaluate_frame_quality(_structured_frame(), camera_ok=True)
    cap_mon, mot_mon = CameraCapacityMonitor(), RhythmicMotionMonitor()
    cap_out = _upright_capacity_frames(cap_mon, 0.5, face_present=True)
    mot_out = mot_mon.update(None, None, None, None, 0.5)
    out = build_camera_outputs(fq, cap_out, mot_out, at_ms=500)
    assert type(out.capacity_signal) is SharedSignal
    assert out.medical_observation.available is False  # warming up / tracking lost -> never normal


def _gate_observation(cam_capacity, now_ms):
    from src.triage_guard_cr01 import CR01Observation, DriverResponse, Signal as S
    cam_motor = S("camera", 0.0, 0.0, now_ms, available=False)  # medical branch not under test here
    return CR01Observation(
        case_id="vision_contract", time_ms=now_ms, truth_medical="unknown", truth_incapacity=True,
        camera_motor_score=cam_motor,
        ecg_rhythm_score=S("ecg", 0.0, 0.0, now_ms, available=False),
        capacity_evidence=cam_capacity,
        hmi=DriverResponse("no_response", "hmi_voice", now_ms),
        corroboration=S("vehicle_steering", 0.9, 0.9, now_ms),
        oem_capability=True, oem_within_odd=True, oem_controller_healthy=True,
    )


def test_absent_driver_cue_is_trusted_by_the_real_gate():
    from src.triage_guard_cr01 import capacity_state
    fq = evaluate_frame_quality(_structured_frame(), camera_ok=True)
    cap_mon, mot_mon = CameraCapacityMonitor(), RhythmicMotionMonitor()
    cap_out = _upright_capacity_frames(cap_mon, 2.0, face_present=False)
    out = build_camera_outputs(fq, cap_out, mot_mon.update(None, None, None, None, 2.0), at_ms=2000)
    assert "FACE_ABSENT" in out.active_cues
    obs = _gate_observation(out.capacity_signal, now_ms=2000)
    assert capacity_state(obs) == "corroborated_unresponsive"


def test_unavailable_camera_cannot_corroborate_in_the_real_gate():
    from src.triage_guard_cr01 import capacity_state
    fq = evaluate_frame_quality(np.full((240, 320, 3), 5, dtype=np.uint8), camera_ok=True)
    cap_mon, mot_mon = CameraCapacityMonitor(), RhythmicMotionMonitor()
    cap_out = cap_mon.update(CapacityFrameInput(camera_ok=False), 2.0)
    out = build_camera_outputs(fq, cap_out, mot_mon.update(None, None, None, None, 2.0), at_ms=2000)
    obs = _gate_observation(out.capacity_signal, now_ms=2000)
    assert capacity_state(obs) == "uncertain"
