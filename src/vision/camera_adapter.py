"""Integration adapter mapping vision outputs to TRIAGE-GUARD shared types.

Conforms to ``TRIAGE-GUARD-Team-Plan.md`` rules:
1. Imports ``Signal`` directly from ``src/triage_guard_cr01.py`` (no fallback).
2. Uses a single ``source_id='camera'`` for capacity evidence so the camera can
   never double-count as two independent sources in Eq. (2).
3. Separates ``CameraMedicalObservation`` (seizure-like motor score z_s) from
   the capacity ``Signal`` so the medical label never enters the actuation gate.
4. Enforces Invariant I02: any camera fault or dark/covered frame emits
   ``available=False, quality=0.0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .capacity_cues import CapacityCueOutput
from .motor_expert import MotorExpertOutput
from .sqi import FrameQuality

# The shared Signal type lives in src/triage_guard_cr01.py (Team Plan, "Rules
# for every module"). It is imported through the package (that file itself uses
# a relative import), and there is deliberately no local look-alike fallback.
from ..triage_guard_cr01 import Signal


@dataclass(frozen=True)
class CameraMedicalObservation:
    """Medical motor expert output for the multi-etiology rule M_t (Eq. 1).

    This struct is consumed by the medical hypothesis branch only (warnings and
    EMS payload). It never enters the safety supervisor gate G_t.
    """
    source_id: str                 # 'camera'
    z_s: float                     # Motor score in [0.0, 1.0]
    alarm_s: bool                  # True when z_s >= tau_s (0.70)
    onset_ms: Optional[int]        # t_m: monotonic ms timestamp of motor onset
    jerk_count: int
    dominant_freq_hz: float
    quality: float                 # SQI in [0.0, 1.0] (medical floor q_min = 0.55)
    at_ms: int
    available: bool


@dataclass(frozen=True)
class CameraVisionOutput:
    """Combined structured output emitted by the camera module on every frame."""
    capacity_signal: Signal
    medical_observation: CameraMedicalObservation
    active_cues: Tuple[str, ...]
    capacity_onset_ms: Optional[int]
    sqi_reason: str


def build_camera_outputs(
    frame_quality: FrameQuality,
    capacity: CapacityCueOutput,
    motor: MotorExpertOutput,
    at_ms: int,
) -> CameraVisionOutput:
    """Build the standardized ``Signal`` and ``CameraMedicalObservation`` outputs."""
    if not frame_quality.available:
        cap_sig = Signal(
            source_id="camera",
            value=0.0,
            quality=0.0,
            at_ms=at_ms,
            available=False,
        )
        med_obs = CameraMedicalObservation(
            source_id="camera",
            z_s=0.0,
            alarm_s=False,
            onset_ms=None,
            jerk_count=0,
            dominant_freq_hz=0.0,
            quality=0.0,
            at_ms=at_ms,
            available=False,
        )
        return CameraVisionOutput(
            capacity_signal=cap_sig,
            medical_observation=med_obs,
            active_cues=(),
            capacity_onset_ms=None,
            sqi_reason=frame_quality.reason,
        )

    cap_sig = Signal(
        source_id="camera",
        value=round(capacity.u_cam, 4),
        quality=frame_quality.sqi,
        at_ms=at_ms,
        available=True,
    )

    med_obs = CameraMedicalObservation(
        source_id="camera",
        z_s=motor.z_s if motor.valid else 0.0,
        alarm_s=motor.alarm if motor.valid else False,
        onset_ms=motor.onset_ms if motor.valid else None,
        jerk_count=motor.jerk_count,
        dominant_freq_hz=motor.dominant_freq_hz,
        quality=frame_quality.sqi if motor.valid else 0.0,
        at_ms=at_ms,
        available=motor.valid,
    )

    return CameraVisionOutput(
        capacity_signal=cap_sig,
        medical_observation=med_obs,
        active_cues=capacity.active_cues,
        capacity_onset_ms=capacity.onset_ms,
        sqi_reason=frame_quality.reason,
    )