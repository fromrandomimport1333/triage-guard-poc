"""TRIAGE-GUARD Computer Vision module (Phase 2: MediaPipe Face + Pose).

This package implements the in-cabin camera perception layer (L0-L2):
- Frame-level Signal Quality Index (SQI) and hardware/lighting fault detection.
- Capacity cues (EAR/PERCLOS eye closure, 3D head-drop pitch, shoulder slump,
  and face absence) to corroborate an unanswered voice HMI prompt.
- Seizure-like motor expert (2-7 Hz FFT rhythmicity, bilateral synchrony,
  jerk count, and onset timestamp) for medical hypothesis & EMS content only.
- Integration adapter emitting ``Signal('camera', ...)`` for ``triage_guard_cr01.py``.

Raw video frames never leave this package.
"""

from .sqi import FrameQuality, evaluate_frame_quality
from .capacity_cues import (
    CapacityCueOutput,
    CameraCapacityMonitor,
    HeadPoseMonitor,
    SlumpMonitor,
    PERCLOSMonitor,
    compute_head_pitch_pnp,
)
from .motor_expert import MotorExpertOutput, RhythmicMotionMonitor
from .camera_adapter import (
    CameraMedicalObservation,
    CameraVisionOutput,
    Signal,
    build_camera_outputs,
)

__all__ = [
    "FrameQuality",
    "evaluate_frame_quality",
    "CapacityCueOutput",
    "CameraCapacityMonitor",
    "HeadPoseMonitor",
    "SlumpMonitor",
    "PERCLOSMonitor",
    "compute_head_pitch_pnp",
    "MotorExpertOutput",
    "RhythmicMotionMonitor",
    "CameraMedicalObservation",
    "CameraVisionOutput",
    "Signal",
    "build_camera_outputs",
]