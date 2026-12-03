"""Driver capacity cues: eye closure (EAR + PERCLOS), head drop, slump, face absence.

These cues corroborate an unanswered voice HMI prompt (Eq. 2 in the paper).
They reuse the validated ``Measurement``, ``averaged_ear``, ``EyeClosureMonitor``,
and ``FaceAbsenceMonitor`` logic from ``experimental/camera_frontend/camera_features.py``
when available, and add:
- ``PERCLOSMonitor`` (rolling percentage of eye closure over a 5 s window).
- ``HeadPoseMonitor`` (3D head-drop pitch via ``cv2.solvePnP``).
- ``SlumpMonitor`` (upper-body shoulder drop & torso lean via Pose landmarks).
- Explicit ``onset_ms`` tracking for latency experiments.

No OpenCV capture loop or MediaPipe import lives here, so every rule is
deterministically unit-testable with synthetic landmark sequences.
"""
from __future__ import annotations

import math
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Sequence, Tuple

import numpy as np
MP_PNP_INDICES = (1, 152, 33, 263, 57, 287)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

# Reuse validated Phase 1 geometry and timers from experimental/camera_frontend/
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CAM_FRONTEND_DIR = os.path.join(_REPO_ROOT, "experimental", "camera_frontend")
if _CAM_FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _CAM_FRONTEND_DIR)

from camera_features import (  # noqa: E402
    EAR_THRESHOLD,
    EYE_CLOSED_SECONDS,
    EYE_GAP_TOLERANCE_SECONDS,
    FACE_LOST_SECONDS,
    EyeClosureMonitor,
    FaceAbsenceMonitor,
    Measurement,
    Point,
    averaged_ear,
)

# Phase 2 capacity cue thresholds (engineering placeholders pending calibration)
PERCLOS_WINDOW_SECONDS = 5.0
PERCLOS_THRESHOLD = 0.80           # 80% closed frames over 5 s window
PERCLOS_MIN_SAMPLES = 15           # Minimum valid frames before PERCLOS can fire

HEAD_DROP_PITCH_DELTA_DEG = 22.0   # Downward pitch > 22 deg from upright baseline
HEAD_DROP_SECONDS = 1.0
BASELINE_CALIBRATION_SECONDS = 1.5

SLUMP_DROP_RATIO = 0.35            # Vertical shoulder drop > 35% of initial shoulder width
SLUMP_LEAN_DEG = 20.0              # Lateral shoulder tilt > 20 deg
SLUMP_SECONDS = 1.0

# Canonical 3D generic face model points (mm) for cv2.solvePnP
# Order: Nose tip, Chin, Left eye outer, Right eye outer, Left mouth, Right mouth
CANONICAL_3D_FACE_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye outer corner
        (43.3, 32.7, -26.0),      # Right eye outer corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1),     # Right mouth corner
    ],
    dtype=np.float64,
)


def compute_head_pitch_pnp(
    image_points_6: Optional[Sequence[Point]],
    frame_width: int,
    frame_height: int,
) -> Measurement:
    """Estimate head pitch angle (degrees) via ``cv2.solvePnP``.

    Positive pitch indicates downward head tilt (head drop).
    Returns an invalid ``Measurement`` if OpenCV is missing, points are invalid,
    or ``solvePnP`` fails to converge.
    """
    if cv2 is None:
        return Measurement.invalid("opencv_unavailable")
    if image_points_6 is None or len(image_points_6) != 6:
        return Measurement.invalid("missing_pnp_points")
    if frame_width <= 0 or frame_height <= 0:
        return Measurement.invalid("invalid_frame_dims")

    pts_2d = np.array(image_points_6, dtype=np.float64)
    if not np.all(np.isfinite(pts_2d)):
        return Measurement.invalid("non_finite_pnp_points")

    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        CANONICAL_3D_FACE_POINTS,
        pts_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or not np.all(np.isfinite(rvec)):
        return Measurement.invalid("pnp_failed")

    rmat, _ = cv2.Rodrigues(rvec)
    # Extract pitch (X-axis rotation) from rotation matrix
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    if sy > 1e-6:
        pitch_rad = math.atan2(rmat[2, 1], rmat[2, 2])
    else:
        pitch_rad = math.atan2(-rmat[1, 2], rmat[1, 1])

    pitch_deg = math.degrees(pitch_rad)
    # Normalize to [-180, 180] and map downward nod to positive degrees
    if pitch_deg > 90.0:
        pitch_deg -= 180.0
    elif pitch_deg < -90.0:
        pitch_deg += 180.0
    return Measurement(float(pitch_deg), True)


class PERCLOSMonitor:
    """Rolling Percentage of Eye Closure (PERCLOS) over a sliding time window.

    Follows the Phase 1 gap rule: invalid frames pause the measurement, and a
    gap in valid eye measurements longer than ``gap_tolerance`` abandons the
    window (state ``UNKNOWN``), so old samples can never be carried across a
    sensing outage.
    """

    NORMAL, HIGH_PERCLOS, UNKNOWN = "NORMAL", "HIGH_PERCLOS", "UNKNOWN"

    def __init__(
        self,
        ear_threshold: float = EAR_THRESHOLD,
        window_seconds: float = PERCLOS_WINDOW_SECONDS,
        perclos_threshold: float = PERCLOS_THRESHOLD,
        min_samples: int = PERCLOS_MIN_SAMPLES,
        gap_tolerance: float = EYE_GAP_TOLERANCE_SECONDS,
    ) -> None:
        self.gap_tolerance = gap_tolerance
        self.ear_threshold = ear_threshold
        self.window_seconds = window_seconds
        self.perclos_threshold = perclos_threshold
        self.min_samples = min_samples
        self.reset()

    def reset(self) -> None:
        self._samples: Deque[Tuple[float, bool]] = deque()
        self._last_valid_t: Optional[float] = None
        self.perclos = Measurement.invalid("insufficient_samples")
        self.state = self.UNKNOWN

    def update(self, ear: Measurement, t: float) -> str:
        # Gap rule: too long without a valid eye measurement abandons the window
        if self._last_valid_t is not None and (t - self._last_valid_t) > self.gap_tolerance:
            self._samples.clear()
            self._last_valid_t = None

        # Prune samples outside the rolling window
        cutoff = t - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

        if ear.valid and ear.value is not None:
            self._samples.append((t, ear.value < self.ear_threshold))
            self._last_valid_t = t

        if len(self._samples) < self.min_samples:
            self.perclos = Measurement.invalid("insufficient_samples")
            self.state = self.UNKNOWN
            return self.state

        closed_count = sum(1 for _, is_closed in self._samples if is_closed)
        ratio = closed_count / len(self._samples)
        self.perclos = Measurement(ratio, True)
        self.state = self.HIGH_PERCLOS if ratio >= self.perclos_threshold else self.NORMAL
        return self.state


class HeadPoseMonitor:
    """Tracks downward head drop relative to an upright baseline pitch."""

    UPRIGHT, TILTING, HEAD_DROP, UNKNOWN = "UPRIGHT", "TILTING", "HEAD_DROP", "UNKNOWN"

    def __init__(
        self,
        pitch_delta_deg: float = HEAD_DROP_PITCH_DELTA_DEG,
        persist_seconds: float = HEAD_DROP_SECONDS,
        calibration_seconds: float = BASELINE_CALIBRATION_SECONDS,
    ) -> None:
        self.pitch_delta_deg = pitch_delta_deg
        self.persist_seconds = persist_seconds
        self.calibration_seconds = calibration_seconds
        self.reset_reference()

    def reset_reference(self) -> None:
        self._calib_samples: list[float] = []
        self._calib_start: Optional[float] = None
        self.baseline_pitch: Optional[float] = None
        self._drop_since: Optional[float] = None
        self.delta_pitch = Measurement.invalid("uncalibrated")
        self.state = self.UNKNOWN

    def update(self, pitch: Measurement, t: float) -> str:
        if not pitch.valid or pitch.value is None:
            self.delta_pitch = Measurement.invalid(pitch.reason or "invalid_pitch")
            self.state = self.UNKNOWN
            return self.state

        # Calibrate upright baseline over the initial valid frames
        if self.baseline_pitch is None:
            if self._calib_start is None:
                self._calib_start = t
            self._calib_samples.append(pitch.value)
            if t - self._calib_start >= self.calibration_seconds or len(self._calib_samples) >= 30:
                self.baseline_pitch = float(np.median(self._calib_samples))
            else:
                self.delta_pitch = Measurement(0.0, True)
                self.state = self.UPRIGHT
                return self.state

        delta = pitch.value - self.baseline_pitch
        self.delta_pitch = Measurement(delta, True)

        if delta > self.pitch_delta_deg:
            if self._drop_since is None:
                self._drop_since = t
            if t - self._drop_since >= self.persist_seconds:
                self.state = self.HEAD_DROP
            else:
                self.state = self.TILTING
        else:
            self._drop_since = None
            self.state = self.UPRIGHT
        return self.state


class SlumpMonitor:
    """Tracks upper-body slump using MediaPipe Pose shoulder landmarks (11, 12)."""

    UPRIGHT, SLUMPING, SLUMPED, UNKNOWN = "UPRIGHT", "SLUMPING", "SLUMPED", "UNKNOWN"

    def __init__(
        self,
        drop_ratio_threshold: float = SLUMP_DROP_RATIO,
        lean_deg_threshold: float = SLUMP_LEAN_DEG,
        persist_seconds: float = SLUMP_SECONDS,
    ) -> None:
        self.drop_ratio_threshold = drop_ratio_threshold
        self.lean_deg_threshold = lean_deg_threshold
        self.persist_seconds = persist_seconds
        self.reset_reference()

    def reset_reference(self) -> None:
        self._ref_mid_y: Optional[float] = None
        self._ref_width: Optional[float] = None
        self._slump_since: Optional[float] = None
        self.drop_ratio = Measurement.invalid("no_pose")
        self.lean_deg = Measurement.invalid("no_pose")
        self.state = self.UNKNOWN

    def update(
        self,
        left_shoulder: Optional[Point],
        right_shoulder: Optional[Point],
        t: float,
    ) -> str:
        if left_shoulder is None or right_shoulder is None:
            self.drop_ratio = Measurement.invalid("missing_shoulders")
            self.lean_deg = Measurement.invalid("missing_shoulders")
            self.state = self.UNKNOWN
            return self.state

        lx, ly = left_shoulder
        rx, ry = right_shoulder
        if not all(math.isfinite(v) for v in (lx, ly, rx, ry)):
            self.drop_ratio = Measurement.invalid("non_finite_shoulders")
            self.lean_deg = Measurement.invalid("non_finite_shoulders")
            self.state = self.UNKNOWN
            return self.state

        width = math.hypot(lx - rx, ly - ry)
        if width <= 1e-3:
            self.drop_ratio = Measurement.invalid("degenerate_shoulders")
            self.lean_deg = Measurement.invalid("degenerate_shoulders")
            self.state = self.UNKNOWN
            return self.state

        mid_y = (ly + ry) / 2.0
        if self._ref_mid_y is None or self._ref_width is None:
            self._ref_mid_y = mid_y
            self._ref_width = width

        # Positive drop_ratio means shoulders moved downward in image coordinates (y increases down)
        drop = (mid_y - self._ref_mid_y) / max(self._ref_width, 1.0)
        lean = abs(math.degrees(math.atan2(ly - ry, lx - rx)))
        # Normalize tilt angle to [0, 90] relative to horizontal
        if lean > 90.0:
            lean = 180.0 - lean

        self.drop_ratio = Measurement(drop, True)
        self.lean_deg = Measurement(lean, True)

        if drop > self.drop_ratio_threshold or lean > self.lean_deg_threshold:
            if self._slump_since is None:
                self._slump_since = t
            self.state = self.SLUMPED if (t - self._slump_since >= self.persist_seconds) else self.SLUMPING
        else:
            self._slump_since = None
            self.state = self.UPRIGHT
        return self.state


@dataclass(frozen=True)
class CapacityFrameInput:
    """Per-frame landmark measurements fed into ``CameraCapacityMonitor``."""
    camera_ok: bool = True
    face_present: bool = False
    left_eye: Optional[Sequence[Point]] = None
    right_eye: Optional[Sequence[Point]] = None
    head_pitch: Optional[Measurement] = None
    left_shoulder: Optional[Point] = None
    right_shoulder: Optional[Point] = None


@dataclass(frozen=True)
class CapacityCueOutput:
    """Aggregated capacity cues and incapacity score u_cam in [0.0, 1.0].

    ``onset_ms`` is the monotonic time at which ``u_cam`` first reached the
    threshold, i.e. when the cue was RAISED. It is not the time the real event
    began.
    """
    u_cam: float
    active_cues: Tuple[str, ...]
    onset_ms: Optional[int]
    ear: Measurement
    perclos: Measurement
    pitch_delta: Measurement
    slump_drop: Measurement
    states: Dict[str, str] = field(default_factory=dict)


class CameraCapacityMonitor:
    """Combines EAR, PERCLOS, Head Drop, Slump, and Face Absence into u_cam."""

    def __init__(
        self,
        ear_threshold: float = EAR_THRESHOLD,
        eye_closed_seconds: float = EYE_CLOSED_SECONDS,
        face_lost_seconds: float = FACE_LOST_SECONDS,
    ) -> None:
        self.eyes = EyeClosureMonitor(
            threshold=ear_threshold,
            eye_closed_seconds=eye_closed_seconds,
            gap_tolerance=EYE_GAP_TOLERANCE_SECONDS,
        )
        self.perclos = PERCLOSMonitor(ear_threshold=ear_threshold)
        self.face = FaceAbsenceMonitor(face_lost_seconds=face_lost_seconds)
        self.head = HeadPoseMonitor()
        self.slump = SlumpMonitor()
        self._incapacity_onset_ms: Optional[int] = None

    def reset(self) -> None:
        self.eyes.reset()
        self.perclos.reset()
        self.face.reset()
        self.head.reset_reference()
        self.slump.reset_reference()
        self._incapacity_onset_ms = None

    def update(self, inp: CapacityFrameInput, t: float) -> CapacityCueOutput:
        face_state = self.face.update(inp.face_present, t, camera_ok=inp.camera_ok)

        if not inp.camera_ok:
            # Camera fault: never advance timers or emit capacity incapacity
            self._incapacity_onset_ms = None
            inv = Measurement.invalid("camera_unavailable")
            return CapacityCueOutput(
                u_cam=0.0,
                active_cues=(),
                onset_ms=None,
                ear=inv,
                perclos=inv,
                pitch_delta=inv,
                slump_drop=inv,
                states={
                    "face": face_state,
                    "eyes": EyeClosureMonitor.UNKNOWN,
                    "perclos": PERCLOSMonitor.UNKNOWN,
                    "head": HeadPoseMonitor.UNKNOWN,
                    "slump": SlumpMonitor.UNKNOWN,
                },
            )

        ear = averaged_ear(inp.left_eye, inp.right_eye) if inp.face_present else Measurement.invalid("no_face")
        eye_state = self.eyes.update(ear, t)
        perclos_state = self.perclos.update(ear, t)

        pitch_meas = inp.head_pitch if (inp.face_present and inp.head_pitch is not None) else Measurement.invalid("no_face")
        head_state = self.head.update(pitch_meas, t)
        slump_state = self.slump.update(inp.left_shoulder, inp.right_shoulder, t)

        active: list[str] = []
        if eye_state == EyeClosureMonitor.PROLONGED or perclos_state == PERCLOSMonitor.HIGH_PERCLOS:
            active.append("EYE_CLOSURE")
        if head_state == HeadPoseMonitor.HEAD_DROP:
            active.append("HEAD_DROP")
        if slump_state == SlumpMonitor.SLUMPED:
            active.append("SLUMP")
        if face_state == FaceAbsenceMonitor.OUT:
            active.append("FACE_ABSENT")

        # Map active capacity cues to u_cam in [0.0, 1.0].
        # Threshold tau_u = 0.80 in triage_guard_cr01.py.
        if len(active) >= 2:
            u_cam = 0.95
        elif len(active) == 1:
            u_cam = 0.85
        elif eye_state == EyeClosureMonitor.CLOSING or head_state == HeadPoseMonitor.TILTING or slump_state == SlumpMonitor.SLUMPING:
            u_cam = 0.40
        else:
            u_cam = 0.0

        at_ms = int(t * 1000)
        if u_cam >= 0.80:
            if self._incapacity_onset_ms is None:
                self._incapacity_onset_ms = at_ms
        else:
            self._incapacity_onset_ms = None

        return CapacityCueOutput(
            u_cam=u_cam,
            active_cues=tuple(active),
            onset_ms=self._incapacity_onset_ms,
            ear=ear,
            perclos=self.perclos.perclos,
            pitch_delta=self.head.delta_pitch,
            slump_drop=self.slump.drop_ratio,
            states={
                "face": face_state,
                "eyes": eye_state,
                "perclos": perclos_state,
                "head": head_state,
                "slump": slump_state,
            },
        )