"""Seizure-like motor expert: 2-7 Hz FFT rhythmicity, bilateral synchrony, jerk count.

Implements the camera-based motor expert described in TRIAGE-GUARD Section V-A:
- Sliding window (5-10 s) of scale-normalized upper-body & facial keypoint motion.
- Uniform 30 Hz resampling across valid, gap-free segments + Hann-windowed FFT.
- Spectral energy concentration in the 2-7 Hz convulsive frequency band.
- Bilateral synchrony (left vs. right shoulder correlation) to reject one-handed
  gesturing or steering.
- Jerk counter (<= 10 jerks favors convulsive syncope; >= 20 favors seizure).
- Explicit onset timestamp ``t_m`` when ``z_s >= tau_s (0.70)``.

CRITICAL SAFETY RULE (Invariant I01):
This score feeds the medical hypothesis ``M_t`` (warnings and EMS content) ONLY.
It must NEVER enter the vehicle actuation gate ``G_t``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

Point = Tuple[float, float]

# Engineering placeholders aligned with TRIAGE-GUARD paper Section V
MOTOR_WINDOW_SECONDS = 6.0         # 5-10 s observation window
RESAMPLE_HZ = 30.0                 # Uniform FFT grid frequency
CONVULSIVE_BAND_HZ = (2.0, 7.0)    # Rhythmic clonic/tonic-clonic frequency band
MOTOR_ALARM_THRESHOLD = 0.70       # tau_s = 0.70
MIN_MOTION_ENERGY = 0.015          # Rejects static/noise-only frames
MAX_GAP_SECONDS = 0.5              # Clear buffer on tracking gap > 0.5 s


@dataclass(frozen=True)
class MotorExpertOutput:
    """Output of the camera motor expert for the medical hypothesis branch M_t."""
    z_s: float                     # Motor score in [0.0, 1.0]
    alarm: bool                    # True iff z_s >= tau_s
    onset_ms: Optional[int]        # Monotonic ms timestamp when the alarm was first RAISED (not the true event start)
    dominant_freq_hz: float        # Peak frequency in spectrum
    band_power_ratio: float        # Fraction of motion power in 2-7 Hz
    bilateral_synchrony: float     # Left-right shoulder correlation in [0.0, 1.0]
    jerk_count: int                # Count of rhythmic peaks in window
    valid: bool                    # False if insufficient samples or tracking lost
    reason: str = "ok"


@dataclass
class _MotionSample:
    t: float
    nose_x: float
    nose_y: float
    left_y: float
    right_y: float


class RhythmicMotionMonitor:
    """Sliding-window 2-7 Hz FFT analyzer for sustained convulsive motor patterns."""

    def __init__(
        self,
        window_seconds: float = MOTOR_WINDOW_SECONDS,
        resample_hz: float = RESAMPLE_HZ,
        band_hz: Tuple[float, float] = CONVULSIVE_BAND_HZ,
        alarm_threshold: float = MOTOR_ALARM_THRESHOLD,
        min_energy: float = MIN_MOTION_ENERGY,
    ) -> None:
        self.window_seconds = window_seconds
        self.resample_hz = resample_hz
        self.band_hz = band_hz
        self.alarm_threshold = alarm_threshold
        self.min_energy = min_energy
        self.reset()

    def reset(self) -> None:
        self._buf: Deque[_MotionSample] = deque()
        self._last_t: Optional[float] = None
        self._onset_ms: Optional[int] = None
        self._last_sh: Optional[Tuple[float, float]] = None

    def update(
        self,
        nose: Optional[Point],
        left_shoulder: Optional[Point],
        right_shoulder: Optional[Point],
        scale: Optional[float],
        t: float,
    ) -> MotorExpertOutput:
        """Ingest one frame's keypoints and return the updated motor score z_s.

        If tracking is lost or a gap > MAX_GAP_SECONDS occurs, the buffer is
        cleared immediately so reacquisition never creates an artificial spike.
        """
        if (
            nose is None
            or scale is None
            or not math.isfinite(scale)
            or scale <= 1.0
            or not all(math.isfinite(v) for v in nose)
        ):
            self.reset()
            return self._invalid("tracking_lost")

        if self._last_t is not None and (t - self._last_t) > MAX_GAP_SECONDS:
            self.reset()

        # Use shoulders if available; otherwise fall back to nose y (synchrony = 0.5)
        has_shoulders = (
            left_shoulder is not None
            and right_shoulder is not None
            and all(math.isfinite(v) for v in (*left_shoulder, *right_shoulder))
        )
        if has_shoulders:
            ly = left_shoulder[1] / scale
            ry = right_shoulder[1] / scale
            self._last_sh = (ly, ry)
        elif self._last_sh is not None:
            ly, ry = self._last_sh      # hold: no step artifact
            has_shoulders = True
        else:
            ly = ry = nose[1] / scale

        self._buf.append(
            _MotionSample(
                t=t,
                nose_x=nose[0] / scale,
                nose_y=nose[1] / scale,
                left_y=ly,
                right_y=ry,
            )
        )
        self._last_t = t

        cutoff = t - self.window_seconds
        while self._buf and self._buf[0].t < cutoff:
            self._buf.popleft()

        span = self._buf[-1].t - self._buf[0].t
        if len(self._buf) < 30 or span < 2.5:
            return self._invalid("warming_up")

        # Uniformly resample onto 30 Hz grid
        t_raw = np.array([s.t for s in self._buf], dtype=np.float64)
        n_grid = max(32, int(round(span * self.resample_hz)))
        t_grid = np.linspace(t_raw[0], t_raw[-1], n_grid)

        nx = np.interp(t_grid, t_raw, [s.nose_x for s in self._buf])
        ny = np.interp(t_grid, t_raw, [s.nose_y for s in self._buf])
        ly_g = np.interp(t_grid, t_raw, [s.left_y for s in self._buf])
        ry_g = np.interp(t_grid, t_raw, [s.right_y for s in self._buf])

        # Detrend (remove DC / slow drift)
        nx -= np.mean(nx)
        ny -= np.mean(ny)
        ly_g -= np.mean(ly_g)
        ry_g -= np.mean(ry_g)

        # Combined motion energy (RMS displacement in normalized units)
        rms_energy = float(np.sqrt(np.mean(nx**2 + ny**2 + 0.5 * (ly_g**2 + ry_g**2))))
        if rms_energy < self.min_energy:
            self._onset_ms = None
            return MotorExpertOutput(
                z_s=0.0,
                alarm=False,
                onset_ms=None,
                dominant_freq_hz=0.0,
                band_power_ratio=0.0,
                bilateral_synchrony=0.0,
                jerk_count=0,
                valid=True,
                reason="below_energy_floor",
            )

        # Hann-windowed FFT power spectrum across nose + shoulder channels
        win = np.hanning(n_grid)
        freqs = np.fft.rfftfreq(n_grid, d=1.0 / self.resample_hz)
        power = (
            np.abs(np.fft.rfft(nx * win)) ** 2
            + np.abs(np.fft.rfft(ny * win)) ** 2
            + 0.5 * (np.abs(np.fft.rfft(ly_g * win)) ** 2 + np.abs(np.fft.rfft(ry_g * win)) ** 2)
        )
        # Ignore DC bin
        power[0] = 0.0
        total_power = float(np.sum(power))
        if total_power <= 1e-12:
            return self._invalid("zero_spectral_power")

        low_hz, high_hz = self.band_hz
        band_mask = (freqs >= low_hz) & (freqs <= high_hz)
        band_power = float(np.sum(power[band_mask]))
        band_ratio = band_power / total_power
        dom_freq = float(freqs[int(np.argmax(power))])

        # Bilateral synchrony via normalized cross-correlation of left & right shoulders
        if has_shoulders:
            std_l, std_r = float(np.std(ly_g)), float(np.std(ry_g))
            if std_l > 1e-6 and std_r > 1e-6:
                corr = float(np.corrcoef(ly_g, ry_g)[0, 1])
                synchrony = max(0.0, min(1.0, abs(corr)))
            else:
                synchrony = 0.5
        else:
            synchrony = 0.5

        # Count rhythmic peaks (jerks) on the primary motion envelope
        composite = nx + ny + 0.5 * (ly_g + ry_g)
        jerk_count = self._count_peaks(composite, threshold=0.5 * float(np.std(composite)))

        # Combine band concentration, energy saturation, and bilateral synchrony into z_s
        energy_factor = min(1.0, rms_energy / (4.0 * self.min_energy))
        sync_factor = 0.5 + 0.5 * synchrony
        z_s = max(0.0, min(1.0, band_ratio * energy_factor * sync_factor))

        alarm = z_s >= self.alarm_threshold
        at_ms = int(t * 1000)
        if alarm:
            if self._onset_ms is None:
                self._onset_ms = at_ms
        else:
            self._onset_ms = None

        return MotorExpertOutput(
            z_s=round(z_s, 4),
            alarm=alarm,
            onset_ms=self._onset_ms,
            dominant_freq_hz=round(dom_freq, 2),
            band_power_ratio=round(band_ratio, 4),
            bilateral_synchrony=round(synchrony, 4),
            jerk_count=jerk_count,
            valid=True,
            reason="ok",
        )

    @staticmethod
    def _count_peaks(sig: np.ndarray, threshold: float) -> int:
        """Count one jerk per cycle: positive local maxima above ``threshold``.

        ``sig`` is detrended (zero mean). Counting both signs of ``|sig|``
        would count every cycle twice.
        """
        if len(sig) < 3:
            return 0
        peaks = 0
        for i in range(1, len(sig) - 1):
            if sig[i] > threshold and sig[i] >= sig[i - 1] and sig[i] > sig[i + 1]:
                peaks += 1
        return peaks

    def _invalid(self, reason: str) -> MotorExpertOutput:
        return MotorExpertOutput(
            z_s=0.0,
            alarm=False,
            onset_ms=None,
            dominant_freq_hz=0.0,
            band_power_ratio=0.0,
            bilateral_synchrony=0.0,
            jerk_count=0,
            valid=False,
            reason=reason,
        )