"""Frame-level Signal Quality Index (SQI) and camera fault detection.

Enforces TRIAGE-GUARD Invariant I02 and Hazard H09:
A disconnected camera, covered lens, or dark cabin must be reported as
``available=False`` with ``quality=0.0``, never as a "normal" driving state.

The SQI describes the *frame* only (brightness and sharpness). Whether a face
or body is found in the frame is a separate observation and is deliberately
NOT mixed into the quality value: a valid frame with an absent driver is still
a high-quality observation of an absent driver (face absence is a capacity cue
that must reach the gate with its own frame quality).

This module has no MediaPipe dependency; it operates on grayscale NumPy arrays
or raw OpenCV BGR frames so it can be unit-tested with synthetic images.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - allows pure-numpy unit tests
    cv2 = None  # type: ignore

# Engineering placeholder thresholds (Phase 2 calibration targets)
DEFAULT_MIN_LUMA = 25.0          # Below this mean intensity -> dark cabin / covered lens
DEFAULT_MAX_LUMA = 245.0         # Above this -> saturated / washed-out glare
DEFAULT_MIN_LAPLACIAN_VAR = 15.0 # Below this (on the pooled image) -> covered lens / flat frame
COVERED_POOL_FACTOR = 4          # Block-average size applied before the covered-lens test


@dataclass(frozen=True)
class FrameQuality:
    """Quality assessment for a single camera frame."""
    available: bool
    sqi: float                # Normalized quality in [0.0, 1.0]
    mean_luma: float
    laplacian_var: float
    reason: str = "ok"


def _to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert BGR/RGB frame to 2D float/uint8 grayscale without requiring cv2."""
    if frame.ndim == 2:
        return frame
    if cv2 is not None and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Fallback luminance approximation if cv2 is unavailable
    return np.mean(frame[..., :3], axis=2).astype(np.uint8)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute variance of the 2D Laplacian (sharpness / texture proxy)."""
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Pure NumPy 4-neighbor Laplacian fallback for headless unit tests
    g = gray.astype(np.float64)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (
        g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _block_mean(gray: np.ndarray, k: int) -> np.ndarray:
    """Average ``k x k`` pixel blocks (suppresses pixel-level sensor noise)."""
    g = gray.astype(np.float64)
    h = (g.shape[0] // k) * k
    w = (g.shape[1] // k) * k
    if h == 0 or w == 0:
        return g
    return g[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def evaluate_frame_quality(
    frame: Optional[np.ndarray],
    camera_ok: bool = True,
    min_luma: float = DEFAULT_MIN_LUMA,
    max_luma: float = DEFAULT_MAX_LUMA,
    min_laplacian_var: float = DEFAULT_MIN_LAPLACIAN_VAR,
) -> FrameQuality:
    """Evaluate whether a frame is usable for perception and compute its SQI.

    Args:
        frame: Raw BGR or grayscale image array, or ``None`` if capture failed.
        camera_ok: Result of ``cap.read()``.
        min_luma: Minimum acceptable mean brightness (dark cabin cutoff).
        max_luma: Maximum acceptable mean brightness (glare saturation cutoff).
        min_laplacian_var: Minimum structure variance of the block-averaged
            frame (covered lens cutoff). Block averaging first means amplified
            sensor noise from a covered, auto-gained camera cannot pass as
            image structure.

    Returns:
        ``FrameQuality`` with ``available=False, sqi=0.0`` on any fault.
    """
    if not camera_ok or frame is None or frame.size == 0:
        return FrameQuality(
            available=False,
            sqi=0.0,
            mean_luma=0.0,
            laplacian_var=0.0,
            reason="camera_read_failed",
        )

    gray = _to_grayscale(frame)
    mean_luma = float(np.mean(gray))
    lap_var = _laplacian_variance(gray)
    structure_var = _laplacian_variance(_block_mean(gray, COVERED_POOL_FACTOR))

    if mean_luma < min_luma:
        return FrameQuality(
            available=False,
            sqi=0.0,
            mean_luma=mean_luma,
            laplacian_var=lap_var,
            reason="dark_cabin_or_covered",
        )

    if mean_luma > max_luma:
        return FrameQuality(
            available=False,
            sqi=0.0,
            mean_luma=mean_luma,
            laplacian_var=lap_var,
            reason="overexposed_glare",
        )

    if structure_var < min_laplacian_var:
        return FrameQuality(
            available=False,
            sqi=0.0,
            mean_luma=mean_luma,
            laplacian_var=lap_var,
            reason="covered_lens_or_blur",
        )

    # Smoothly score brightness (peaks around mid-range 60..200) and sharpness
    luma_score = 1.0
    if mean_luma < 60.0:
        luma_score = (mean_luma - min_luma) / max(60.0 - min_luma, 1.0)
    elif mean_luma > 200.0:
        luma_score = (max_luma - mean_luma) / max(max_luma - 200.0, 1.0)

    sharpness_score = min(1.0, lap_var / 100.0)
    image_sqi = max(0.0, min(1.0, 0.6 * luma_score + 0.4 * sharpness_score))

    return FrameQuality(
        available=True,
        sqi=round(image_sqi, 4),
        mean_luma=mean_luma,
        laplacian_var=lap_var,
        reason="ok",
    )
