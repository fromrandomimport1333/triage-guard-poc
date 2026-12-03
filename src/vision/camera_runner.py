"""Live webcam & video runner using MediaPipe FaceLandmarker + PoseLandmarker.

Usage:
    python -m src.vision.camera_runner \
        --face-model models/face_landmarker.task \
        --pose-model models/pose_landmarker_lite.task

    # Offline test video with privacy face blurring and CSV latency log
    # (add --event-onset-s <seconds> to log the start time of the acted event;
    # in the live preview press 'e' at the moment you start acting):
    python -m src.vision.camera_runner \
        --face-model models/face_landmarker.task \
        --pose-model models/pose_landmarker_lite.task \
        --video recordings/acted_faint.mp4 \
        --blur-face --log logs/acted_faint.csv

Raw video frames never leave this process; only scalar ``Signal`` and
``CameraMedicalObservation`` objects are emitted to the integration callback.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Callable, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .camera_adapter import CameraVisionOutput, build_camera_outputs
from .capacity_cues import (
    CameraCapacityMonitor,
    CapacityFrameInput,
    compute_head_pitch_pnp,
)
from .motor_expert import RhythmicMotionMonitor
from .sqi import evaluate_frame_quality
# camera_runner.py
from .capacity_cues import MP_PNP_INDICES   
# MediaPipe 478-point Face Mesh indices mapped to dlib 6-point EAR order:
# [outer corner, upper lid 1, upper lid 2, inner corner, lower lid 2, lower lid 1]
MP_RIGHT_EYE = (33, 160, 158, 133, 153, 144)
MP_LEFT_EYE = (362, 385, 387, 263, 373, 380)

# 6 canonical facial landmarks for cv2.solvePnP:
# [Nose tip, Chin, Left eye outer, Right eye outer, Left mouth, Right mouth]
MP_NOSE_TIP = 1

# MediaPipe 33-point Pose indices
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12


def _lm_to_px(lm, width: int, height: int) -> Tuple[float, float]:
    return (float(lm.x * width), float(lm.y * height))


def _blur_face_region(frame, face_landmarks, width: int, height: int) -> None:
    """Apply Gaussian blur over the detected face bounding box for demo privacy."""
    xs = [int(lm.x * width) for lm in face_landmarks]
    ys = [int(lm.y * height) for lm in face_landmarks]
    x1, x2 = max(0, min(xs) - 15), min(width, max(xs) + 15)
    y1, y2 = max(0, min(ys) - 15), min(height, max(ys) + 15)
    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 30)


def _draw_overlay(frame, out: CameraVisionOutput, ear_str: str, pitch_str: str) -> None:
    """Draw minimal HUD status banner on the local preview window."""
    h, w = frame.shape[:2]
    sig = out.capacity_signal
    med = out.medical_observation

    banner_color = (0, 180, 0)
    status_text = "MONITORING"
    if not sig.available:
        banner_color = (0, 0, 255)
        status_text = f"CAMERA UNAVAILABLE ({out.sqi_reason})"
    elif out.active_cues:
        banner_color = (0, 140, 255)
        status_text = "CAPACITY CUES: " + " | ".join(out.active_cues)
    elif med.alarm_s:
        banner_color = (255, 100, 0)
        status_text = f"SEIZURE-LIKE MOTION (z_s={med.z_s:.2f}, {med.dominant_freq_hz:.1f} Hz)"

    cv2.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), -1)
    cv2.putText(frame, status_text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_color, 2)

    hud = (
        f"SQI:{sig.quality:.2f} | u_cam:{sig.value:.2f} | z_s:{med.z_s:.2f} "
        f"| {ear_str} | {pitch_str}"
    )
    cv2.putText(frame, hud, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)


def run_camera_pipeline(
    face_model_path: str,
    pose_model_path: str,
    camera_index: int = 0,
    video_path: Optional[str] = None,
    headless: bool = False,
    blur_face: bool = False,
    log_csv_path: Optional[str] = None,
    on_output: Optional[Callable[[CameraVisionOutput], None]] = None,
    max_frames: int = 0,
    event_onset_s: Optional[float] = None,
) -> int:
    """Run the MediaPipe Face + Pose pipeline and emit ``CameraVisionOutput``."""
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=face_model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    pose_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
    )

    cap = cv2.VideoCapture(video_path if video_path else camera_index)
    if not cap.isOpened():
        raise SystemExit("Could not open camera or video source.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) if video_path else 0.0
    if video_path and (not video_fps or video_fps <= 0):
        video_fps = 30.0

    capacity_mon = CameraCapacityMonitor()
    motor_mon = RhythmicMotionMonitor()

    csv_file = writer = None
    if log_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_csv_path)), exist_ok=True)
        csv_file = open(log_csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow([
            "at_ms", "available", "sqi", "sqi_reason",
            "u_cam", "active_cues", "capacity_onset_ms",
            "z_s", "alarm_s", "motor_onset_ms", "dom_freq_hz", "jerk_count",
            "event_onset_ms",
        ])

    frame_idx = 0
    last_ts_ms = -1
    # Start time of the acted event, for the "event onset -> cue raised" delay.
    # Recorded clip: given with --event-onset-s (seconds on the clip's timeline).
    # Live webcam: set by pressing 'e' in the preview window (same clock as at_ms).
    event_onset_ms: Optional[int] = int(event_onset_s * 1000) if event_onset_s is not None else None

    try:
        with mp_vision.FaceLandmarker.create_from_options(face_opts) as face_lm, \
                mp_vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm:
            while True:
                ok, frame = cap.read()
                if video_path:
                    t_s = frame_idx / video_fps
                else:
                    t_s = time.monotonic()

                at_ms = int(t_s * 1000)
                # MediaPipe VIDEO mode requires strictly increasing timestamps
                if at_ms <= last_ts_ms:
                    at_ms = last_ts_ms + 1
                last_ts_ms = at_ms

                if not ok:
                    if video_path:
                        break
                    fq = evaluate_frame_quality(None, camera_ok=False)
                    cap_out = capacity_mon.update(CapacityFrameInput(camera_ok=False), t_s)
                    mot_out = motor_mon.update(None, None, None, None, t_s)
                    out = build_camera_outputs(fq, cap_out, mot_out, at_ms)
                else:
                    h, w = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                    face_res = face_lm.detect_for_video(mp_img, at_ms)
                    pose_res = pose_lm.detect_for_video(mp_img, at_ms)

                    face_present = bool(face_res.face_landmarks)
                    pose_present = bool(pose_res.pose_landmarks)

                    left_eye = right_eye = pnp_pts = nose_pt = None
                    face_scale = None
                    face_lms = None
                    if face_present:
                        flm = face_res.face_landmarks[0]
                        right_eye = [_lm_to_px(flm[i], w, h) for i in MP_RIGHT_EYE]
                        left_eye = [_lm_to_px(flm[i], w, h) for i in MP_LEFT_EYE]
                        pnp_pts = [_lm_to_px(flm[i], w, h) for i in MP_PNP_INDICES]
                        nose_pt = _lm_to_px(flm[MP_NOSE_TIP], w, h)
                        # Inter-ocular distance as scale reference
                        lx, ly = _lm_to_px(flm[263], w, h)
                        rx, ry = _lm_to_px(flm[33], w, h)
                        face_scale = max(1.0, ((lx - rx) ** 2 + (ly - ry) ** 2) ** 0.5)

                        face_lms = flm

                    left_sh = right_sh = None
                    if pose_present:
                        plm = pose_res.pose_landmarks[0]
                        left_sh = _lm_to_px(plm[MP_LEFT_SHOULDER], w, h)
                        right_sh = _lm_to_px(plm[MP_RIGHT_SHOULDER], w, h)
                    
                    
                    fq = evaluate_frame_quality(frame, camera_ok=True)

                    pitch_meas = compute_head_pitch_pnp(pnp_pts, w, h) if face_present else None
                    cap_inp = CapacityFrameInput(
                        camera_ok=fq.available,
                        face_present=face_present,
                        left_eye=left_eye,
                        right_eye=right_eye,
                        head_pitch=pitch_meas,
                        left_shoulder=left_sh,
                        right_shoulder=right_sh,
                    )
                    cap_out = capacity_mon.update(cap_inp, t_s)
                    mot_out = motor_mon.update(nose_pt, left_sh, right_sh, face_scale, t_s)
                    if frame_idx % 15 == 0:
                        print(f"motor reason={mot_out.reason} valid={mot_out.valid} z={mot_out.z_s:.2f} "
                            f"band={mot_out.band_power_ratio:.2f} sync={mot_out.bilateral_synchrony:.2f} "
                            f"f={mot_out.dominant_freq_hz:.1f}Hz")
                    out = build_camera_outputs(fq, cap_out, mot_out, at_ms)

                if on_output is not None:
                    on_output(out)

                if writer is not None:
                    writer.writerow([
                        at_ms,
                        out.capacity_signal.available,
                        f"{out.capacity_signal.quality:.3f}",
                        out.sqi_reason,
                        f"{out.capacity_signal.value:.2f}",
                        "|".join(out.active_cues),
                        out.capacity_onset_ms if out.capacity_onset_ms is not None else "",
                        f"{out.medical_observation.z_s:.3f}",
                        out.medical_observation.alarm_s,
                        out.medical_observation.onset_ms if out.medical_observation.onset_ms is not None else "",
                        f"{out.medical_observation.dominant_freq_hz:.2f}",
                        out.medical_observation.jerk_count,
                        event_onset_ms if event_onset_ms is not None else "",
                    ])

                if not headless and ok:
                    ear_s = f"EAR:{cap_out.ear.value:.2f}" if cap_out.ear.valid else "EAR:inv"
                    pit_s = f"dPitch:{cap_out.pitch_delta.value:+.1f}" if cap_out.pitch_delta.valid else "dPitch:inv"
                    # Privacy: blur only the displayed copy (the analysed frame and
                    # its SQI are untouched). If no face is found, blur the whole
                    # preview so an undetected face is never shown unblurred.
                    disp = frame.copy() if blur_face else frame
                    if blur_face:
                        if face_lms is not None:
                            _blur_face_region(disp, face_lms, w, h)
                        else:
                            disp = cv2.GaussianBlur(disp, (51, 51), 30)
                    _draw_overlay(disp, out, ear_s, pit_s)
                    cv2.imshow("TRIAGE-GUARD Vision (MediaPipe)", disp)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("e") and event_onset_ms is None:
                        event_onset_ms = at_ms
                    if key in (ord("q"), 27):
                        break

                frame_idx += 1
                if max_frames and frame_idx >= max_frames:
                    break
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        if csv_file is not None:
            csv_file.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TRIAGE-GUARD MediaPipe Face + Pose Runner")
    ap.add_argument("--face-model", required=True, help="Path to face_landmarker.task")
    ap.add_argument("--pose-model", required=True, help="Path to pose_landmarker_lite.task")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    ap.add_argument("--video", help="Path to recorded test video file")
    ap.add_argument("--headless", action="store_true", help="Disable preview window")
    ap.add_argument("--blur-face", action="store_true", help="Blur driver face for demo privacy")
    ap.add_argument("--log", help="CSV path for per-frame signal and latency logging")
    ap.add_argument("--event-onset-s", type=float, default=None,
                    help="Start time of the acted event, in seconds on the video's timeline")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=unlimited)")
    args = ap.parse_args(argv)
    return run_camera_pipeline(
        face_model_path=args.face_model,
        pose_model_path=args.pose_model,
        camera_index=args.camera,
        video_path=args.video,
        headless=args.headless,
        blur_face=args.blur_face,
        log_csv_path=args.log,
        max_frames=args.max_frames,
        event_onset_s=args.event_onset_s,
    )


if __name__ == "__main__":
    sys.exit(main())