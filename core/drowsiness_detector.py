"""
core/drowsiness_detector.py
Detects: eye closure (EAR), yawning (MAR), head nodding (pitch angle).
Auto-calibrates EAR and MAR thresholds for each driver during enrolment.
Works on PC and Pi identically.
"""

import cv2
import numpy as np
import logging
import json
import os
from collections import deque
from scipy.spatial import distance as dist
from config.settings import Settings
from core.result import MonitorResult


def _ear(eye_points: np.ndarray) -> float:
    """Eye Aspect Ratio — Soukupová & Čech 2016."""
    A = dist.euclidean(eye_points[1], eye_points[5])
    B = dist.euclidean(eye_points[2], eye_points[4])
    C = dist.euclidean(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)


def _mar(mouth_points: np.ndarray) -> float:
    """Mouth Aspect Ratio for yawn detection."""
    A = dist.euclidean(mouth_points[2],  mouth_points[10])
    B = dist.euclidean(mouth_points[4],  mouth_points[8])
    C = dist.euclidean(mouth_points[0],  mouth_points[6])
    return (A + B) / (2.0 * C)


# Landmark index slices for dlib 68-point model
_LEFT_EYE  = slice(36, 42)
_RIGHT_EYE = slice(42, 48)
_MOUTH     = slice(48, 68)

# 3D model points for head pose (generic face)
_MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),
    (0.0,   -330.0, -65.0),
    (-225.0,  170.0, -135.0),
    (225.0,   170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0,  -150.0, -125.0),
], dtype=np.float64)

# Calibration constants
_CALIB_FRAMES   = 60    # frames to sample at rest for baseline
_EAR_RATIO      = 0.75  # EAR threshold = baseline * this (25% drop = eyes closing)
_MAR_MULTIPLIER = 1.8   # MAR threshold = baseline * this (80% increase = yawning)
_CALIB_FILE     = os.path.join("models", "calibration.json")


class DrowsinessDetector:
    def __init__(self, settings: Settings):
        self.s   = settings
        self.log = logging.getLogger(__name__)

        self._eye_counter = 0
        self._nod_counter = 0
        self._ear_buf     = deque(maxlen=5)

        # ── Calibration state ─────────────────────────────────────────────────
        self._calibrating    = False
        self._calib_done     = False
        self._calib_ear_buf  = []
        self._calib_mar_buf  = []

        # Active thresholds — start with settings defaults, override after calib
        self._ear_threshold  = settings.EAR_THRESHOLD
        self._mar_threshold  = settings.MAR_THRESHOLD

        # ── Load dlib ─────────────────────────────────────────────────────────
        try:
            import dlib
            self._detector  = dlib.get_frontal_face_detector()
            self._predictor = dlib.shape_predictor(settings.LANDMARK_MODEL_PATH)
            self._dlib_ok   = True
            self.log.info("dlib face detector loaded.")
        except Exception as e:
            self.log.warning(f"dlib not available ({e}). Using OpenCV Haar fallback.")
            self._dlib_ok = False
            self._haar    = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            return

        # Load saved calibration if it exists
        self._load_calibration()

    # ══════════════════════════════════════════════════════════════════════════
    # Public
    # ══════════════════════════════════════════════════════════════════════════

    def start_calibration(self):
        """Trigger a fresh calibration for a new driver."""
        self._calibrating   = False
        self._calib_done    = False
        self._calib_ear_buf = []
        self._calib_mar_buf = []
        self.log.info("Calibration reset — will auto-start on next face detection.")

    def detect(self, frame: np.ndarray, result: MonitorResult) -> MonitorResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._dlib_ok:
            result = self._detect_dlib(gray, frame, result)
        else:
            result = self._detect_haar_fallback(gray, result)
        return result

    # ══════════════════════════════════════════════════════════════════════════
    # Calibration
    # ══════════════════════════════════════════════════════════════════════════

    def _run_calibration(self, ear: float, mar: float, result: MonitorResult):
        """Accumulate resting EAR/MAR samples and compute thresholds."""
        if self._calib_done:
            return

        self._calibrating = True
        self._calib_ear_buf.append(ear)
        self._calib_mar_buf.append(mar)

        n = len(self._calib_ear_buf)
        result.face_id = f"Calibrating {n}/{_CALIB_FRAMES} — look straight ahead"

        if n >= _CALIB_FRAMES:
            baseline_ear = float(np.mean(self._calib_ear_buf))
            baseline_mar = float(np.mean(self._calib_mar_buf))

            self._ear_threshold = round(baseline_ear * _EAR_RATIO, 3)
            self._mar_threshold = round(baseline_mar * _MAR_MULTIPLIER, 3)

            self._calib_done  = True
            self._calibrating = False

            self._save_calibration(baseline_ear, baseline_mar)
            self.log.info(
                f"Calibration complete — "
                f"EAR baseline={baseline_ear:.3f} threshold={self._ear_threshold:.3f} | "
                f"MAR baseline={baseline_mar:.3f} threshold={self._mar_threshold:.3f}"
            )

    def _save_calibration(self, ear: float, mar: float):
        try:
            os.makedirs("models", exist_ok=True)
            data = {
                "ear_threshold": self._ear_threshold,
                "mar_threshold": self._mar_threshold,
                "ear_baseline":  ear,
                "mar_baseline":  mar,
            }
            with open(_CALIB_FILE, "w") as f:
                json.dump(data, f, indent=2)
            self.log.info(f"Calibration saved → {_CALIB_FILE}")
        except Exception as e:
            self.log.error(f"Could not save calibration: {e}")

    def _load_calibration(self):
        if not os.path.exists(_CALIB_FILE):
            self.log.info(
                "No calibration file found — will auto-calibrate on first launch. "
                "Sit still and look straight at the camera."
            )
            return
        try:
            with open(_CALIB_FILE) as f:
                data = json.load(f)
            self._ear_threshold = data["ear_threshold"]
            self._mar_threshold = data["mar_threshold"]
            self._calib_done    = True
            self.log.info(
                f"Calibration loaded — "
                f"EAR threshold={self._ear_threshold:.3f}  "
                f"MAR threshold={self._mar_threshold:.3f}"
            )
        except Exception as e:
            self.log.warning(f"Could not load calibration ({e}) — will re-calibrate.")

    # ══════════════════════════════════════════════════════════════════════════
    # Detection
    # ══════════════════════════════════════════════════════════════════════════

    def _detect_dlib(self, gray, frame, result: MonitorResult) -> MonitorResult:
        import dlib
        faces = self._detector(gray, 0)
        if not faces:
            return result

        result.face_detected = True
        shape = self._predictor(gray, faces[0])
        pts   = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])

        # ── EAR ───────────────────────────────────────────────────────────────
        left_ear     = _ear(pts[_LEFT_EYE])
        right_ear    = _ear(pts[_RIGHT_EYE])
        ear          = (left_ear + right_ear) / 2.0
        self._ear_buf.append(ear)
        smoothed_ear = float(np.mean(self._ear_buf))
        result.ear   = round(smoothed_ear, 3)

        # ── MAR ───────────────────────────────────────────────────────────────
        mar      = _mar(pts[_MOUTH])
        result.mar = round(mar, 3)

        # ── Auto-calibration (runs once per driver) ───────────────────────────
        if not self._calib_done:
            self._run_calibration(smoothed_ear, mar, result)
            # Don't run alerts during calibration
            return result

        # ── Eye closure ───────────────────────────────────────────────────────
        if smoothed_ear < self._ear_threshold:
            self._eye_counter += 1
        else:
            self._eye_counter = 0
        result.eyes_closed = self._eye_counter >= self.s.EAR_CONSEC_FRAMES

        # ── Yawning ───────────────────────────────────────────────────────────
        result.yawning = mar > self._mar_threshold

        # ── Head nod (suppressed during eye close / yawn) ─────────────────────
        pitch            = self._head_pitch(frame, pts)
        result.head_pitch = round(pitch, 2)

        if result.eyes_closed or result.yawning:
            self._nod_counter  = 0
            result.head_nodding = False
        else:
            if abs(pitch) > self.s.HEAD_NOD_THRESHOLD:
                self._nod_counter += 1
            else:
                self._nod_counter = 0
            result.head_nodding = self._nod_counter >= self.s.HEAD_NOD_CONSEC_FRAMES

        # ── Combined verdict ──────────────────────────────────────────────────
        result.drowsy = result.eyes_closed or result.yawning or result.head_nodding

        return result

    def _head_pitch(self, frame: np.ndarray, pts: np.ndarray) -> float:
        h, w = frame.shape[:2]
        focal      = w
        cam_matrix = np.array([
            [focal, 0,     w / 2],
            [0,     focal, h / 2],
            [0,     0,     1    ],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))
        img_points  = np.array([
            pts[30], pts[8], pts[36],
            pts[45], pts[48], pts[54],
        ], dtype=np.float64)

        _, rvec, _ = cv2.solvePnP(
            _MODEL_POINTS, img_points, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        rot_mat, _ = cv2.Rodrigues(rvec)
        pose_mat   = cv2.hconcat([rot_mat, np.zeros((3, 1))])
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_mat)
        return float(euler[0, 0])

    def _detect_haar_fallback(self, gray, result: MonitorResult) -> MonitorResult:
        faces = self._haar.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        result.face_detected = len(faces) > 0
        if not result.face_detected:
            result.warnings.append("No face detected (Haar fallback — install dlib for full features)")
        return result