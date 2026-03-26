"""
core/pipeline.py
Chains all detection modules in order.
Adding a new module = instantiate it here + call it in process().
"""

import time
import logging
import numpy as np
from config.settings import Settings
from core.result import MonitorResult
from core.drowsiness_detector import DrowsinessDetector
from core.face_verifier import FaceVerifier
from sensors.sensor_manager import SensorManager


class MonitoringPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.log = logging.getLogger(__name__)

        self.drowsiness = DrowsinessDetector(settings)
        self.verifier = FaceVerifier(settings)
        self.sensors = SensorManager(settings)   # Handles alcohol + future sensors

        self.log.info("Pipeline initialised.")

    def process(self, frame: np.ndarray) -> MonitorResult:
        result = MonitorResult(timestamp=time.time())

        # Stage 1 — Facial Verification (MobileNet)
        # Must pass before anything else is monitored.
        result = self.verifier.verify(frame, result)

        # Stage 2 — Alcohol check
        # Run regardless of face verification so an unknown drunk driver is caught.
        result = self.sensors.read(result)

        # Stage 3 — Drowsiness (head nod, eye closure, yawning)
        # Only run if driver is verified AND sober — avoids wasting CPU otherwise.
        if result.face_verified and not result.alcohol_alert:
            result = self.drowsiness.detect(frame, result)
        elif not result.face_verified:
            result.warnings.append("Drowsiness monitoring paused — driver not verified.")
        elif result.alcohol_alert:
            result.warnings.append("Drowsiness monitoring paused — alcohol detected.")

        # Stage 4 — Annotate frame for display
        result.annotated_frame = self._annotate(frame.copy(), result)

        return result

    # ── Private ──────────────────────────────────────────────────────────────

    def _annotate(self, frame: np.ndarray, r: MonitorResult) -> np.ndarray:
        import cv2

        h, w = frame.shape[:2]

        # Status bar background (taller to fit 3 rows)
        cv2.rectangle(frame, (0, 0), (w, 100), (12, 14, 20), -1)

        def _put(text, x, y, color=(220, 220, 220), scale=0.52, thick=1):
            cv2.putText(frame, text, (x, y),
                        cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)

        def _status_dot(x, y, ok: bool):
            color = (60, 210, 60) if ok else (50, 50, 220)
            cv2.circle(frame, (x, y), 6, color, -1)

        # ── Row 1: Face Verification ─────────────────────────────────────────
        _status_dot(16, 22, r.face_verified)
        v_color = (60, 210, 60) if r.face_verified else (80, 80, 230)
        v_text = f"FACE: {r.face_id}  {r.face_confidence:.0%}" if r.face_verified else "FACE: Unverified"
        _put(v_text, 30, 28, color=v_color)

        # ── Row 2: Alcohol ───────────────────────────────────────────────────
        if self.settings.ALCOHOL_SENSOR_ENABLED:
            _status_dot(16, 52, not r.alcohol_alert)
            a_color = (50, 50, 220) if r.alcohol_alert else (60, 210, 60)
            _put(f"BAC: {r.alcohol_level:.3f}", 30, 58, color=a_color)
        else:
            _put("BAC: sensor disabled", 30, 58, color=(80, 80, 80))

        # ── Row 3: Drowsiness metrics ────────────────────────────────────────
        if r.face_verified and not r.alcohol_alert:
            d_color = (50, 50, 220) if r.drowsy else (60, 210, 60)
            _status_dot(16, 82, not r.drowsy)
            _put(f"EAR:{r.ear:.2f}  MAR:{r.mar:.2f}  Pitch:{r.head_pitch:.1f}°", 30, 88, color=d_color)
        else:
            _put("DROWSY: paused", 30, 88, color=(80, 80, 80))

        # ── Alert banners (bottom, highest priority first) ───────────────────
        alerts = []

        # Priority 1 — unknown driver (stop everything)
        if r.face_detected and not r.face_verified:
            alerts.append(("⚠  UNKNOWN DRIVER — ACCESS DENIED", (30, 30, 180)))

        # Priority 2 — alcohol
        if r.alcohol_alert:
            alerts.append(("⚠  ALCOHOL DETECTED — DO NOT DRIVE", (20, 20, 200)))

        # Priority 3 — drowsiness (only shown if verified + sober)
        if r.face_verified and not r.alcohol_alert:
            if r.head_nodding: alerts.append(("⚠  HEAD NODDING — PULL OVER", (40, 40, 200)))
            if r.eyes_closed:  alerts.append(("⚠  EYES CLOSED",              (30, 30, 190)))
            if r.yawning:      alerts.append(("⚠  YAWNING DETECTED",         (20, 100, 200)))

        for i, (msg, color) in enumerate(alerts):
            y = h - 15 - i * 42
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, y - 30), (w, y + 8), color, -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
            _put(msg, 12, y, color=(255, 255, 255), scale=0.75, thick=2)

        return frame
