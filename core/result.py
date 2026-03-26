"""
core/result.py
Shared result object passed between pipeline stages and alert manager.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class MonitorResult:
    # Raw frame
    annotated_frame: np.ndarray = None

    # ── Drowsiness ──────────────────────────────
    ear: float = 1.0               # Eye Aspect Ratio
    mar: float = 0.0               # Mouth Aspect Ratio
    head_pitch: float = 0.0        # Degrees (positive = nodding down)

    eyes_closed: bool = False
    yawning: bool = False
    head_nodding: bool = False

    drowsy: bool = False           # Combined drowsiness verdict

    # ── Facial Verification ─────────────────────
    face_detected: bool = False
    face_verified: bool = False
    face_confidence: float = 0.0
    face_id: str = ""

    # ── Alcohol (PLUGIN SLOT) ───────────────────
    alcohol_level: float = 0.0
    alcohol_alert: bool = False

    # ── Meta ────────────────────────────────────
    timestamp: float = 0.0
    warnings: list = field(default_factory=list)
