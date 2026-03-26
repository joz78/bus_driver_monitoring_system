"""
config/settings.py
Central configuration. Auto-detects whether running on Raspberry Pi or PC.
To add a new setting, add it here — no other file needs changing.
"""

import os


def _detect_platform() -> str:
    """Returns 'pi' if running on Raspberry Pi, else 'pc'."""
    try:
        with open("/proc/cpuinfo", "r") as f:
            if "Raspberry Pi" in f.read():
                return "pi"
    except FileNotFoundError:
        pass
    return "pc"


class Settings:
    # ── Platform ────────────────────────────────────────────────
    PLATFORM: str = _detect_platform()

    # ── Camera ──────────────────────────────────────────────────
    CAMERA_INDEX: int = 0          # 0 = default cam on both PC and Pi
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    FPS_TARGET: int = 15           # Lower FPS is fine for drowsiness detection

    # ── Display ─────────────────────────────────────────────────
    # Set False on Pi if running headless (no monitor attached)
    SHOW_FEED: bool = True

    # ── Drowsiness Thresholds ───────────────────────────────────
    EAR_THRESHOLD: float = 0.25        # Eye Aspect Ratio below this = eye closed
    EAR_CONSEC_FRAMES: int = 15       # Frames eye must be closed to trigger alert
    MAR_THRESHOLD: float = 0.55        # Mouth Aspect Ratio above this = yawning
    HEAD_NOD_THRESHOLD: float = 25.0   # Degrees of pitch = nodding
    HEAD_NOD_CONSEC_FRAMES: int = 20

    # ── Facial Verification (PyTorch MobileNetV3-Small) ─────────
    # No model file to download manually — torchvision fetches pretrained
    # weights automatically on first run and caches to ~/.cache/torch/
    FACE_MODEL_PATH: str = os.path.join("models")  # folder for embedding .pt
    FACE_VERIFY_INTERVAL: int = 5      # Re-verify every N seconds
    FACE_CONFIDENCE_THRESHOLD: float = 0.75
    # Cosine similarity threshold (0.0 – 1.0).
    # Tune UP (e.g. 0.85) if strangers pass verification.
    # Tune DOWN (e.g. 0.65) if the registered driver keeps getting rejected.

    # ── Alcohol Sensor (PLUGIN SLOT) ────────────────────────────
    ALCOHOL_SENSOR_ENABLED: bool = False
    ALCOHOL_GPIO_PIN: int = 17         # BCM pin number (Pi only)
    ALCOHOL_SERIAL_PORT: str = "/dev/ttyUSB0"  # For USB MQ-3 on PC
    ALCOHOL_THRESHOLD: float = 0.5     # BAC proxy level

    # ── Alerts ──────────────────────────────────────────────────
    ALERT_BUZZER_ENABLED: bool = True
    ALERT_BUZZER_GPIO_PIN: int = 18    # Pi only; ignored on PC
    ALERT_LOG_ENABLED: bool = True
    ALERT_LOG_PATH: str = os.path.join("logs", "alerts.log")

    # ── Dlib landmark model ──────────────────────────────────────
    LANDMARK_MODEL_PATH: str = os.path.join(
        "models", "shape_predictor_68_face_landmarks.dat"
    )
