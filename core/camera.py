"""
core/camera.py
Camera abstraction that works identically on PC and Raspberry Pi.
On Pi, OpenCV automatically uses the CSI camera or USB cam via the same index.
"""

import cv2
import logging
from config.settings import Settings


class Camera:
    """Context manager for the camera feed."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cap = None
        self.log = logging.getLogger(__name__)

    def __enter__(self):
        self._cap = cv2.VideoCapture(self.settings.CAMERA_INDEX)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.FRAME_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS, self.settings.FPS_TARGET)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera at index {self.settings.CAMERA_INDEX}. "
                "Check your camera connection."
            )

        self.log.info(
            f"Camera opened: {self.settings.FRAME_WIDTH}x{self.settings.FRAME_HEIGHT} "
            f"@ {self.settings.FPS_TARGET}fps"
        )
        return self

    def read(self):
        """Returns the latest BGR frame, or None if capture failed."""
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def __exit__(self, *args):
        if self._cap:
            self._cap.release()
            self.log.info("Camera released.")
