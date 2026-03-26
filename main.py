"""
Driver Monitor System — Main Entry Point
Runs identically on PC and Raspberry Pi.
"""

import cv2
import time
import logging
from config.settings import Settings
from core.camera import Camera
from core.pipeline import MonitoringPipeline
from alerts.alert_manager import AlertManager
from utils.logger import setup_logger


def main():
    setup_logger()
    log = logging.getLogger(__name__)
    settings = Settings()

    log.info("=== Driver Monitor System Starting ===")
    log.info(f"Platform: {settings.PLATFORM}")

    camera = Camera(settings)
    pipeline = MonitoringPipeline(settings)
    alert_manager = AlertManager(settings)

    log.info("All modules loaded. Starting monitoring loop...")

    try:
        with camera:
            while True:
                frame = camera.read()
                if frame is None:
                    log.warning("Empty frame received, skipping.")
                    time.sleep(0.05)
                    continue

                result = pipeline.process(frame)
                alert_manager.evaluate(result)

                # Optional: display feed (works on both PC and Pi with display)
                if settings.SHOW_FEED:
                    annotated = result.annotated_frame
                    cv2.imshow("Driver Monitor", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        log.info("Quit signal received.")
                        break

    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        cv2.destroyAllWindows()
        log.info("System shut down cleanly.")


if __name__ == "__main__":
    main()
