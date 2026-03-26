"""
alerts/alert_manager.py
Handles all output: buzzer (GPIO on Pi, sound on PC), file logging.
Uses platform detection so the same code works everywhere.
"""

import logging
import time
import os
from config.settings import Settings
from core.result import MonitorResult


class AlertManager:
    def __init__(self, settings: Settings):
        self.s = settings
        self.log = logging.getLogger(__name__)
        self._buzzer = None
        self._last_alert_time = 0
        self._alert_cooldown  = 3.0  # seconds between repeated alerts

        if settings.ALERT_BUZZER_ENABLED:
            self._init_buzzer()

        if settings.ALERT_LOG_ENABLED:
            os.makedirs(os.path.dirname(settings.ALERT_LOG_PATH), exist_ok=True)

    def evaluate(self, result: MonitorResult):
        alerts = []

        # Priority 1 — Identity (highest — unknown driver overrides everything)
        if result.face_detected and not result.face_verified:
            alerts.append("UNVERIFIED_DRIVER")

        # Priority 2 — Alcohol
        if result.alcohol_alert:
            alerts.append("ALCOHOL")

        # Priority 3 — Drowsiness (only meaningful if verified + sober)
        if result.face_verified and not result.alcohol_alert:
            if result.eyes_closed:  alerts.append("EYES_CLOSED")
            if result.head_nodding: alerts.append("HEAD_NOD")
            if result.yawning:      alerts.append("YAWNING")
            if result.drowsy:       alerts.append("DROWSY")

        if not alerts:
            return

        now = time.time()
        if now - self._last_alert_time < self._alert_cooldown:
            return

        self._last_alert_time = now
        self._trigger_buzzer()

        if self.s.ALERT_LOG_ENABLED:
            self._log_alert(result, alerts)

    # ── Buzzer ────────────────────────────────────────────────────────────────

    def _init_buzzer(self):
        if self.s.PLATFORM == "pi":
            try:
                from gpiozero import Buzzer
                self._buzzer = Buzzer(self.s.ALERT_BUZZER_GPIO_PIN)
                self.log.info(f"GPIO buzzer on pin {self.s.ALERT_BUZZER_GPIO_PIN}")
            except Exception as e:
                self.log.warning(f"GPIO buzzer init failed: {e}")
        else:
            # PC: use system beep or a sound file
            self.log.info("PC mode: alerts will use system beep.")

    def _trigger_buzzer(self):
        if self.s.PLATFORM == "pi" and self._buzzer:
            try:
                self._buzzer.beep(on_time=0.3, off_time=0.1, n=3, background=True)
            except Exception as e:
                self.log.error(f"Buzzer error: {e}")
        else:
            # PC fallback — works on Linux, macOS, Windows
            try:
                import subprocess, sys
                if sys.platform == "darwin":
                    subprocess.Popen(["afplay", "/System/Library/Sounds/Sosumi.aiff"])
                elif sys.platform == "linux":
                    subprocess.Popen(["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"])
                elif sys.platform == "win32":
                    import winsound
                    winsound.Beep(1000, 500)
            except Exception:
                print("\a", end="", flush=True)  # Terminal bell as last resort

    # ── File Logging ─────────────────────────────────────────────────────────

    def _log_alert(self, result: MonitorResult, alerts: list):
        line = (
            f"{time.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Alerts={alerts} | "
            f"EAR={result.ear:.2f} MAR={result.mar:.2f} "
            f"Pitch={result.head_pitch:.1f} "
            f"BAC={result.alcohol_level:.3f} "
            f"FaceID={result.face_id}\n"
        )
        try:
            with open(self.s.ALERT_LOG_PATH, "a") as f:
                f.write(line)
        except Exception as e:
            self.log.error(f"Alert log write failed: {e}")
