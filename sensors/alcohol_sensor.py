"""
sensors/alcohol_sensor.py
── PLUGIN SLOT ──────────────────────────────────────────────────────────────
Alcohol sensor integration. Currently a safe stub.

When you acquire your sensor (e.g. MQ-3 via GPIO or USB serial):
  1. Set ALCOHOL_SENSOR_ENABLED = True in config/settings.py
  2. Fill in _read_gpio() or _read_serial() below depending on your hardware
  3. Done — the rest of the system will pick it up automatically.

Supports two hardware paths (auto-selected by platform):
  • Pi  → GPIO/ADC (RPi.GPIO or gpiozero + MCP3008 ADC)
  • PC  → USB serial (e.g. Arduino reading MQ-3, sending values over serial)
"""

import logging
from config.settings import Settings
from core.result import MonitorResult
from sensors.base_sensor import BaseSensor


class AlcoholSensor(BaseSensor):
    def __init__(self, settings: Settings):
        self.s = settings
        self.log = logging.getLogger(__name__)
        self._serial_conn = None
        self._gpio_ready  = False

        if not self.s.ALCOHOL_SENSOR_ENABLED:
            self.log.info("Alcohol sensor disabled in settings.")
            return

        if self.s.PLATFORM == "pi":
            self._init_gpio()
        else:
            self._init_serial()

    # ── Availability ──────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        if not self.s.ALCOHOL_SENSOR_ENABLED:
            return False
        if self.s.PLATFORM == "pi":
            return self._gpio_ready
        return self._serial_conn is not None

    # ── Read ──────────────────────────────────────────────────────────────────

    def read(self, result: MonitorResult) -> MonitorResult:
        if not self.is_available():
            return result

        try:
            if self.s.PLATFORM == "pi":
                level = self._read_gpio()
            else:
                level = self._read_serial()

            result.alcohol_level = level
            result.alcohol_alert = level >= self.s.ALCOHOL_THRESHOLD

            if result.alcohol_alert:
                self.log.warning(f"Alcohol alert! Level={level:.3f}")
        except Exception as e:
            self.log.error(f"Alcohol sensor read error: {e}")

        return result

    # ── Hardware init ─────────────────────────────────────────────────────────

    def _init_gpio(self):
        """
        TODO: Initialise GPIO + ADC for MQ-3 on Pi.
        Example using gpiozero + MCP3008:
            from gpiozero import MCP3008
            self._adc = MCP3008(channel=0)
            self._gpio_ready = True
        """
        self.log.info("GPIO alcohol sensor init — implement _init_gpio()")

    def _init_serial(self):
        """
        TODO: Open serial port for USB alcohol sensor on PC.
        Example:
            import serial
            self._serial_conn = serial.Serial(self.s.ALCOHOL_SERIAL_PORT, 9600, timeout=1)
        """
        self.log.info("Serial alcohol sensor init — implement _init_serial()")

    # ── Hardware read ─────────────────────────────────────────────────────────

    def _read_gpio(self) -> float:
        """
        TODO: Read from ADC and return normalised float 0.0–1.0.
        Example:
            return self._adc.value  # gpiozero returns 0.0–1.0 automatically
        """
        return 0.0  # stub

    def _read_serial(self) -> float:
        """
        TODO: Read a line from serial and parse the float value.
        Example:
            line = self._serial_conn.readline().decode().strip()
            return float(line)
        """
        return 0.0  # stub
