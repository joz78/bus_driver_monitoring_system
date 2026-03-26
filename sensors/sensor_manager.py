"""
sensors/sensor_manager.py
Registers all sensors and calls them in order.
To add a new sensor: import it and append to self._sensors.
"""

import logging
from config.settings import Settings
from core.result import MonitorResult
from sensors.alcohol_sensor import AlcoholSensor
# Future: from sensors.gps_sensor import GpsSensor
# Future: from sensors.heart_rate_sensor import HeartRateSensor


class SensorManager:
    def __init__(self, settings: Settings):
        self.log = logging.getLogger(__name__)
        self._sensors = [
            AlcoholSensor(settings),
            # Add more sensors here as you acquire them
        ]
        active = [s.__class__.__name__ for s in self._sensors if s.is_available()]
        self.log.info(f"Active sensors: {active or ['none']}")

    def read(self, result: MonitorResult) -> MonitorResult:
        for sensor in self._sensors:
            if sensor.is_available():
                result = sensor.read(result)
        return result
