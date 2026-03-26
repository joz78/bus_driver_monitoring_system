"""
sensors/base_sensor.py
Abstract base class. Every sensor (alcohol, GPS, heart rate, etc.) must implement this.
This guarantees the pipeline never needs to change when you add new sensors.
"""

from abc import ABC, abstractmethod
from core.result import MonitorResult


class BaseSensor(ABC):
    """
    Implement this interface for any new sensor.
    Steps to add a new sensor:
      1. Create sensors/your_sensor.py and subclass BaseSensor
      2. Implement is_available() and read()
      3. Register it in SensorManager.__init__()
      4. Add its settings to config/settings.py
      That's it — no other file needs to change.
    """

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the hardware/driver is ready."""
        ...

    @abstractmethod
    def read(self, result: MonitorResult) -> MonitorResult:
        """Read from the sensor, update result, return it."""
        ...
