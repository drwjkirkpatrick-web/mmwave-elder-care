"""
mmwave_elder_care/sensors/base.py — Abstract Sensor Interface
═══════════════════════════════════════════════════════════════

PURPOSE
-------
Defines the contract every sensor driver must fulfill. This enables:
  - Swapping sensor hardware without changing fusion/AI code
  - Mock sensors for unit testing (no Pi hardware required)
  - Uniform lifecycle: initialize → read → health_check → close

DESIGN DECISIONS
----------------
  1. Async interface — sensor I/O (serial, I2C, SPI) should not block.
  2. Dataclass for readings — self-documenting, immutable, serializable.
  3. Health status enum — standardizes "healthy", "degraded", "failed".
  4. Optional hardware dependency injection — allows mock/testing.

TEACHING NOTES
--------------
  - In Python, `ABC` + `@abstractmethod` enforces that subclasses implement
    all required methods. If you forget, instantiation raises TypeError.
  - The `SensorReading` dataclass is JSON-serializable (use asdict() for DB).
  - `sensor_metadata` returns static info; `read()` returns live data.
═══════════════════════════════════════════════════════════════
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


class SensorStatus(str, Enum):
    """Standardized sensor health status."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    """Alert severity levels used across all sensors."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


@dataclass(frozen=True)
class SensorReading:
    """
    Immutable snapshot from any sensor.

    All sensors produce this uniform shape, with sensor-specific data
    stored in the `payload` dict. This lets the AI fusion layer treat
    every sensor uniformly.
    """
    sensor_type: str                    # e.g. "mmwave", "acoustic", "smoke"
    sensor_name: str                    # human-readable label
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    confidence: float = 1.0             # 0.0–1.0, sensor's own certainty
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict (for JSON / database)."""
        return {
            "sensor_type": self.sensor_type,
            "sensor_name": self.sensor_name,
            "timestamp": self.timestamp.isoformat(),
            "confidence": self.confidence,
            "payload": self.payload,
        }


@dataclass
class SensorMetadata:
    """Static information about a sensor (does not change at runtime)."""
    sensor_type: str
    name: str
    location: str
    description: str = ""
    hardware_id: Optional[str] = None   # serial number, I2C addr, etc.
    sampling_rate_hz: float = 1.0
    data_schema: dict[str, str] = field(default_factory=dict)
        # e.g. {"distance_m": "float", "velocity_ms": "float"}


class BaseSensor(ABC):
    """
    Abstract base class for all sensor drivers.

    Every sensor — mmWave, microphone, MQ-2, SCT-013, MAX6675 —
    must implement these methods. The SensorManager (prompt 26)
    calls them uniformly without knowing which sensor is which.
    """

    def __init__(self, metadata: SensorMetadata) -> None:
        self.metadata = metadata
        self._status: SensorStatus = SensorStatus.UNKNOWN
        self._last_reading: Optional[SensorReading] = None
        self._initialized: bool = False

    @property
    def status(self) -> SensorStatus:
        return self._status

    @property
    def last_reading(self) -> Optional[SensorReading]:
        return self._last_reading

    @abstractmethod
    async def initialize(self) -> None:
        """
        Open hardware connections, configure registers, etc.
        Must be called before read(). Should set _status.
        """
        ...

    @abstractmethod
    async def read(self) -> SensorReading:
        """
        Acquire one reading from the sensor.

        Returns:
            SensorReading with timestamp and payload.
        Raises:
            SensorError if hardware read fails.
        """
        ...

    @abstractmethod
    async def health_check(self) -> SensorStatus:
        """
        Verify sensor is responding correctly.

        Returns:
            SensorStatus (may downgrade from HEALTHY to DEGRADED).
        """
        ...

    @abstractmethod
    async def close(self) -> None:
        """
        Release hardware resources (close serial port, etc.).
        Safe to call multiple times.
        """
        ...

    def get_metadata(self) -> SensorMetadata:
        """Return static sensor metadata."""
        return self.metadata


class SensorError(Exception):
    """Raised when a sensor read or initialization fails."""
    pass


class SensorTimeoutError(SensorError):
    """Raised when a sensor does not respond within expected time."""
    pass


# ── Mock Sensor Implementation (for testing) ────────────────────────────────
class MockSensor(BaseSensor):
    """
    Simulated sensor for unit testing and CI pipelines.

    Generates deterministic readings based on a scenario function.
    No hardware required — runs on any machine.
    """

    def __init__(
        self,
        metadata: SensorMetadata,
        scenario_fn: Optional[Any] = None,
    ) -> None:
        super().__init__(metadata)
        self._scenario_fn = scenario_fn
        self._call_count = 0

    async def initialize(self) -> None:
        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        if not self._initialized:
            raise SensorError("MockSensor not initialized")
        self._call_count += 1

        if self._scenario_fn:
            payload = self._scenario_fn(self._call_count)
        else:
            payload = {"mock_value": self._call_count}

        reading = SensorReading(
            sensor_type=self.metadata.sensor_type,
            sensor_name=self.metadata.name,
            confidence=1.0,
            payload=payload,
        )
        self._last_reading = reading
        return reading

    async def health_check(self) -> SensorStatus:
        return self._status

    async def close(self) -> None:
        self._initialized = False
        self._status = SensorStatus.UNKNOWN
