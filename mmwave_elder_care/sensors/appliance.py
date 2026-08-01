"""
mmwave_elder_care/sensors/appliance.py — Appliance Monitor Framework
═══════════════════════════════════════════════════════════════════

PURPOSE
-------
Generic appliance state machine that tracks on/off state, duration,
power/current draw, and temperature. Supports induction stove timeout,
oven over-temperature, and any other appliance with power/temperature
monitoring.

The framework is extensible: each appliance type registers its own
timeout rules, temperature limits, and alert conditions. All events are
written to the database for audit and family notification.

PHYSICAL SETUP
--------------
  - Induction stove: SCT-013 current clamp on power cable → ADC
  - Oven: MAX6675/MAX31855 thermocouple → SPI
  - Gas stove: MQ-5 sensor already covered in environmental.py
  - Appliance ON detection: current > threshold OR temperature rising

TEACHING NOTES
--------------
  - Appliances are state machines with transitions: OFF → ON → ALERT → OFF
  - The `turned_on_at` timestamp is set when current first exceeds threshold
  - Timeout alert fires when (now - turned_on_at) > timeout_minutes
  - Over-temperature alert fires when temp > max_temp_celsius
  - We use ADC for current (non-invasive) and SPI for temperature
═══════════════════════════════════════════════════════════════════
"""

import asyncio
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import (
    BaseSensor,
    SensorError,
    SensorMetadata,
    SensorReading,
    SensorStatus,
    Severity,
)


@dataclass
class ApplianceState:
    """Mutable runtime state for an appliance."""
    appliance_type: str
    name: str
    state: str = "off"  # off, on, fault
    turned_on_at: Optional[datetime] = None
    turned_off_at: Optional[datetime] = None
    current_temp_c: Optional[float] = None
    max_temp_seen_c: Optional[float] = None
    current_amps: Optional[float] = None
    timeout_minutes: int = 30
    max_temp_c: float = 250.0
    alert_triggered: bool = False
    alert_reason: Optional[str] = None
    # Improvement 29: Progressive timeout warning tracking
    fifty_pct_warned: bool = False
    seventyfive_pct_warned: bool = False
    # Improvement 30: Temperature rate-of-change tracking
    temp_history: list[tuple[datetime, float]] = field(default_factory=list)
    roc_alert_sent: bool = False


class ApplianceMonitor(BaseSensor):
    """
    Generic appliance monitor using current clamp + thermocouple.

    Usage:
        stove = ApplianceMonitor(
            appliance_type="induction_stove",
            name="kitchen_stove",
            current_adc_channel=3,
            temp_spi_bus=0, temp_spi_device=0,
            timeout_minutes=30, max_temp_c=250.0,
        )
        await stove.initialize()
        reading = await stove.read()
        await stove.close()
    """

    # SCT-013 current clamp constants
    SCT_TURNS: int = 2000       # SCT-013-020 has 2000 turns
    BURDEN_RESISTOR_OHM: float = 100.0
    ADC_REF_VOLTAGE: float = 3.3
    ADC_RESOLUTION: int = 1023

    def __init__(
        self,
        appliance_type: str,
        name: str,
        location: str = "kitchen",
        current_adc_channel: Optional[int] = None,
        current_adc_type: str = "mcp3008",
        temp_spi_bus: Optional[int] = None,
        temp_spi_device: Optional[int] = None,
        timeout_minutes: int = 30,
        max_temp_c: float = 250.0,
        current_threshold_amps: float = 0.5,
    ) -> None:
        self.appliance_type = appliance_type
        self.current_adc_channel = current_adc_channel
        self.current_adc_type = current_adc_type.lower()
        self.temp_spi_bus = temp_spi_bus
        self.temp_spi_device = temp_spi_device
        self.timeout_minutes = timeout_minutes
        self.max_temp_c = max_temp_c
        self.current_threshold_amps = current_threshold_amps

        self._state = ApplianceState(
            appliance_type=appliance_type,
            name=name,
            timeout_minutes=timeout_minutes,
            max_temp_c=max_temp_c,
        )
        self._spi: Optional[Any] = None
        self._current_adc: Optional[Any] = None
        self._last_reading_time: Optional[datetime] = None

        metadata = SensorMetadata(
            sensor_type="appliance",
            name=name,
            location=location,
            description=f"{appliance_type} monitor (current+temp)",
            hardware_id=f"adc{current_adc_channel}_spi{temp_spi_bus}.{temp_spi_device}",
            sampling_rate_hz=0.2,  # Once every 5 seconds
            data_schema={
                "state": "str",
                "current_amps": "float",
                "temp_c": "float",
                "duration_minutes": "float",
                "timeout_alert": "bool",
                "overtemp_alert": "bool",
            },
        )
        super().__init__(metadata)

    async def initialize(self) -> None:
        """Initialize current ADC and/or thermocouple SPI."""
        try:
            if self.current_adc_channel is not None:
                self._init_current_adc()
            if self.temp_spi_bus is not None and self.temp_spi_device is not None:
                self._init_thermocouple()
        except Exception as exc:
            raise SensorError(f"Appliance monitor init failed: {exc}")

        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        """Read current and temperature, update state machine."""
        if not self._initialized:
            raise SensorError("ApplianceMonitor not initialized")

        now = datetime.now(timezone.utc)
        current_amps: Optional[float] = None
        temp_c: Optional[float] = None

        # Read current
        if self.current_adc_channel is not None:
            try:
                current_amps = await self._read_current()
            except Exception as exc:
                self._status = SensorStatus.DEGRADED
                current_amps = None

        # Read temperature
        if self.temp_spi_bus is not None:
            try:
                temp_c = await self._read_thermocouple()
            except Exception as exc:
                self._status = SensorStatus.DEGRADED
                temp_c = None

        # Update state machine
        state_result = self._update_state(now, current_amps, temp_c)
        self._last_reading_time = now

        reading = SensorReading(
            sensor_type="appliance",
            sensor_name=self.metadata.name,
            confidence=1.0,
            payload=state_result,
        )
        self._last_reading = reading
        return reading

    async def health_check(self) -> SensorStatus:
        """Verify all connected hardware is responsive."""
        if self._spi is None and self._current_adc is None:
            return SensorStatus.FAILED
        # Quick reads to verify
        try:
            if self.current_adc_channel is not None:
                await self._read_current()
            if self.temp_spi_bus is not None:
                await self._read_thermocouple()
            self._status = SensorStatus.HEALTHY
        except Exception:
            self._status = SensorStatus.DEGRADED
        return self._status

    async def close(self) -> None:
        """Release hardware resources."""
        if self._spi is not None:
            try:
                self._spi.close()
            except Exception:
                pass
            self._spi = None
        self._current_adc = None
        self._initialized = False
        self._status = SensorStatus.UNKNOWN

    # ── State Machine ────────────────────────────────────────────────────
    def _update_state(
        self,
        now: datetime,
        current_amps: Optional[float],
        temp_c: Optional[float],
    ) -> dict[str, Any]:
        """
        Update appliance state based on sensor readings.

        IMPROVEMENTS 29-30:
          29. Progressive timeout warnings at 50% and 75% of timeout
          30. Temperature rate-of-change (dT/dt) for fire pre-detection

        Returns payload dict for SensorReading.
        """
        state = self._state

        # Determine if appliance is ON
        is_on = False
        if current_amps is not None and current_amps >= self.current_threshold_amps:
            is_on = True
        if temp_c is not None:
            # Track max temp
            if state.max_temp_seen_c is None or temp_c > state.max_temp_seen_c:
                state.max_temp_seen_c = temp_c
            state.current_temp_c = temp_c
            # Temperature rising rapidly can also indicate ON
            # (handled by current detection primarily)

        # State transitions
        if state.state == "off" and is_on:
            state.state = "on"
            state.turned_on_at = now
            state.turned_off_at = None
            state.alert_triggered = False
            state.alert_reason = None
            # Improvement 29: Reset progressive warning flags
            state.fifty_pct_warned = False
            state.seventyfive_pct_warned = False
            # Improvement 30: Clear temperature history
            state.temp_history.clear()
            state.roc_alert_sent = False

        elif state.state == "on" and not is_on:
            state.state = "off"
            state.turned_off_at = now
            state.turned_on_at = None
            state.fifty_pct_warned = False
            state.seventyfive_pct_warned = False
            state.temp_history.clear()
            state.roc_alert_sent = False

        # Duration calculation
        duration_minutes = 0.0
        if state.state == "on" and state.turned_on_at is not None:
            duration_minutes = (now - state.turned_on_at).total_seconds() / 60.0

        # ── Improvement 29: Progressive timeout warnings ───────────────────
        # Fire alerts at 100% only in v0.1; now warn at 50% and 75% too
        # so family can call and remind before it becomes dangerous
        fifty_pct_alert = False
        seventyfive_pct_alert = False
        timeout_alert = False

        if state.state == "on":
            pct = duration_minutes / state.timeout_minutes if state.timeout_minutes > 0 else 0

            if pct >= 0.5 and not state.fifty_pct_warned:
                fifty_pct_alert = True
                state.fifty_pct_warned = True

            if pct >= 0.75 and not state.seventyfive_pct_warned:
                seventyfive_pct_alert = True
                state.seventyfive_pct_warned = True

            if duration_minutes >= state.timeout_minutes:
                if not state.alert_triggered:
                    timeout_alert = True
                    state.alert_triggered = True
                    state.alert_reason = "timeout"

        # ── Improvement 30: Temperature rate-of-change for fire pre-detection ─
        # Detect rapid temperature rise (dT/dt > threshold) as a pre-ignition
        # indicator, alerting before the absolute temperature threshold.
        #
        # Teaching: dT/dt > 10°C/min is a common fire-detection criterion
        # (heat detector rate-of-rise standard: NFPA 72)
        roc_alert = False
        roc_rate_per_min = 0.0
        ROC_THRESHOLD_C_PER_MIN: float = 10.0  # NFPA 72 rate-of-rise standard
        ROC_WINDOW_S: float = 60.0  # 1-minute window

        if temp_c is not None and state.state == "on":
            state.temp_history.append((now, temp_c))

            # Prune entries outside the window
            cutoff = now - timedelta(seconds=ROC_WINDOW_S)
            state.temp_history = [
                (ts, t) for ts, t in state.temp_history if ts >= cutoff
            ]

            # Compute slope if we have enough data
            if len(state.temp_history) >= 2:
                oldest_ts, oldest_temp = state.temp_history[0]
                newest_ts, newest_temp = state.temp_history[-1]
                time_delta_min = (newest_ts - oldest_ts).total_seconds() / 60.0

                if time_delta_min >= 0.1:  # At least 6 seconds
                    roc_rate_per_min = (newest_temp - oldest_temp) / time_delta_min
                    if roc_rate_per_min >= ROC_THRESHOLD_C_PER_MIN and not state.roc_alert_sent:
                        roc_alert = True
                        state.roc_alert_sent = True
                        if not state.alert_triggered:
                            state.alert_triggered = True
                            state.alert_reason = "rapid_temp_rise"

        # Over-temperature check (original, retained)
        overtemp_alert = False
        if temp_c is not None and temp_c >= state.max_temp_c:
            if not state.alert_triggered:
                overtemp_alert = True
                state.alert_triggered = True
                state.alert_reason = "overtemperature"

        state.current_amps = current_amps

        return {
            "appliance_type": state.appliance_type,
            "name": state.name,
            "state": state.state,
            "current_amps": round(current_amps, 3) if current_amps is not None else None,
            "temp_c": round(temp_c, 1) if temp_c is not None else None,
            "max_temp_seen_c": round(state.max_temp_seen_c, 1) if state.max_temp_seen_c is not None else None,
            "duration_minutes": round(duration_minutes, 1),
            "timeout_minutes": state.timeout_minutes,
            "timeout_alert": timeout_alert,
            "overtemp_alert": overtemp_alert,
            "alert_reason": state.alert_reason,
            # Improvement 29: Progressive warnings
            "fifty_pct_warning": fifty_pct_alert,
            "seventyfive_pct_warning": seventyfive_pct_alert,
            # Improvement 30: Rate-of-change
            "roc_alert": roc_alert,
            "roc_rate_c_per_min": round(roc_rate_per_min, 2),
        }

    # ── Hardware Abstraction: Current Clamp ──────────────────────────────
    def _init_current_adc(self) -> None:
        """Initialize ADC for current clamp reading."""
        try:
            import spidev
        except ImportError:
            raise SensorError("spidev not installed")

        self._current_adc = spidev.SpiDev()
        self._current_adc.open(0, 0)
        self._current_adc.max_speed_hz = 1350000

    async def _read_current(self) -> float:
        """Read SCT-013 current clamp and convert to amps RMS."""
        if self._current_adc is None:
            raise SensorError("Current ADC not initialized")

        def _sample():
            # Take multiple samples to estimate RMS
            samples = []
            for _ in range(100):  # ~1 mains cycle at 50/60 Hz
                cmd1 = 0x01 | (0x01 << 7)
                cmd2 = (self.current_adc_channel & 0x07) << 4
                resp = self._current_adc.xfer2([cmd1, cmd2, 0x00])
                adc = ((resp[1] & 0x03) << 8) | resp[2]
                samples.append(adc)

            # Calculate DC offset (midpoint)
            mid = sum(samples) / len(samples)
            # RMS of AC component
            ac_rms = math.sqrt(sum((s - mid) ** 2 for s in samples) / len(samples))
            # Convert to voltage
            v_rms = (ac_rms / self.ADC_RESOLUTION) * self.ADC_REF_VOLTAGE
            # Convert to current: I = V / (R_burden * turns_ratio)
            amps = v_rms / (self.BURDEN_RESISTOR_OHM / self.SCT_TURNS)
            return abs(amps)

        return await asyncio.to_thread(_sample)

    # ── Hardware Abstraction: Thermocouple ──────────────────────────────
    def _init_thermocouple(self) -> None:
        """Initialize MAX6675 thermocouple amplifier via SPI."""
        try:
            import spidev
        except ImportError:
            raise SensorError("spidev not installed")

        self._spi = spidev.SpiDev()
        self._spi.open(self.temp_spi_bus, self.temp_spi_device)
        self._spi.max_speed_hz = 4000000
        self._spi.mode = 0

    async def _read_thermocouple(self) -> float:
        """Read MAX6675 K-type thermocouple temperature in Celsius."""
        if self._spi is None:
            raise SensorError("Thermocouple SPI not initialized")

        def _read():
            raw = self._spi.xfer2([0x00, 0x00])
            # MAX6675 returns 16 bits
            # Bit 15: dummy, Bit 14-3: temperature * 0.25°C, Bit 2: input open, Bits 1-0: low
            value = (raw[0] << 8) | raw[1]
            if value & 0x04:  # Thermocouple open
                raise SensorError("Thermocouple open circuit")
            temp = (value >> 3) * 0.25
            return temp

        return await asyncio.to_thread(_read)


class MockApplianceMonitor(ApplianceMonitor):
    """Simulated appliance monitor for testing."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._mock_current = kwargs.get("mock_current", 0.0)
        self._mock_temp = kwargs.get("mock_temp", 25.0)

    async def initialize(self) -> None:
        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        now = datetime.now(timezone.utc)
        result = self._update_state(now, self._mock_current, self._mock_temp)
        return SensorReading(
            sensor_type="appliance",
            sensor_name=self.metadata.name,
            confidence=1.0,
            payload=result,
        )

    async def health_check(self) -> SensorStatus:
        return self._status

    async def close(self) -> None:
        self._initialized = False
        self._status = SensorStatus.UNKNOWN
