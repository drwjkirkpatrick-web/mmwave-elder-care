"""
mmwave_elder_care/sensors/environmental.py — Environmental Sensor Driver
═══════════════════════════════════════════════════════════════════════

PURPOSE
-------
Reads MQ-2 (smoke/LPG), MQ-7 (carbon monoxide), and MQ-5 (natural gas)
sensors via ADC (MCP3008 SPI or ADS1115 I2C). Estimates PPM using
calibration curves and triggers alerts when thresholds are exceeded.

SENSOR DETAILS
--------------
  MQ-2:   Smoke, LPG, Butane, Propane, Methane, Alcohol, Hydrogen
  MQ-7:   Carbon Monoxide (CO) — the most dangerous indoor gas for elderly
  MQ-5:   LPG, Natural gas, Coal gas

PHYSICAL SETUP
--------------
  - MQ sensors need 5V heater power (warm-up 24–48 hours for first use,
    1–2 minutes preheat each session)
  - Sensor analog output → ADC input (MCP3008 CH0–CH7 via SPI, or ADS1115)
  - ADC digital output → Pi SPI/I2C
  - Mount MQ-2/MQ-7 on ceiling 30cm from cooking area (rises with heat)
  - Keep MQ sensors away from direct steam (causes false readings)

ADC SETUP
---------
  MCP3008 (SPI):
    VDD → 3.3V, VREF → 3.3V, AGND → GND
    CLK → GPIO11, DOUT → GPIO9, DIN → GPIO10, CS → GPIO8
    CH0–CH7 → sensor analog outputs
  ADS1115 (I2C):
    VDD → 3.3V, GND → GND, SDA → GPIO2, SCL → GPIO3
    ADDR → GND (0x48)

TEACHING NOTES
--------------
  - MQ sensors are NOT precision instruments. PPM values are estimates
    based on manufacturer datasheets. Use for "detected / not detected"
    rather than exact concentration reporting.
  - The Rs/Ro ratio decreases as gas concentration increases (for most MQ).
  - Calibration: expose sensor to clean air and record Rs (sensor
    resistance). Ro = Rs in clean air. Store Ro per sensor in calibration.
  - We implement ADC abstraction so either MCP3008 or ADS1115 can be used.
═══════════════════════════════════════════════════════════════════════
"""

import asyncio
import math
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import (
    BaseSensor,
    SensorError,
    SensorMetadata,
    SensorReading,
    SensorStatus,
)


class MQSensor(BaseSensor):
    """
    Generic MQ-series gas sensor driver via ADC.

    Usage:
        smoke = MQSensor("smoke", adc_channel=0, sensor_type="mq2")
        await smoke.initialize()
        reading = await smoke.read()
        print(reading.payload["ppm_estimate"])
        await smoke.close()
    """

    # Calibration constants from MQ manufacturer datasheets
    # These are approximate; each sensor batch varies.
    # Format: (a, b) for log(PPM) = a * log(Rs/Ro) + b
    CALIBRATION_CURVES: dict[str, tuple[float, float]] = {
        # MQ-2 curves (from datasheet log-log plot)
        "mq2_smoke": (-0.467, 1.299),    # Smoke
        "mq2_lpg": (-0.318, 1.130),      # LPG
        "mq2_h2": (-0.318, 1.130),       # Hydrogen (similar to LPG)
        # MQ-7 curves
        "mq7_co": (-0.753, 1.587),       # Carbon Monoxide
        # MQ-5 curves
        "mq5_lpg": (-0.318, 1.130),      # LPG
        "mq5_ch4": (-0.345, 1.150),      # Methane
    }

    # Safety thresholds (ppm) — these are conservative for elderly
    SAFETY_THRESHOLDS: dict[str, float] = {
        "smoke": 300.0,      # Visible smoke threshold
        "co": 35.0,          # OSHA 8-hour limit for CO
        "lpg": 1000.0,       # LPG lower explosive limit / 40
        "ch4": 1000.0,       # Natural gas
    }

    def __init__(
        self,
        gas_name: str,          # "smoke", "co", "lpg", "ch4"
        adc_channel: int = 0,
        adc_type: str = "mcp3008",  # "mcp3008" or "ads1115"
        curve_key: Optional[str] = None,
        location: str = "kitchen",
        name: Optional[str] = None,
        ro_resistance: float = 10.0,  # Ro in clean air (kΩ)
        rl_load: float = 10.0,        # Load resistor (kΩ)
        # Improvement 27: Rate-of-change detection
        roc_window_s: float = 300.0,   # 5-minute rolling window
        roc_threshold_ppm_per_min: float = 5.0,  # Alert on sustained rise
        # Improvement 28: Temperature/humidity compensation
        temp_ref_c: float = 20.0,      # Reference temp for calibration
        humid_ref_pct: float = 65.0,   # Reference humidity for calibration
    ) -> None:
        self.gas_name = gas_name
        self.adc_channel = adc_channel
        self.adc_type = adc_type.lower()
        self.curve_key = curve_key or f"mq2_{gas_name}"
        self.ro = ro_resistance
        self.rl = rl_load
        self._adc: Optional[Any] = None
        self._spi: Optional[Any] = None
        # Improvement 27: Rolling PPM history for rate-of-change
        self._ppm_history: deque[tuple[datetime, float]] = deque(maxlen=300)
        self._roc_window_s = roc_window_s
        self._roc_threshold = roc_threshold_ppm_per_min
        # Improvement 28: Compensation parameters
        self._temp_ref = temp_ref_c
        self._humid_ref = humid_ref_pct
        self._ambient_temp_c: Optional[float] = None
        self._ambient_humid_pct: Optional[float] = None

        name = name or f"{gas_name}_sensor"
        metadata = SensorMetadata(
            sensor_type="environmental",
            name=name,
            location=location,
            description=f"MQ-series {gas_name.upper()} sensor on {adc_type} CH{adc_channel}",
            hardware_id=f"{adc_type}_ch{adc_channel}",
            sampling_rate_hz=0.5,
            data_schema={
                "adc_raw": "int",
                "voltage": "float",
                "rs_kohm": "float",
                "ppm_estimate": "float",
                "threshold_ppm": "float",
                "alert_triggered": "bool",
            },
        )
        super().__init__(metadata)

    async def initialize(self) -> None:
        """Initialize ADC hardware connection."""
        try:
            if self.adc_type == "mcp3008":
                self._init_mcp3008()
            elif self.adc_type == "ads1115":
                self._init_ads1115()
            else:
                raise SensorError(f"Unsupported ADC type: {self.adc_type}")
        except SensorError:
            raise
        except Exception as exc:
            raise SensorError(f"Failed to initialize ADC: {exc}")

        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        """Read ADC and compute gas concentration estimate.

        IMPROVEMENTS 27-28:
          27. Rate-of-change detection: tracks PPM slope over a rolling
              window and alerts on sustained upward trends even below
              the absolute threshold.
          28. Temperature/humidity compensation: adjusts Rs based on
              ambient conditions if a DHT22/DHT11 sensor provides data.
        """
        if not self._initialized:
            raise SensorError("MQSensor not initialized")

        try:
            adc_raw = await self._read_adc()
            voltage = (adc_raw / 1023.0) * 3.3 if self.adc_type == "mcp3008" else (adc_raw / 32767.0) * 4.096
            rs = self._calculate_rs(voltage)

            # Improvement 28: Temperature/humidity compensation
            rs = self._apply_compensation(rs)

            ppm = self._calculate_ppm(rs)
            threshold = self.SAFETY_THRESHOLDS.get(self.gas_name, 1000.0)
            alert = ppm >= threshold

            # Improvement 27: Rate-of-change detection
            now = datetime.now(timezone.utc)
            self._ppm_history.append((now, ppm))
            roc_alert, roc_ppm_per_min = self._check_rate_of_change(now)
            if roc_alert and not alert:
                alert = True  # Promote to alert if trend is dangerous

        except Exception as exc:
            self._status = SensorStatus.DEGRADED
            raise SensorError(f"MQ read failed: {exc}")

        reading = SensorReading(
            sensor_type="environmental",
            sensor_name=self.metadata.name,
            confidence=0.85 if alert else 0.6,
            payload={
                "gas_name": self.gas_name,
                "adc_raw": adc_raw,
                "voltage": round(voltage, 3),
                "rs_kohm": round(rs, 2),
                "ppm_estimate": round(ppm, 1),
                "threshold_ppm": threshold,
                "alert_triggered": alert,
                "ro_kohm": self.ro,
                # Improvement 27: Rate-of-change
                "roc_ppm_per_min": round(roc_ppm_per_min, 2),
                "roc_alert": roc_alert,
                # Improvement 28: Compensation
                "compensated": self._ambient_temp_c is not None,
                "ambient_temp_c": self._ambient_temp_c,
                "ambient_humid_pct": self._ambient_humid_pct,
            },
        )
        self._last_reading = reading
        return reading

    async def health_check(self) -> SensorStatus:
        """Check ADC responds with reasonable values."""
        if self._adc is None and self._spi is None:
            return SensorStatus.FAILED
        try:
            raw = await self._read_adc()
            if 0 <= raw <= 1023 if self.adc_type == "mcp3008" else 0 <= raw <= 32767:
                self._status = SensorStatus.HEALTHY
            else:
                self._status = SensorStatus.DEGRADED
        except Exception:
            self._status = SensorStatus.DEGRADED
        return self._status

    async def close(self) -> None:
        """Release ADC resources."""
        if self._spi is not None:
            try:
                import spidev
                self._spi.close()
            except Exception:
                pass
            self._spi = None
        self._adc = None
        self._initialized = False
        self._status = SensorStatus.UNKNOWN

    # ── ADC Hardware Abstraction ─────────────────────────────────────────
    def _init_mcp3008(self) -> None:
        """Initialize MCP3008 via SPI."""
        try:
            import spidev
        except ImportError:
            raise SensorError("spidev not installed. Run: pip install spidev (requires root on Pi)")

        self._spi = spidev.SpiDev()
        self._spi.open(0, 0)  # Bus 0, Device 0
        self._spi.max_speed_hz = 1350000
        self._spi.mode = 0

    def _init_ads1115(self) -> None:
        """Initialize ADS1115 via I2C."""
        try:
            import board
            import busio
            import adafruit_ads1x15.ads1115 as ADS
            from adafruit_ads1x15.analog_in import AnalogIn
        except ImportError:
            raise SensorError(
                "Adafruit ADS1115 library not installed. "
                "Run: pip install adafruit-circuitpython-ads1x15"
            )

        i2c = busio.I2C(board.SCL, board.SDA)
        ads = ADS.ADS1115(i2c)
        self._adc = AnalogIn(ads, self.adc_channel)

    async def _read_adc(self) -> int:
        """Read raw ADC value from configured channel."""
        if self.adc_type == "mcp3008":
            if self._spi is None:
                raise SensorError("MCP3008 SPI not initialized")

            def _read_mcp():
                # MCP3008 single-ended read command for channel
                cmd1 = 0x01 | (0x01 << 7)  # Start bit
                cmd2 = (self.adc_channel & 0x07) << 4
                resp = self._spi.xfer2([cmd1, cmd2, 0x00])
                adc = ((resp[1] & 0x03) << 8) | resp[2]
                return adc

            return await asyncio.to_thread(_read_mcp)

        elif self.adc_type == "ads1115":
            if self._adc is None:
                raise SensorError("ADS1115 not initialized")
            return await asyncio.to_thread(lambda: self._adc.value)

        raise SensorError(f"Unknown ADC type: {self.adc_type}")

    # ── Gas Concentration Math ──────────────────────────────────────────────
    def _calculate_rs(self, vout: float) -> float:
        """
        Calculate sensor resistance Rs from ADC voltage.

        Voltage divider: Vout = Vcc * (Rs / (Rs + RL))
        Solving: Rs = RL * (Vcc / Vout - 1)

        Args:
            vout: Output voltage from sensor (0–3.3V or 0–4.096V)

        Returns:
            Rs in kilo-ohms (kΩ)
        """
        vcc = 3.3 if self.adc_type == "mcp3008" else 4.096
        if vout <= 0.01:
            return float("inf")  # Sensor disconnected or very high resistance
        rs = self.rl * (vcc / vout - 1.0)
        return max(rs, 0.1)

    def _calculate_ppm(self, rs: float) -> float:
        """
        Estimate PPM from Rs using calibration curve.

        log(PPM) = a * log(Rs/Ro) + b
        PPM = 10^(a * log10(Rs/Ro) + b)

        Returns 0 if Rs/Ro is out of curve range.
        """
        if rs <= 0:
            return 0.0

        curve = self.CALIBRATION_CURVES.get(self.curve_key)
        if curve is None:
            # Default linear fallback
            ratio = rs / self.ro
            return max(0.0, (1.0 / ratio - 1.0) * 100.0)

        a, b = curve
        ratio = rs / self.ro
        if ratio <= 0:
            return 0.0

        log_ratio = math.log10(ratio)
        log_ppm = a * log_ratio + b
        ppm = 10 ** log_ppm
        return max(0.0, ppm)


    # ── Improvement 27: Rate-of-Change Detection ───────────────────────────
    def _check_rate_of_change(self, now: datetime) -> tuple[bool, float]:
        """
        Improvement 27: Detect sustained PPM rise even below threshold.

        Gradual CO buildup over hours is as dangerous as a sudden spike.
        We compute the slope (ppm/minute) over the rolling window and
        alert if it consistently exceeds the threshold.

        Teaching notes:
            - Slope = (ppm_now - ppm_oldest) / (time_delta_minutes)
            - We use a simple linear slope, not regression, for speed
            - A rate of 5 ppm/min for CO means 300 ppm/hour — dangerous
        """
        if len(self._ppm_history) < 2:
            return False, 0.0

        # Prune old entries outside the window
        cutoff = now - timedelta(seconds=self._roc_window_s)
        while self._ppm_history and self._ppm_history[0][0] < cutoff:
            self._ppm_history.popleft()

        if len(self._ppm_history) < 2:
            return False, 0.0

        oldest_ts, oldest_ppm = self._ppm_history[0]
        newest_ts, newest_ppm = self._ppm_history[-1]

        time_delta_min = (newest_ts - oldest_ts).total_seconds() / 60.0
        if time_delta_min < 0.1:  # Need at least 6 seconds of data
            return False, 0.0

        slope = (newest_ppm - oldest_ppm) / time_delta_min

        # Alert only on rising trends
        roc_alert = slope >= self._roc_threshold
        return roc_alert, slope

    def update_ambient_conditions(self, temp_c: float, humid_pct: float) -> None:
        """
        Improvement 28: Provide ambient temperature and humidity for
        sensor compensation.

        Call this from a DHT22/DHT11 sensor reading to update the
        compensation parameters. The next read() will use these values.

        Teaching notes:
            - MQ sensor resistance (Rs) varies with temperature and humidity
            - The datasheet provides a compensation curve (usually Rs/Ro
              vs temperature at constant gas concentration)
            - We use a simplified linear approximation
        """
        self._ambient_temp_c = temp_c
        self._ambient_humid_pct = humid_pct

    # ── Improvement 28: Temperature/Humidity Compensation ──────────────────
    def _apply_compensation(self, rs: float) -> float:
        """
        Improvement 28: Compensate Rs for ambient temperature/humidity.

        MQ sensor resistance changes with temperature and humidity.
        The datasheet provides compensation curves; we use a simplified
        linear model based on the reference calibration conditions.

        Formula (simplified):
            Rs_compensated = Rs * (1 + alpha * (T - T_ref) + beta * (H - H_ref))

        Where:
            alpha ≈ -0.005 per °C (Rs decreases with temperature)
            beta  ≈ -0.003 per %RH (Rs decreases with humidity)

        If no ambient data is available, returns Rs unchanged.

        Teaching notes:
            - This is a first-order approximation; real MQ compensation
              curves are non-linear and gas-specific
            - For production: use the datasheet's temperature compensation
              graph for each specific gas
            - DHT22 provides ±0.5°C and ±2%RH accuracy — adequate
        """
        if self._ambient_temp_c is None or self._ambient_humid_pct is None:
            return rs  # No ambient data — no compensation

        alpha = -0.005  # per °C
        beta = -0.003   # per %RH

        temp_factor = 1.0 + alpha * (self._ambient_temp_c - self._temp_ref)
        humid_factor = 1.0 + beta * (self._ambient_humid_pct - self._humid_ref)

        compensation = temp_factor * humid_factor
        return rs * compensation


class MockMQSensor(MQSensor):
    """Simulated MQ sensor for testing without hardware."""

    def __init__(self, gas_name: str, mock_ppm: float = 0.0, mock_adc: int = 512, **kwargs) -> None:
        super().__init__(gas_name, **kwargs)
        self._mock_ppm = mock_ppm
        self._mock_adc = mock_adc

    async def initialize(self) -> None:
        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        adc_raw = self._mock_adc
        voltage = (adc_raw / 1023.0) * 3.3
        rs = self._calculate_rs(voltage)
        rs = self._apply_compensation(rs)
        ppm = self._mock_ppm
        threshold = self.SAFETY_THRESHOLDS.get(self.gas_name, 1000.0)
        alert = ppm >= threshold

        # Improvement 27: Rate-of-change (mock: no trend in mock mode)
        roc_alert = False
        roc_ppm_per_min = 0.0

        return SensorReading(
            sensor_type="environmental",
            sensor_name=self.metadata.name,
            confidence=0.85 if alert else 0.6,
            payload={
                "gas_name": self.gas_name,
                "adc_raw": adc_raw,
                "voltage": round(voltage, 3),
                "rs_kohm": round(rs, 2),
                "ppm_estimate": round(ppm, 1),
                "threshold_ppm": threshold,
                "alert_triggered": alert,
                "ro_kohm": self.ro,
                "roc_ppm_per_min": roc_ppm_per_min,
                "roc_alert": roc_alert,
                "compensated": self._ambient_temp_c is not None,
                "ambient_temp_c": self._ambient_temp_c,
                "ambient_humid_pct": self._ambient_humid_pct,
            },
        )

    async def health_check(self) -> SensorStatus:
        return self._status

    async def close(self) -> None:
        self._initialized = False
        self._status = SensorStatus.UNKNOWN
