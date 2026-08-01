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
    ) -> None:
        self.gas_name = gas_name
        self.adc_channel = adc_channel
        self.adc_type = adc_type.lower()
        self.curve_key = curve_key or f"mq2_{gas_name}"
        self.ro = ro_resistance
        self.rl = rl_load
        self._adc: Optional[Any] = None
        self._spi: Optional[Any] = None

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
        """Read ADC and compute gas concentration estimate."""
        if not self._initialized:
            raise SensorError("MQSensor not initialized")

        try:
            adc_raw = await self._read_adc()
            voltage = (adc_raw / 1023.0) * 3.3 if self.adc_type == "mcp3008" else (adc_raw / 32767.0) * 4.096
            rs = self._calculate_rs(voltage)
            ppm = self._calculate_ppm(rs)
            threshold = self.SAFETY_THRESHOLDS.get(self.gas_name, 1000.0)
            alert = ppm >= threshold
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
        ppm = self._mock_ppm
        threshold = self.SAFETY_THRESHOLDS.get(self.gas_name, 1000.0)
        alert = ppm >= threshold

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
            },
        )

    async def health_check(self) -> SensorStatus:
        return self._status

    async def close(self) -> None:
        self._initialized = False
        self._status = SensorStatus.UNKNOWN
