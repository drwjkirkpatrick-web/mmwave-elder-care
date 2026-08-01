"""
mmwave_elder_care/sensors/mmwave.py — mmWave Radar Driver
══════════════════════════════════════════════════════════

PURPOSE
-------
Reads UART data from HLK-LD2410B / HLK-LD2450 mmWave radar modules,
parses binary frames, and produces SensorReading objects with distance,
velocity, presence, and (for LD2450) 2D position data.

SUPPORTED MODULES
-----------------
  - HLK-LD2410B: presence detection, distance, velocity (1 target)
    UART: 115200 baud, binary frames starting with 0xF4 0xF3 0xF2 0xF1
  - HLK-LD2450: 2D position tracking (up to 3 targets)
    UART: 115200 baud, binary frames starting with 0xAA 0xFF

PHYSICAL SETUP
--------------
  - Connect VCC (3.3V or 5V per module spec), GND, TX, RX to Pi UART or USB-TTL
  - LD2410B typical: VCC=5V, TX→Pi RX (GPIO15), RX→Pi TX (GPIO14)
  - Use /dev/ttyUSB0 for USB-to-TTL adapter, /dev/ttyAMA0 for Pi GPIO UART
  - Enable serial port: `raspi-config` → Interfacing Options → Serial → No login shell

TEACHING NOTES
--------------
  - mmWave radar measures doppler shift and time-of-flight — no light needed.
  - LD2410B reports presence, distance (cm), and velocity (cm/s).
  - LD2450 reports X/Y coordinates (cm) for up to 3 targets simultaneously.
  - Data is NOT image/video — just numeric telemetry. Privacy-preserving.
  - `pyserial` is used for cross-platform UART; `asyncio.to_thread` wraps
    blocking serial reads so the async event loop isn't blocked.
══════════════════════════════════════════════════════════
"""

import asyncio
import struct
from datetime import datetime, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import (
    BaseSensor,
    SensorError,
    SensorMetadata,
    SensorReading,
    SensorStatus,
    SensorTimeoutError,
)


# ── LD2410B Protocol Constants ────────────────────────────────────────────
LD2410B_HEADER = bytes([0xF4, 0xF3, 0xF2, 0xF1])
LD2410B_FOOTER = bytes([0xF8, 0xF7, 0xF6, 0xF5])

# ── LD2450 Protocol Constants ─────────────────────────────────────────────
LD2450_HEADER = bytes([0xAA, 0xFF])
LD2450_FRAME_LEN = 30  # bytes per target frame


class MMWaveSensor(BaseSensor):
    """
    mmWave radar sensor driver for HLK-LD2410B and HLK-LD2450.

    Usage:
        sensor = MMWaveSensor(port="/dev/ttyUSB0", model="ld2410b")
        await sensor.initialize()
        reading = await sensor.read()
        await sensor.close()
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud_rate: int = 115200,
        model: str = "ld2410b",
        location: str = "living_room",
        name: str = "mmwave_primary",
    ) -> None:
        self.port = port
        self.baud_rate = baud_rate
        self.model = model.lower()
        metadata = SensorMetadata(
            sensor_type="mmwave",
            name=name,
            location=location,
            description=f"HLK-{model.upper()} mmWave radar",
            hardware_id=port,
            sampling_rate_hz=10.0,
            data_schema={
                "presence": "bool",
                "distance_m": "float",
                "velocity_ms": "float",
                "signal_strength": "int",
                "target_count": "int",
                "targets": "list[dict]",  # x, y, speed, resolution for LD2450
            },
        )
        super().__init__(metadata)
        self._serial: Optional[Any] = None
        self._frame_buffer = bytearray()

    async def initialize(self) -> None:
        """Open serial port and configure module."""
        try:
            import serial
        except ImportError:
            raise SensorError(
                "pyserial not installed. Run: pip install pyserial"
            )

        def _open():
            s = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=1.0,
            )
            s.flushInput()
            return s

        try:
            self._serial = await asyncio.to_thread(_open)
        except Exception as exc:
            raise SensorError(f"Failed to open {self.port}: {exc}")

        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        """Read and parse one frame from the mmWave module."""
        if not self._initialized or self._serial is None:
            raise SensorError("MMWaveSensor not initialized")

        try:
            if self.model == "ld2410b":
                payload = await self._read_ld2410b_frame()
            elif self.model == "ld2450":
                payload = await self._read_ld2450_frame()
            else:
                raise SensorError(f"Unsupported mmWave model: {self.model}")
        except SensorTimeoutError:
            self._status = SensorStatus.DEGRADED
            raise
        except Exception as exc:
            self._status = SensorStatus.FAILED
            raise SensorError(f"mmWave read failed: {exc}")

        reading = SensorReading(
            sensor_type="mmwave",
            sensor_name=self.metadata.name,
            confidence=payload.get("signal_strength", 100) / 100.0,
            payload=payload,
        )
        self._last_reading = reading
        return reading

    async def health_check(self) -> SensorStatus:
        """Verify UART is responsive."""
        if self._serial is None:
            return SensorStatus.FAILED
        try:
            # Try a non-blocking check by seeing if bytes are available
            import serial
            if isinstance(self._serial, serial.Serial):
                available = self._serial.in_waiting
                if available >= 0:
                    self._status = SensorStatus.HEALTHY
        except Exception:
            self._status = SensorStatus.DEGRADED
        return self._status

    async def close(self) -> None:
        """Close serial port."""
        if self._serial is not None:
            try:
                await asyncio.to_thread(self._serial.close)
            except Exception:
                pass
            self._serial = None
        self._initialized = False
        self._status = SensorStatus.UNKNOWN

    # ── LD2410B Frame Parser ──────────────────────────────────────────────
    async def _read_ld2410b_frame(self) -> dict[str, Any]:
        """
        Parse LD2410B basic engineering mode frame.

        Frame structure:
          Header (4): F4 F3 F2 F1
          Data length (2): little-endian
          Data (N): presence, distance, velocity, strength
          Footer (4): F8 F7 F6 F5
        """
        if self._serial is None:
            raise SensorError("Serial not open")

        header_found = False
        start_time = asyncio.get_event_loop().time()
        timeout = 2.0  # seconds

        # Search for header in stream
        while asyncio.get_event_loop().time() - start_time < timeout:
            raw = await asyncio.to_thread(self._serial.read, 1)
            if not raw:
                continue
            self._frame_buffer.extend(raw)
            if len(self._frame_buffer) >= 4:
                if bytes(self._frame_buffer[-4:]) == LD2410B_HEADER:
                    header_found = True
                    self._frame_buffer = bytearray(LD2410B_HEADER)
                    break

        if not header_found:
            raise SensorTimeoutError("LD2410B header not found within timeout")

        # Read length (2 bytes)
        len_bytes = await asyncio.to_thread(self._serial.read, 2)
        if len(len_bytes) < 2:
            raise SensorTimeoutError("LD2410B length bytes missing")
        data_len = struct.unpack("<H", len_bytes)[0]

        # Read data + footer
        remainder = await asyncio.to_thread(self._serial.read, data_len + 4)
        if len(remainder) < data_len + 4:
            raise SensorTimeoutError("LD2410B incomplete frame")

        if bytes(remainder[-4:]) != LD2410B_FOOTER:
            raise SensorError("LD2410B footer mismatch")

        data = remainder[:data_len]
        payload = self._parse_ld2410b_data(data)
        self._frame_buffer.clear()
        return payload

    @staticmethod
    def _parse_ld2410b_data(data: bytes) -> dict[str, Any]:
        """Parse LD2410B data bytes into human-readable dict."""
        result: dict[str, Any] = {
            "presence": False,
            "distance_m": 0.0,
            "velocity_ms": 0.0,
            "signal_strength": 0,
            "target_count": 0,
        }

        if len(data) < 4:
            return result

        # Basic engineering mode: first byte = target state
        # Bit 0: presence, Bits 1-7: reserved
        state_byte = data[0]
        result["presence"] = bool(state_byte & 0x01)

        # Distance (2 bytes, cm) and velocity (2 bytes, cm/s)
        if len(data) >= 5:
            distance_cm = struct.unpack("<H", data[1:3])[0]
            velocity_cms = struct.unpack("<h", data[3:5])[0]  # signed
            result["distance_m"] = distance_cm / 100.0
            result["velocity_ms"] = velocity_cms / 100.0
            result["signal_strength"] = int(data[5]) if len(data) > 5 else 0
            result["target_count"] = 1 if result["presence"] else 0

        return result

    # ── LD2450 Frame Parser ───────────────────────────────────────────────
    async def _read_ld2450_frame(self) -> dict[str, Any]:
        """
        Parse LD2450 2D tracking frame.

        Each target (up to 3) occupies 8 bytes:
          x (2 bytes, cm, signed), y (2 bytes, cm, signed)
          speed (2 bytes, cm/s, signed), resolution (2 bytes)
        """
        if self._serial is None:
            raise SensorError("Serial not open")

        header_found = False
        start_time = asyncio.get_event_loop().time()
        timeout = 2.0

        while asyncio.get_event_loop().time() - start_time < timeout:
            raw = await asyncio.to_thread(self._serial.read, 1)
            if not raw:
                continue
            self._frame_buffer.extend(raw)
            if len(self._frame_buffer) >= 2:
                if bytes(self._frame_buffer[-2:]) == LD2450_HEADER:
                    header_found = True
                    self._frame_buffer = bytearray(LD2450_HEADER)
                    break

        if not header_found:
            raise SensorTimeoutError("LD2450 header not found")

        # Read remaining 28 bytes (30 total - 2 header)
        frame_data = await asyncio.to_thread(self._serial.read, 28)
        if len(frame_data) < 28:
            raise SensorTimeoutError("LD2450 frame incomplete")

        self._frame_buffer.clear()
        return self._parse_ld2450_data(frame_data)

    @staticmethod
    def _parse_ld2450_data(data: bytes) -> dict[str, Any]:
        """Parse LD2450 8-byte target blocks into position data."""
        targets = []
        num_targets = min(3, len(data) // 8)

        for i in range(num_targets):
            offset = i * 8
            block = data[offset:offset + 8]
            if len(block) < 8:
                break

            x = struct.unpack("<h", block[0:2])[0]  # signed short, cm
            y = struct.unpack("<h", block[2:4])[0]
            speed = struct.unpack("<h", block[4:6])[0]  # cm/s
            resolution = struct.unpack("<H", block[6:8])[0]

            # X sign extension if needed (module sends 2's complement)
            if x > 32767:
                x -= 65536
            if y > 32767:
                y -= 65536

            targets.append({
                "id": i,
                "x_cm": x,
                "y_cm": y,
                "distance_m": ((x ** 2 + y ** 2) ** 0.5) / 100.0,
                "speed_cms": speed,
                "speed_ms": speed / 100.0,
                "resolution": resolution,
            })

        # Presence = any target with resolution > 0 and distance < 6m
        active_targets = [
            t for t in targets
            if t["resolution"] > 0 and t["distance_m"] < 6.0
        ]

        return {
            "presence": len(active_targets) > 0,
            "distance_m": active_targets[0]["distance_m"] if active_targets else 0.0,
            "velocity_ms": active_targets[0]["speed_ms"] if active_targets else 0.0,
            "signal_strength": active_targets[0]["resolution"] if active_targets else 0,
            "target_count": len(active_targets),
            "targets": active_targets,
        }
