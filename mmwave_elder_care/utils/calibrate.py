"""
mmwave_elder_care/utils/calibrate.py — Sensor Calibration CLI
══════════════════════════════════════════════════════════════

PURPOSE
-------
Interactive command-line tool to calibrate sensors for a specific home
and resident. Walks the installer through:
  1. mmWave baseline (room empty vs. occupied)
  2. Acoustic noise floor (ambient sounds during normal living)
  3. Environmental sensor baselines (clean air readings)
  4. Appliance OFF-state baselines (current = 0, room temp)
  5. Gait baseline recording (normal walking for 30 seconds)

OUTPUT
------
  - Updates sensor calibration_data in SQLite
  - Saves baseline values to database
  - Generates calibration report

TEACHING NOTES
--------------
  - Calibration must be performed AFTER physical installation.
  - Each home has different acoustics (tin roof, plaster wall, etc.)
    so per-home calibration is essential for accuracy.
  - The gait baseline requires the resident to walk normally —
    do NOT ask them to walk differently for calibration.
══════════════════════════════════════════════════════════════
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from mmwave_elder_care.hub.settings import get_settings
from mmwave_elder_care.models.database import (
    GaitBaseline,
    Sensor,
    async_session_factory,
    get_session_factory,
)
from mmwave_elder_care.sensors.acoustic import AcousticSensor
from mmwave_elder_care.sensors.base import BaseSensor
from mmwave_elder_care.sensors.environmental import MQSensor
from mmwave_elder_care.sensors.mmwave import MMWaveSensor


class CalibrationSession:
    """
    Interactive calibration session for all sensors.

    Usage:
        session = CalibrationSession()
        await session.run_all()
    """

    def __init__(self) -> None:
        self.results: dict[str, Any] = {}
        self.settings = get_settings()

    async def run_all(self) -> dict[str, Any]:
        """Run all calibration steps sequentially."""
        print("=" * 60)
        print("mmWave Elder Care — Sensor Calibration")
        print("=" * 60)
        print()

        await self._calibrate_mmwave()
        await self._calibrate_acoustic()
        await self._calibrate_environmental()
        await self._calibrate_gait()

        print()
        print("=" * 60)
        print("Calibration Complete")
        print("=" * 60)
        for sensor, data in self.results.items():
            print(f"  {sensor}: {json.dumps(data, indent=2)[:200]}...")

        return self.results

    async def _calibrate_mmwave(self) -> None:
        """Calibrate mmWave radar: empty room baseline."""
        print("[1/4] mmWave Radar Calibration")
        print("  Ensure the room is EMPTY (no people, no large moving objects)")
        input("  Press ENTER when ready...")

        sensor = MMWaveSensor(
            port=self.settings.mmwave_serial_port,
            baud_rate=self.settings.mmwave_baud_rate,
        )
        try:
            await sensor.initialize()
            readings = []
            print("  Collecting 10 seconds of baseline data...")
            for _ in range(100):  # ~10 seconds at 10 Hz
                reading = await sensor.read()
                readings.append(reading.payload)
                await asyncio.sleep(0.1)

            # Compute baseline
            distances = [r["distance_m"] for r in readings if r.get("presence")]
            baseline = {
                "empty_room": not any(r.get("presence") for r in readings),
                "avg_distance_m": sum(distances) / len(distances) if distances else 0.0,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self.results["mmwave"] = baseline
            await self._save_sensor_calibration("mmwave", baseline)
            print(f"  Baseline: {baseline}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
        finally:
            await sensor.close()

    async def _calibrate_acoustic(self) -> None:
        """Calibrate acoustic noise floor."""
        print("\n[2/4] Acoustic Sensor Calibration")
        print("  Room should be in NORMAL state (lights on, normal ambient sounds)")
        input("  Press ENTER when ready...")

        mic = AcousticSensor(
            device_index=self.settings.acoustic_device_index,
            sample_rate=self.settings.acoustic_sample_rate,
        )
        try:
            await mic.initialize()
            readings = []
            print("  Collecting 30 seconds of acoustic baseline...")
            for _ in range(60):  # ~30 seconds at 2 Hz
                reading = await mic.read()
                readings.append(reading.payload)
                await asyncio.sleep(0.5)

            rms_values = [r["rms_db"] for r in readings]
            baseline_db = sorted(rms_values)[int(len(rms_values) * 0.25)]  # 25th percentile
            baseline = {
                "noise_floor_db": round(baseline_db, 1),
                "max_peak_db": round(max(r["peak_db"] for r in readings), 1),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self.results["acoustic"] = baseline
            await self._save_sensor_calibration("acoustic", baseline)
            print(f"  Baseline: {baseline}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
        finally:
            await mic.close()

    async def _calibrate_environmental(self) -> None:
        """Calibrate environmental sensors in clean air."""
        print("\n[3/4] Environmental Sensor Calibration")
        print("  Ensure clean air (no cooking, no smoke, ventilate room)")
        input("  Press ENTER when ready...")

        sensors = []
        if self.settings.env_enabled:
            sensors.append(MQSensor("smoke", adc_channel=self.settings.smoke_adc_channel, name="smoke_cal"))
            sensors.append(MQSensor("co", adc_channel=self.settings.co_adc_channel, name="co_cal"))
            sensors.append(MQSensor("lpg", adc_channel=self.settings.gas_adc_channel, name="gas_cal"))

        for sensor in sensors:
            try:
                await sensor.initialize()
                reading = await sensor.read()
                baseline = {
                    "ro_kohm": reading.payload.get("ro_kohm", 10.0),
                    "rs_clean_air_kohm": reading.payload.get("rs_kohm", 10.0),
                    "adc_raw": reading.payload.get("adc_raw", 512),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                self.results[sensor.gas_name] = baseline
                await self._save_sensor_calibration(sensor.gas_name, baseline)
                print(f"  {sensor.gas_name}: {baseline}")
            except Exception as exc:
                print(f"  {sensor.gas_name} ERROR: {exc}")
            finally:
                await sensor.close()

    async def _calibrate_gait(self) -> None:
        """Record normal gait baseline by having resident walk."""
        print("\n[4/4] Gait Baseline Recording")
        print("  Ask the resident to walk normally across the room for 30 seconds")
        print("  (Use cane/walker if they normally do — do NOT change their pattern)")
        input("  Press ENTER when they start walking...")

        sensor = MMWaveSensor(
            port=self.settings.mmwave_serial_port,
            baud_rate=self.settings.mmwave_baud_rate,
            name="gait_calibration",
        )
        try:
            await sensor.initialize()
            from mmwave_elder_care.ai.gait_analyzer import GaitAnalyzer

            analyzer = GaitAnalyzer()
            print("  Recording...")

            for _ in range(300):  # ~30 seconds at 10 Hz
                reading = await sensor.read()
                analyzer.process(reading)
                await asyncio.sleep(0.1)

            # Analyze collected window
            metrics = analyzer._compute_metrics(30.0)
            analyzer.update_baseline(metrics, person_label="resident_a")

            baseline = {
                "stride_freq_hz": metrics.stride_freq_hz,
                "cadence_steps_per_min": metrics.cadence_steps_per_min,
                "avg_speed_ms": metrics.avg_speed_ms,
                "stride_regularity_cv": metrics.stride_regularity_cv,
                "posture": metrics.estimated_posture,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self.results["gait"] = baseline
            await self._save_gait_baseline(baseline)
            print(f"  Gait baseline: {baseline}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
        finally:
            await sensor.close()

    # ── Database Helpers ──────────────────────────────────────────────────
    async def _save_sensor_calibration(self, sensor_type: str, data: dict[str, Any]) -> None:
        """Update sensor calibration_data in database."""
        async with get_session_factory()() as session:
            result = await session.execute(
                select(Sensor).where(Sensor.sensor_type == sensor_type).limit(1)
            )
            sensor = result.scalar_one_or_none()
            if sensor:
                sensor.calibration_data = data
                sensor.calibrated_at = datetime.now(timezone.utc)
                await session.commit()

    async def _save_gait_baseline(self, data: dict[str, Any]) -> None:
        """Save gait baseline to database."""
        async with get_session_factory()() as session:
            baseline = GaitBaseline(
                person_label="resident_a",
                avg_stride_freq_hz=data.get("stride_freq_hz"),
                avg_walking_speed_ms=data.get("avg_speed_ms"),
                typical_posture=data.get("posture", "upright"),
                calibration_events=1,
            )
            session.add(baseline)
            await session.commit()


def main() -> None:
    """CLI entry point for calibration."""
    asyncio.run(CalibrationSession().run_all())


if __name__ == "__main__":
    main()
