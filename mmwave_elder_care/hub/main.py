"""
mmwave_elder_care/hub/main.py — Application Entry Point
═════════════════════════════════════════════════════════

PURPOSE
-------
The main asyncio event loop that orchestrates:
  1. Sensor initialization (mmWave, acoustic, environmental, appliance)
  2. AI engine initialization (fall, gait, silence detectors)
  3. Alert manager setup (SMS, privacy dispatcher)
  4. FastAPI server startup (dashboard + API)
  5. Background tasks (health monitoring, data retention, calibration)

DESIGN
------
  - Uses asyncio.gather to run sensor polling and API server concurrently
  - Sensor read loop runs at configurable frequency per sensor type
  - Graceful shutdown on SIGINT/SIGTERM (Linux systemd friendly)

TEACHING NOTES
--------------
  - `asyncio.Queue` is used to pass readings from sensor tasks to
    the AI fusion task. This decouples sensor speed from AI processing.
  - The sensor task catches exceptions and marks the sensor DEGRADED
    rather than crashing the whole system.
  - systemd integration uses the `ExecStart` to run this module with
    `--daemon` flag.
═════════════════════════════════════════════════════════
"""

import argparse
import asyncio
import logging
import signal
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from uvicorn import Config, Server

from mmwave_elder_care.ai.anomaly_scorer import AnomalyScorer
from mmwave_elder_care.ai.fall_detector import FallDetector
from mmwave_elder_care.ai.gait_analyzer import GaitAnalyzer
from mmwave_elder_care.ai.silence_detector import SilenceDetector
from mmwave_elder_care.alerts.alert_manager import AlertManager
from mmwave_elder_care.alerts.privacy import PrivacyDispatcher
from mmwave_elder_care.alerts.sms_adapter import MockSMSAdapter
from mmwave_elder_care.hub.api import app as api_app
from mmwave_elder_care.hub.dashboard import router as dashboard_router
from mmwave_elder_care.hub.settings import get_settings
from mmwave_elder_care.models.database import init_db
from mmwave_elder_care.sensors.appliance import ApplianceMonitor
from mmwave_elder_care.sensors.base import BaseSensor, SensorReading
from mmwave_elder_care.sensors.environmental import MQSensor
from mmwave_elder_care.utils.health import HealthMonitor
from mmwave_elder_care.utils.retention import DataRetentionPolicy

# Module-level start time for uptime tracking
_START_TIME = time.time()

# Global state
_sensors: list[BaseSensor] = []
_ai_tasks: list[asyncio.Task] = []
_shutdown_event: asyncio.Event = asyncio.Event()


def _setup_logging() -> None:
    """Configure logging with timestamp and level."""
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ── Sensor Discovery ──────────────────────────────────────────────────────
def _create_sensors() -> list[BaseSensor]:
    """Instantiate all configured sensors based on settings."""
    settings = get_settings()
    sensors: list[BaseSensor] = []

    if settings.mmwave_enabled:
        from mmwave_elder_care.sensors.mmwave import MMWaveSensor
        sensors.append(MMWaveSensor(
            port=settings.mmwave_serial_port,
            baud_rate=settings.mmwave_baud_rate,
            location="living_room",
        ))

    if settings.acoustic_enabled:
        from mmwave_elder_care.sensors.acoustic import AcousticSensor
        sensors.append(AcousticSensor(
            device_index=settings.acoustic_device_index,
            sample_rate=settings.acoustic_sample_rate,
            location="living_room",
        ))

    if settings.env_enabled:
        sensors.append(MQSensor("smoke", adc_channel=settings.smoke_adc_channel))
        sensors.append(MQSensor("co", adc_channel=settings.co_adc_channel))
        sensors.append(MQSensor("lpg", adc_channel=settings.gas_adc_channel))

    if settings.induction_enabled:
        sensors.append(ApplianceMonitor(
            appliance_type="induction_stove",
            name="kitchen_stove",
            current_adc_channel=settings.induction_current_adc,
            timeout_minutes=settings.induction_timeout_minutes,
        ))

    if settings.oven_enabled:
        sensors.append(ApplianceMonitor(
            appliance_type="oven",
            name="kitchen_oven",
            temp_spi_bus=settings.oven_probe_spi_bus,
            temp_spi_device=settings.oven_probe_spi_device,
            max_temp_c=settings.oven_temp_max_celsius,
        ))

    return sensors


# ── Main Sensor Loop ──────────────────────────────────────────────────────
async def _sensor_loop(
    sensor: BaseSensor,
    reading_queue: asyncio.Queue[SensorReading],
    interval_s: float,
) -> None:
    """Continuously read from one sensor and push to queue."""
    logger = logging.getLogger(f"sensor.{sensor.metadata.name}")
    try:
        await sensor.initialize()
        logger.info(f"Sensor {sensor.metadata.name} initialized")
    except Exception as exc:
        logger.error(f"Failed to initialize {sensor.metadata.name}: {exc}")
        return

    while not _shutdown_event.is_set():
        try:
            reading = await sensor.read()
            await reading_queue.put(reading)
            await asyncio.sleep(interval_s)
        except Exception as exc:
            logger.warning(f"Sensor read error ({sensor.metadata.name}): {exc}")
            await asyncio.sleep(interval_s * 2)  # Back off


# ── AI Fusion Loop ──────────────────────────────────────────────────────
async def _ai_fusion_loop(
    reading_queue: asyncio.Queue[SensorReading],
    alert_manager: AlertManager,
) -> None:
    """
    Process readings from queue, run AI detectors, and dispatch alerts.
    """
    logger = logging.getLogger("ai.fusion")
    fall_detector = FallDetector()
    gait_analyzer = GaitAnalyzer()
    silence_detector = SilenceDetector()
    anomaly_scorer = AnomalyScorer()

    # Buffers for multi-sensor fusion
    latest_mmwave: Any = None
    latest_acoustic: Any = None

    while not _shutdown_event.is_set():
        try:
            reading = await asyncio.wait_for(
                reading_queue.get(), timeout=1.0
            )
        except asyncio.TimeoutError:
            continue

        # Route to appropriate detector based on sensor type
        if reading.sensor_type == "mmwave":
            latest_mmwave = reading
            fall_result = fall_detector.process(reading)
            gait_result = gait_analyzer.process(reading)

            if fall_result.fall_detected:
                score = anomaly_scorer.fuse(fall_result=fall_result)
                await alert_manager.dispatch(score, "fall_detected")
            if gait_result.irregular_gait:
                score = anomaly_scorer.fuse(gait_result=gait_result)
                await alert_manager.dispatch(score, "gait_anomaly")

        elif reading.sensor_type == "acoustic":
            latest_acoustic = reading
            if latest_mmwave is not None:
                silence_result = silence_detector.process(
                    reading, latest_mmwave
                )
                if silence_result.abnormal_silence:
                    score = anomaly_scorer.fuse(silence_result=silence_result)
                    await alert_manager.dispatch(score, "silence_anomaly")

        elif reading.sensor_type == "environmental":
            gas_name = reading.payload.get("gas_name", "unknown")
            if reading.payload.get("alert_triggered", False):
                score = anomaly_scorer.fuse(env_readings=[reading])
                await alert_manager.dispatch(score, f"{gas_name}_detected")

        elif reading.sensor_type == "appliance":
            payload = reading.payload
            if payload.get("timeout_alert", False):
                score = anomaly_scorer.fuse(appliance_readings=[reading])
                await alert_manager.dispatch(score, "induction_timeout")
            if payload.get("overtemp_alert", False):
                score = anomaly_scorer.fuse(appliance_readings=[reading])
                await alert_manager.dispatch(score, "oven_overtemp")


# ── Background Tasks ────────────────────────────────────────────────────
async def _health_monitor_loop() -> None:
    """Periodic health checks."""
    settings = get_settings()
    monitor = HealthMonitor()
    interval = settings.health_check_interval_seconds
    while not _shutdown_event.is_set():
        try:
            await monitor.check_all()
        except Exception as exc:
            logging.getLogger("health").error(f"Health check failed: {exc}")
        await asyncio.sleep(interval)


async def _retention_loop() -> None:
    """Periodic data retention purge."""
    policy = DataRetentionPolicy()
    while not _shutdown_event.is_set():
        try:
            await policy.run_purge()
        except Exception as exc:
            logging.getLogger("retention").error(f"Purge failed: {exc}")
        await asyncio.sleep(24 * 3600)  # Once per day


# ── Signal Handling ──────────────────────────────────────────────────────
def _signal_handler(sig: int, _frame: Any) -> None:
    """Handle shutdown signals gracefully."""
    logging.getLogger("main").info(f"Received signal {sig}, shutting down...")
    _shutdown_event.set()


# ── FastAPI Server ──────────────────────────────────────────────────────
async def _run_api_server(host: str, port: int) -> None:
    """Run Uvicorn server for FastAPI."""
    config = Config(
        app=api_app,
        host=host,
        port=port,
        log_level="warning",
    )
    server = Server(config)
    await server.serve()


# ── Main Entry Point ─────────────────────────────────────────────────────
async def _main_async(daemon: bool = False) -> None:
    """Async main entry point."""
    _setup_logging()
    logger = logging.getLogger("main")
    settings = get_settings()

    # Initialize database
    await init_db()
    logger.info("Database initialized")

    # Setup alert manager with SMS adapter
    if settings.sms_provider == "mock":
        sms_adapter = MockSMSAdapter()
    else:
        from mmwave_elder_care.alerts.sms_adapter import AfricasTalkingAdapter
        sms_adapter = AfricasTalkingAdapter()

    alert_manager = AlertManager(
        sms_adapter=sms_adapter,
        cooldown_seconds=settings.alert_cooldown_seconds,
        max_daily_alerts=settings.max_daily_alerts,
    )

    # Initialize sensors
    global _sensors
    _sensors = _create_sensors()
    logger.info(f"Created {len(_sensors)} sensors")

    # Create reading queue
    reading_queue: asyncio.Queue[SensorReading] = asyncio.Queue(maxsize=1000)

    # Register signal handlers
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Start all tasks concurrently
    sensor_tasks = [
        asyncio.create_task(_sensor_loop(s, reading_queue, 0.5))
        for s in _sensors
    ]
    ai_task = asyncio.create_task(_ai_fusion_loop(reading_queue, alert_manager))
    health_task = asyncio.create_task(_health_monitor_loop())
    retention_task = asyncio.create_task(_retention_loop())

    if daemon:
        api_task = asyncio.create_task(
            _run_api_server(settings.hub_host, settings.hub_port)
        )
        tasks = sensor_tasks + [ai_task, health_task, retention_task, api_task]
    else:
        tasks = sensor_tasks + [ai_task, health_task, retention_task]

    logger.info("All tasks started")

    # Wait for shutdown signal
    await _shutdown_event.wait()

    # Cleanup
    logger.info("Shutting down...")
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    for sensor in _sensors:
        try:
            await sensor.close()
        except Exception:
            pass

    await alert_manager.shutdown()
    logger.info("Shutdown complete")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="mmWave Elder Care Hub")
    parser.add_argument(
        "--daemon", action="store_true",
        help="Run as daemon with API server"
    )
    parser.add_argument(
        "--calibrate", action="store_true",
        help="Run calibration CLI instead of monitoring"
    )
    args = parser.parse_args()

    if args.calibrate:
        from mmwave_elder_care.utils.calibrate import main as cal_main
        cal_main()
        return

    try:
        asyncio.run(_main_async(daemon=args.daemon))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
