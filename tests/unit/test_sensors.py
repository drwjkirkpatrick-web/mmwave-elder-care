"""
tests/unit/test_sensors.py — Unit Tests for Sensor Drivers
════════════════════════════════════════════════════════════

All tests use MockSensor and MockMQSensor — no hardware required.
This allows CI/CD pipelines to run tests on any machine.
"""

import pytest
from mmwave_elder_care.sensors.base import MockSensor, SensorMetadata, SensorStatus
from mmwave_elder_care.sensors.environmental import MockMQSensor


@pytest.mark.asyncio
async def test_mock_sensor_lifecycle():
    """Mock sensor initializes, reads, and closes correctly."""
    meta = SensorMetadata(
        sensor_type="test",
        name="test_sensor",
        location="test_room",
    )
    sensor = MockSensor(meta, scenario_fn=lambda n: {"count": n})
    assert sensor.status == SensorStatus.UNKNOWN

    await sensor.initialize()
    assert sensor.status == SensorStatus.HEALTHY
    assert sensor._initialized

    reading = await sensor.read()
    assert reading.sensor_type == "test"
    assert reading.payload["count"] == 1

    reading2 = await sensor.read()
    assert reading2.payload["count"] == 2

    await sensor.close()
    assert not sensor._initialized
    assert sensor.status == SensorStatus.UNKNOWN


@pytest.mark.asyncio
async def test_mq_sensor_ppm_calculation():
    """MQ sensor correctly estimates PPM from resistance."""
    sensor = MockMQSensor("smoke", mock_ppm=150.0, mock_adc=600)
    await sensor.initialize()
    reading = await sensor.read()
    assert reading.payload["ppm_estimate"] == 150.0
    assert not reading.payload["alert_triggered"]  # Below 300 threshold

    # Now trigger alert
    sensor2 = MockMQSensor("smoke", mock_ppm=400.0, mock_adc=200)
    await sensor2.initialize()
    reading2 = await sensor2.read()
    assert reading2.payload["alert_triggered"]


@pytest.mark.asyncio
async def test_mq_co_emergency_threshold():
    """CO sensor triggers alert at 35 ppm (OSHA limit)."""
    sensor = MockMQSensor("co", mock_ppm=50.0)
    await sensor.initialize()
    reading = await sensor.read()
    assert reading.payload["alert_triggered"]
    assert reading.payload["gas_name"] == "co"
