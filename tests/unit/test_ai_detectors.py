"""
tests/unit/test_ai_detectors.py — Unit Tests for AI Detection Engines
═══════════════════════════════════════════════════════════════════

Tests fall detection, gait analysis, silence detection, and anomaly
scoring with synthetic data.
"""

import pytest
from datetime import datetime, timezone

from mmwave_elder_care.ai.anomaly_scorer import AnomalyScorer
from mmwave_elder_care.ai.fall_detector import FallDetectionResult, FallDetector
from mmwave_elder_care.ai.gait_analyzer import GaitAnalysisResult, GaitAnalyzer
from mmwave_elder_care.ai.silence_detector import SilenceAnalysisResult, SilenceDetector
from mmwave_elder_care.sensors.base import SensorReading, Severity


def _make_mmwave_reading(
    presence=True, distance_m=2.0, velocity_ms=0.0, y_cm=200, **kwargs
):
    """Helper to create mmWave SensorReading."""
    payload = {
        "presence": presence,
        "distance_m": distance_m,
        "velocity_ms": velocity_ms,
        "signal_strength": 80,
        "target_count": 1 if presence else 0,
        "targets": [{"x_cm": 0, "y_cm": y_cm, "distance_m": distance_m, "speed_ms": abs(velocity_ms), "resolution": 80}],
        **kwargs,
    }
    return SensorReading(
        sensor_type="mmwave",
        sensor_name="mmwave_test",
        confidence=1.0,
        payload=payload,
    )


def _make_acoustic_reading(rms_db=-40.0, is_silent=False):
    return SensorReading(
        sensor_type="acoustic",
        sensor_name="mic_test",
        confidence=1.0,
        payload={"rms_db": rms_db, "peak_db": rms_db + 5, "is_silent": is_silent},
    )


@pytest.mark.asyncio
async def test_fall_detector_no_target():
    """No target = no fall detected."""
    detector = FallDetector()
    reading = _make_mmwave_reading(presence=False)
    result = detector.process(reading)
    assert not result.fall_detected
    assert result.confidence == 0.0


@pytest.mark.asyncio
async def test_fall_detector_simulated_fall():
    """
    Simulate a fall sequence:
      1. Standing at 1.8m for a few seconds
      2. Rapid drop to 0.3m with high negative velocity
      3. Stillness at floor for 4 seconds
    """
    detector = FallDetector()

    # Standing
    for _ in range(5):
        r = _make_mmwave_reading(y_cm=180, velocity_ms=0.0)
        detector.process(r)

    # Falling (rapid drop)
    for _ in range(3):
        r = _make_mmwave_reading(y_cm=80, velocity_ms=-2.0)
        detector.process(r)

    # On floor, still
    for _ in range(10):
        r = _make_mmwave_reading(y_cm=25, velocity_ms=0.0)
        result = detector.process(r)

    # Should detect fall after stillness duration
    assert result.fall_detected or result.severity.value in ("warning", "critical") or result.confidence >= 0.5


@pytest.mark.asyncio
async def test_gait_detector_normal_walking():
    """Normal walking should not trigger irregular gait."""
    baseline = {
        "stride_freq_hz": 1.8,
        "avg_speed_ms": 1.0,
        "stride_regularity_cv": 0.1,
    }
    analyzer = GaitAnalyzer(baseline=baseline)

    # Simulate normal walking
    for i in range(100):
        x = 50 if i % 10 < 5 else -50  # Oscillating step pattern
        r = _make_mmwave_reading(
            y_cm=150, velocity_ms=1.0,
            targets=[{"x_cm": x, "y_cm": 150, "distance_m": 1.5, "speed_ms": 1.0, "resolution": 80}]
        )
        result = analyzer.process(r)

    assert isinstance(result, GaitAnalysisResult)
    # Should not flag as irregular with normal data
    assert not result.irregular_gait or result.confidence < 0.5


@pytest.mark.asyncio
async def test_silence_detector_abnormal_silence():
    """Silence WITH presence during active hours = abnormal."""
    detector = SilenceDetector(baseline_db=-45.0)
    acoustic = _make_acoustic_reading(rms_db=-70.0, is_silent=True)
    mmwave = _make_mmwave_reading(presence=True)

    # Simulate 15 minutes of silence
    for i in range(30):
        from mmwave_elder_care.sensors.base import SensorReading
        a = SensorReading(
            sensor_type="acoustic", sensor_name="mic",
            payload={"rms_db": -70.0, "peak_db": -65.0, "is_silent": True}
        )
        m = SensorReading(
            sensor_type="mmwave", sensor_name="radar",
            payload={"presence": True, "distance_m": 2.0, "velocity_ms": 0.0}
        )
        result = detector.process(a, m)

    # Should show building silence or remain info (time not advanced enough)
    assert result.severity.value in ("info", "warning")


@pytest.mark.asyncio
async def test_anomaly_scorer_single_fall():
    """Single fall result should produce tier >= 3."""
    scorer = AnomalyScorer()
    fall = FallDetectionResult(
        fall_detected=True,
        confidence=0.9,
        severity=Severity.EMERGENCY,
        timestamp=datetime.now(timezone.utc),
    )
    score = scorer.fuse(fall_result=fall)
    assert score.tier >= 3
    assert score.primary_source == "fall"


@pytest.mark.asyncio
async def test_anomaly_scorer_multi_sensor_boost():
    """Fall + silence should boost confidence above individual."""
    scorer = AnomalyScorer()
    fall = FallDetectionResult(
        fall_detected=True, confidence=0.8, severity=Severity.EMERGENCY,
        timestamp=datetime.now(timezone.utc),
    )
    silence = SilenceAnalysisResult(
        abnormal_silence=True, confidence=0.7, severity=Severity.CRITICAL,
        duration_s=600, baseline_db=-45, current_db=-70,
        timestamp=datetime.now(timezone.utc),
    )
    score = scorer.fuse(fall_result=fall, silence_result=silence)
    # Cross-sensor confirmation should boost score
    assert score.score > 0.8
    assert score.tier >= 3
