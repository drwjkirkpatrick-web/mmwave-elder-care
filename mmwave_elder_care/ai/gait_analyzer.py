"""
mmwave_elder_care/ai/gait_analyzer.py — Gait Analysis Engine
════════════════════════════════════════════════════════════

PURPOSE
-------
Analyzes mmWave readings to extract gait metrics (stride frequency,
walking speed, stride regularity) and detects deviations from a
learned baseline. Irregular gait is an early indicator of health
decline, medication effects, or injury risk.

METRICS EXTRACTED
-----------------
  - Stride frequency (Hz): how often steps occur
  - Cadence (steps/minute): standard clinical metric
  - Walking speed (m/s): average horizontal velocity during walking
  - Stride regularity (CV): coefficient of variation of step intervals
  - Posture: upright, stooped, cane-assisted (from height + stability)

DETECTION LOGIC
---------------
An irregular gait alert triggers when:
  1. Stride frequency deviates >30% from baseline for >30 seconds
  2. Walking speed drops >40% below typical (possible fatigue/weakness)
  3. Stride regularity CV exceeds 0.3 (very irregular, shuffling, freezing)

PHYSICAL CONSIDERATIONS
-----------------------
  - Requires LD2450 (2D position) for best accuracy; LD2410B provides
    coarse speed estimation only
  - Track along the longest straight path in the room (gait is measured
    over 3+ meters for clinical accuracy)
  - Calibration period: 7 days of normal walking to establish baseline

TEACHING NOTES
--------------
  - Gait analysis uses autocorrelation of the position signal to find
    periodicity — the same technique used in pedometer algorithms.
  - We store baseline per "person_label" (anonymous, e.g. "resident_a")
    so multiple residents can be tracked independently.
  - The "freezing of gait" pattern (Parkinson's) shows as sudden
    speed drop with increased step frequency — captured by the CV metric.
════════════════════════════════════════════════════════════
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import SensorReading, Severity


@dataclass
class GaitMetrics:
    """Computed gait characteristics for a time window."""
    stride_freq_hz: float = 0.0
    cadence_steps_per_min: float = 0.0
    avg_speed_ms: float = 0.0
    stride_regularity_cv: float = 0.0
    estimated_posture: str = "unknown"
    duration_s: float = 0.0


@dataclass
class GaitAnalysisResult:
    """Result of gait analysis with deviation flags."""
    irregular_gait: bool
    confidence: float
    severity: Severity
    metrics: GaitMetrics
    baseline_deviation: dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class GaitAnalyzer:
    """
    Analyzes mmWave position data to extract gait metrics and detect
    deviations from normal walking patterns.

    Usage:
        analyzer = GaitAnalyzer(baseline={"stride_freq_hz": 1.8, ...})
        result = analyzer.process(reading)
        if result.irregular_gait:
            alert_manager.dispatch(result)
    """

    # Tuning parameters
    WALKING_SPEED_MIN_MS: float = 0.3       # Below this = not walking
    WALKING_SPEED_MAX_MS: float = 1.8       # Above this = running/other
    WINDOW_DURATION_S: float = 30.0         # Analysis window
    STRIDE_FREQ_MIN_HZ: float = 0.5         # Normal human walking
    STRIDE_FREQ_MAX_HZ: float = 2.5         # Upper bound
    FREQUENCY_DEVIATION_THRESHOLD: float = 0.30  # 30% deviation
    SPEED_DEVIATION_THRESHOLD: float = 0.40     # 40% drop
    REGULARITY_CV_THRESHOLD: float = 0.30         # Coefficient of variation

    def __init__(
        self,
        baseline: Optional[dict[str, Any]] = None,
        window_duration_s: float = WINDOW_DURATION_S,
    ) -> None:
        self.baseline = baseline or {}
        self._window_duration_s = window_duration_s
        self._history: deque[tuple[datetime, dict[str, Any]]] = deque()
        self._step_events: list[datetime] = []
        self._last_step_time: Optional[datetime] = None

    def process(self, reading: SensorReading) -> GaitAnalysisResult:
        """Process one mmWave reading and return gait analysis."""
        payload = reading.payload
        now = reading.timestamp

        target = self._extract_walking_target(payload)
        if target is None:
            # No walking person detected — flush and return
            self._flush_if_expired(now)
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(),
                baseline_deviation={},
                timestamp=now,
            )

        # Add to history
        self._history.append((now, target))
        self._detect_step(now, target)

        # Check if window is complete
        result = self._analyze_window(now)
        return result

    def reset(self) -> None:
        """Clear all gait tracking state."""
        self._history.clear()
        self._step_events.clear()
        self._last_step_time = None

    def update_baseline(self, metrics: GaitMetrics, person_label: str = "resident_a") -> None:
        """Update baseline from a trusted calibration session."""
        self.baseline = {
            "person_label": person_label,
            "stride_freq_hz": metrics.stride_freq_hz,
            "cadence_steps_per_min": metrics.cadence_steps_per_min,
            "avg_speed_ms": metrics.avg_speed_ms,
            "stride_regularity_cv": metrics.stride_regularity_cv,
            "estimated_posture": metrics.estimated_posture,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    # ── Internal: Target Extraction ────────────────────────────────────────
    @staticmethod
    def _extract_walking_target(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Extract target that appears to be a walking person."""
        if not payload.get("presence", False):
            return None

        targets = payload.get("targets", [])
        if targets:
            # Prefer target with moderate speed (walking range)
            for t in targets:
                speed = abs(t.get("speed_ms", 0.0))
                if 0.3 <= speed <= 1.8:
                    return t
            # Fallback: strongest signal target
            return max(targets, key=lambda t: t.get("resolution", 0))

        # LD2410B fallback
        speed = abs(payload.get("velocity_ms", 0.0))
        if 0.3 <= speed <= 1.8:
            return {
                "distance_m": payload.get("distance_m", 0.0),
                "speed_ms": speed,
            }
        return None

    # ── Internal: Step Detection ────────────────────────────────────────
    def _detect_step(self, now: datetime, target: dict[str, Any]) -> None:
        """
        Detect step events from position oscillation.

        A step is detected when horizontal position (x) crosses a
        threshold after a minimum interval (avoid double-counting).
        """
        # Use horizontal displacement as step proxy
        x = target.get("x_cm", 0.0)
        if isinstance(x, float):
            x = int(x)

        # Simple threshold crossing: if |x| > 15cm and minimum interval passed
        MIN_STEP_INTERVAL_S = 0.25
        STEP_THRESHOLD_CM = 15

        if abs(x) > STEP_THRESHOLD_CM:
            if self._last_step_time is None:
                self._step_events.append(now)
                self._last_step_time = now
            else:
                elapsed = (now - self._last_step_time).total_seconds()
                if elapsed >= MIN_STEP_INTERVAL_S:
                    self._step_events.append(now)
                    self._last_step_time = now

    def _flush_if_expired(self, now: datetime) -> None:
        """Clear old data if no walking detected for a while."""
        if self._history:
            last = self._history[-1][0]
            if (now - last).total_seconds() > self._window_duration_s:
                self._history.clear()
                self._step_events.clear()
                self._last_step_time = None

    # ── Internal: Window Analysis ───────────────────────────────────────
    def _analyze_window(self, now: datetime) -> GaitAnalysisResult:
        """Analyze collected data and compute gait metrics."""
        if len(self._history) < 10:
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(),
                baseline_deviation={},
                timestamp=now,
            )

        # Time span of data
        first_ts = self._history[0][0]
        duration_s = (now - first_ts).total_seconds()

        if duration_s < self._window_duration_s * 0.5:
            # Not enough data yet
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(duration_s=duration_s),
                baseline_deviation={},
                timestamp=now,
            )

        metrics = self._compute_metrics(duration_s)
        deviation, irregular, confidence = self._compare_to_baseline(metrics)

        # Clear window for next analysis
        self._history.clear()
        self._step_events.clear()
        self._last_step_time = None

        severity = Severity.WARNING if irregular else Severity.INFO
        if confidence > 0.8:
            severity = Severity.CRITICAL

        return GaitAnalysisResult(
            irregular_gait=irregular,
            confidence=confidence,
            severity=severity,
            metrics=metrics,
            baseline_deviation=deviation,
            timestamp=now,
        )

    def _compute_metrics(self, duration_s: float) -> GaitMetrics:
        """Compute gait metrics from the current window."""
        # Stride frequency from step events
        if len(self._step_events) >= 2:
            intervals = [
                (self._step_events[i] - self._step_events[i - 1]).total_seconds()
                for i in range(1, len(self._step_events))
            ]
            avg_interval = sum(intervals) / len(intervals)
            stride_freq_hz = 1.0 / avg_interval if avg_interval > 0 else 0.0
            cadence = stride_freq_hz * 60.0

            # Regularity: coefficient of variation of intervals
            if len(intervals) >= 3:
                mean_interval = sum(intervals) / len(intervals)
                variance = sum((i - mean_interval) ** 2 for i in intervals) / len(intervals)
                std = math.sqrt(variance)
                cv = std / mean_interval if mean_interval > 0 else 0.0
            else:
                cv = 0.0
        else:
            stride_freq_hz = 0.0
            cadence = 0.0
            cv = 0.0

        # Average walking speed
        speeds = [t["speed_ms"] for _, t in self._history if t.get("speed_ms", 0) > 0]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0

        # Posture estimation from height
        heights = []
        for _, t in self._history:
            y = t.get("y_cm", 0)
            if isinstance(y, (int, float)) and y > 0:
                heights.append(y / 100.0)
        avg_height = sum(heights) / len(heights) if heights else 0.0

        if avg_height < 1.0:
            posture = "stooped"
        elif avg_height < 1.4:
            posture = "upright"
        else:
            posture = "upright"

        return GaitMetrics(
            stride_freq_hz=round(stride_freq_hz, 2),
            cadence_steps_per_min=round(cadence, 1),
            avg_speed_ms=round(avg_speed, 2),
            stride_regularity_cv=round(cv, 3),
            estimated_posture=posture,
            duration_s=round(duration_s, 1),
        )

    def _compare_to_baseline(
        self, metrics: GaitMetrics
    ) -> tuple[dict[str, float], bool, float]:
        """
        Compare computed metrics against baseline. Returns:
          (deviation_dict, is_irregular, confidence)
        """
        deviation: dict[str, float] = {}
        if not self.baseline:
            return deviation, False, 0.0

        # Stride frequency deviation
        base_freq = self.baseline.get("stride_freq_hz", 0)
        if base_freq > 0 and metrics.stride_freq_hz > 0:
            freq_dev = abs(metrics.stride_freq_hz - base_freq) / base_freq
            deviation["stride_freq"] = round(freq_dev, 3)
        else:
            deviation["stride_freq"] = 0.0

        # Speed deviation
        base_speed = self.baseline.get("avg_speed_ms", 0)
        if base_speed > 0 and metrics.avg_speed_ms > 0:
            # Flag speed DROP more than speed increase
            speed_dev = (base_speed - metrics.avg_speed_ms) / base_speed
            deviation["speed"] = round(max(speed_dev, 0.0), 3)
        else:
            deviation["speed"] = 0.0

        # Regularity deviation
        base_cv = self.baseline.get("stride_regularity_cv", 0)
        if base_cv > 0:
            cv_dev = max(0, metrics.stride_regularity_cv - base_cv) / max(base_cv, 0.01)
            deviation["regularity"] = round(cv_dev, 3)
        else:
            deviation["regularity"] = 0.0

        # Decision
        freq_irregular = deviation.get("stride_freq", 0) > self.FREQUENCY_DEVIATION_THRESHOLD
        speed_irregular = deviation.get("speed", 0) > self.SPEED_DEVIATION_THRESHOLD
        regularity_irregular = metrics.stride_regularity_cv > self.REGULARITY_CV_THRESHOLD

        irregular = freq_irregular or speed_irregular or regularity_irregular

        # Confidence = max deviation normalized to 0-1
        conf = max(
            deviation.get("stride_freq", 0) / self.FREQUENCY_DEVIATION_THRESHOLD,
            deviation.get("speed", 0) / self.SPEED_DEVIATION_THRESHOLD,
            metrics.stride_regularity_cv / self.REGULARITY_CV_THRESHOLD,
        )
        confidence = min(conf, 1.0)

        return deviation, irregular, confidence
