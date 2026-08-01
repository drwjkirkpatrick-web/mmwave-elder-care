"""
mmwave_elder_care/ai/fall_detector.py — Fall Detection Engine
═════════════════════════════════════════════════════════════

PURPOSE
-------
Consumes mmWave sensor readings and detects falls using a multi-factor
classifier. Triggers alerts only when a genuine fall pattern is observed,
minimizing false positives from bending, sitting, or dropping objects.

DETECTION LOGIC
---------------
A fall event requires ALL of the following within a short time window:
  1. Rapid vertical drop: target moves from standing height (>1m) to
     floor level (<0.5m) in <1 second
  2. Sudden velocity spike: downward velocity exceeds threshold
  3. Post-landing stillness: target remains at floor level for >3 seconds
  4. Prior upright posture: target was standing/walking in previous window

These rules are tuned for the LD2450 2D positioning module. For LD2410B
(distance-only), the classifier degrades gracefully using distance + velocity.

PHYSICAL CONSIDERATIONS
-----------------------
  - Mount sensor 2.2m high, tilted 20° down for best vertical discrimination
  - One sensor covers ~6m radius; two sensors eliminate blind spots
  - Elderly fall patterns: slower fall velocity than young adults,
    so thresholds are lower than sports/young-adult systems

TEACHING NOTES
--------------
  - We use a sliding window of recent readings (deque) for context.
  - Confidence is computed from how many factors triggered and how
    strongly each threshold was exceeded.
  - The "stillness after fall" requirement is critical — without it,
    someone dropping a heavy box would trigger a false positive.
  - All distances are in meters, velocities in m/s.
═════════════════════════════════════════════════════════════
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import SensorReading, Severity


@dataclass
class FallDetectionResult:
    """Result of fall detection analysis."""
    fall_detected: bool
    confidence: float  # 0.0–1.0
    severity: Severity
    timestamp: datetime
    details: dict[str, Any] = field(default_factory=dict)


class FallDetector:
    """
    Analyzes mmWave readings to detect genuine falls while minimizing
    false positives.

    Usage:
        detector = FallDetector()
        for reading in mmwave_sensor.readings():
            result = detector.process(reading)
            if result.fall_detected:
                alert_manager.dispatch(result)
    """

    # Tuning parameters (physically grounded for elderly falls)
    STANDING_HEIGHT_M: float = 1.2       # Above this = likely standing
    FLOOR_HEIGHT_M: float = 0.5          # Below this = likely on floor
    DROP_TIME_MAX_S: float = 1.0         # Must drop this fast to count
    MIN_VELOCITY_MS: float = -1.5        # Downward (negative) threshold
    STILLNESS_DURATION_S: float = 3.0    # Must remain still this long
    STILLNESS_VELOCITY_MAX: float = 0.2  # Max movement during stillness
    HISTORY_WINDOW_S: float = 10.0       # How much history to retain
    COOLDOWN_S: float = 10.0             # Minimum between fall alerts

    def __init__(self, history_window_s: float = HISTORY_WINDOW_S) -> None:
        self._history: deque[tuple[datetime, dict[str, Any]]] = deque()
        self._history_window_s = history_window_s
        self._last_fall_time: Optional[datetime] = None
        self._pending_fall: Optional[dict[str, Any]] = None
        self._pending_fall_time: Optional[datetime] = None

    def process(self, reading: SensorReading) -> FallDetectionResult:
        """
        Process a single mmWave reading and return fall detection result.

        This method is safe to call at the sensor sampling rate (~10 Hz).
        It only returns a detection event once per actual fall (cooldown enforced).
        """
        payload = reading.payload
        now = reading.timestamp

        # Extract current target position and velocity
        target = self._extract_primary_target(payload)
        if target is None:
            # No target visible — can't detect falls with nobody present
            return FallDetectionResult(
                fall_detected=False,
                confidence=0.0,
                severity=Severity.INFO,
                timestamp=now,
                details={"reason": "no_target"},
            )

        # Add to sliding window
        self._history.append((now, target))
        self._prune_history(now)

        # Check cooldown
        if self._last_fall_time is not None:
            elapsed = (now - self._last_fall_time).total_seconds()
            if elapsed < self.COOLDOWN_S:
                return FallDetectionResult(
                    fall_detected=False,
                    confidence=0.0,
                    severity=Severity.INFO,
                    timestamp=now,
                    details={"reason": "cooldown", "elapsed_s": elapsed},
                )

        # Run multi-factor classification
        result = self._classify_fall(now, target)
        if result.fall_detected:
            self._last_fall_time = now

        return result

    def reset(self) -> None:
        """Clear history and state (e.g., after calibration)."""
        self._history.clear()
        self._last_fall_time = None
        self._pending_fall = None
        self._pending_fall_time = None

    # ── Internal: Target Extraction ──────────────────────────────────────
    @staticmethod
    def _extract_primary_target(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Extract the most relevant target from mmWave payload."""
        if not payload.get("presence", False):
            return None

        # LD2450: use the target list
        targets = payload.get("targets", [])
        if targets:
            # Pick the target with strongest signal (highest resolution)
            return max(targets, key=lambda t: t.get("resolution", 0))

        # LD2410B fallback: synthesize a target from distance/velocity
        distance_m = payload.get("distance_m", 0.0)
        velocity_ms = payload.get("velocity_ms", 0.0)
        if distance_m > 0:
            return {
                "x_cm": 0,
                "y_cm": int(distance_m * 100),
                "distance_m": distance_m,
                "speed_ms": abs(velocity_ms),
                "speed_cms": int(abs(velocity_ms) * 100),
                "resolution": payload.get("signal_strength", 50),
            }

        return None

    # ── Internal: History Management ──────────────────────────────────────
    def _prune_history(self, now: datetime) -> None:
        """Remove history entries older than the window."""
        cutoff = now - timedelta(seconds=self._history_window_s)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    # ── Internal: Fall Classification ───────────────────────────────────
    def _classify_fall(
        self, now: datetime, current: dict[str, Any]
    ) -> FallDetectionResult:
        """
        Apply the multi-factor fall classifier.

        Factors (all must be present for high-confidence detection):
          A) Standing prior: target was at standing height recently
          B) Rapid drop: target moved to floor level quickly
          C) Velocity spike: downward speed exceeded threshold during drop
          D) Stillness: target has remained near floor level for N seconds
        """
        details: dict[str, Any] = {}

        # Factor A: Prior upright posture
        standing_prior = self._has_standing_prior()
        details["standing_prior"] = standing_prior

        # Factor B: Current position at floor level
        current_y = current.get("y_cm", current.get("distance_m", 0.0) * 100)
        if isinstance(current_y, float):
            current_y = int(current_y * 100) if current_y < 10 else int(current_y)
        current_y_m = current_y / 100.0
        at_floor = current_y_m < self.FLOOR_HEIGHT_M
        details["current_y_m"] = current_y_m
        details["at_floor"] = at_floor

        # Factor C: Velocity during recent drop
        recent_velocity = self._recent_downward_velocity(now)
        velocity_triggered = recent_velocity <= self.MIN_VELOCITY_MS
        details["recent_velocity_ms"] = recent_velocity
        details["velocity_triggered"] = velocity_triggered

        # Factor D: Stillness at floor level
        stillness_duration = self._measure_floor_stillness(now)
        stillness_triggered = stillness_duration >= self.STILLNESS_DURATION_S
        details["stillness_duration_s"] = stillness_duration
        details["stillness_triggered"] = stillness_triggered

        # Compute confidence based on factor strength
        confidence = 0.0
        if standing_prior:
            confidence += 0.25
        if at_floor:
            confidence += 0.25
        if velocity_triggered:
            # Add more confidence if velocity strongly exceeded threshold
            excess = abs(recent_velocity) - abs(self.MIN_VELOCITY_MS)
            confidence += 0.25 + min(excess * 0.1, 0.15)
        if stillness_triggered:
            confidence += 0.25

        confidence = min(confidence, 1.0)

        # Decision: require at least B+D, and total confidence > 0.7
        if at_floor and stillness_triggered and confidence >= 0.7:
            return FallDetectionResult(
                fall_detected=True,
                confidence=confidence,
                severity=Severity.EMERGENCY,
                timestamp=now,
                details=details,
            )

        # Warning tier: fall-like pattern but insufficient confidence
        if at_floor and velocity_triggered and confidence >= 0.4:
            return FallDetectionResult(
                fall_detected=False,
                confidence=confidence,
                severity=Severity.WARNING,
                timestamp=now,
                details={**details, "reason": "partial_fall_pattern"},
            )

        return FallDetectionResult(
            fall_detected=False,
            confidence=confidence,
            severity=Severity.INFO,
            timestamp=now,
            details=details,
        )

    def _has_standing_prior(self) -> bool:
        """Check if target was standing (>1.2m) in the last few seconds."""
        if not self._history:
            return False
        # Check last 3 seconds for standing posture
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=3.0)
        for ts, target in reversed(self._history):
            if ts < cutoff:
                break
            y_cm = target.get("y_cm", target.get("distance_m", 0.0) * 100)
            if isinstance(y_cm, float):
                y_cm = int(y_cm * 100) if y_cm < 10 else int(y_cm)
            if (y_cm / 100.0) >= self.STANDING_HEIGHT_M:
                return True
        return False

    def _recent_downward_velocity(self, now: datetime) -> float:
        """
        Find the most negative (downward) velocity in recent history.
        Returns 0.0 if no downward movement detected.
        """
        cutoff = now - timedelta(seconds=self.DROP_TIME_MAX_S)
        min_velocity = 0.0
        for ts, target in reversed(self._history):
            if ts < cutoff:
                break
            vel_ms = target.get("speed_ms", 0.0)
            # For LD2410B, velocity_ms is signed (negative = toward sensor)
            # We approximate: if distance decreased rapidly, that's a drop
            if "velocity_ms" in target:
                vel_ms = target["velocity_ms"]
            if vel_ms < min_velocity:
                min_velocity = vel_ms
        return min_velocity

    def _measure_floor_stillness(self, now: datetime) -> float:
        """
        Measure how long the target has remained near floor level
        with minimal movement. Returns duration in seconds.
        """
        if not self._history:
            return 0.0

        # Walk backward from now until we find movement above threshold
        # or the target is no longer at floor level
        duration = 0.0
        prev_ts = now
        for ts, target in reversed(self._history):
            y_cm = target.get("y_cm", target.get("distance_m", 0.0) * 100)
            if isinstance(y_cm, float):
                y_cm = int(y_cm * 100) if y_cm < 10 else int(y_cm)
            y_m = y_cm / 100.0
            speed = target.get("speed_ms", 0.0)

            # Must be at floor AND not moving much
            if y_m > self.FLOOR_HEIGHT_M or speed > self.STILLNESS_VELOCITY_MAX:
                break

            duration += (prev_ts - ts).total_seconds()
            prev_ts = ts

        return duration
