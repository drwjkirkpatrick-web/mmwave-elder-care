"""
mmwave_elder_care/ai/fall_detector.py — Fall Detection Engine (v0.2.0)
═══════════════════════════════════════════════════════════════════════

PURPOSE
-------
Consumes mmWave sensor readings and detects falls using a multi-factor
classifier. Triggers alerts only when a genuine fall pattern is observed,
minimizing false positives from bending, sitting, or dropping objects.

DETECTION LOGIC
---------------
A fall event requires a combination of factors within a time window:
  1. Rapid vertical drop: target moves from standing height (>1m) to
     floor level (<0.5m) in <1 second (fast fall)
  2. Sustained descent: target gradually descends over 3-5 seconds
     (slow fall / wall slide — common in elderly)
  3. Post-landing stillness: target remains at floor level for >3 seconds
  4. Prior upright posture: target was standing/walking in previous window

IMPROVEMENTS IMPLEMENTED (v0.2.0)
---------------------------------
  1. Fix _has_standing_prior timestamp bug — now uses reading.timestamp
     instead of datetime.now(), fixing historical/replayed data
  2. Slow-fall detection — sustained descent pattern with lower velocity
     threshold over a longer window (3-5s instead of <1s)
  3. Long-lie detection — person remains on floor >60s after initial fall;
     escalates severity the longer they stay down
  4. Multi-target fall tracking — tracks each LD2450 target independently
     so a caregiver falling near a patient is not lost
  5. Acoustic-confirmed fall detection — fuses sudden acoustic thud
     (high crest factor + low-band energy) with radar drop for boost
  6. Recovery detection — detects when person stands back up after a
     fall; auto-resolves the alert and logs the recovery event
  7. Sliding window confidence decay — older evidence weighs exponentially
     less, preventing stale data from inflating confidence
  8. Clean _extract_y_meters() helper — replaces fragile float/int
     conversion logic

PHYSICAL CONSIDERATIONS
-----------------------
  - Mount sensor 2.2m high, tilted 20° down for best vertical discrimination
  - One sensor covers ~6m radius; two sensors eliminate blind spots
  - Elderly fall patterns: slower fall velocity than young adults,
    so thresholds are lower than sports/young-adult systems
  - Slow falls (wall slides) are common in elderly — detect sustained
    descent, not just rapid drops

TEACHING NOTES
--------------
  - We use a sliding window of recent readings (deque) for context.
  - Confidence is computed from how many factors triggered and how
    strongly each threshold was exceeded.
  - The "stillness after fall" requirement is critical — without it,
    someone dropping a heavy box would trigger a false positive.
  - All distances are in meters, velocities in m/s.
  - Multi-target tracking: each target gets its own history deque,
    so a caregiver falling near a patient is tracked independently.
  - Acoustic confirmation: a thud sound (high crest factor + low-band
    energy spike) coinciding with a radar drop boosts confidence.
═══════════════════════════════════════════════════════════════════════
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
    # Improvement 3: Long-lie tracking
    target_id: int = 0           # Which target this result refers to
    lie_duration_s: float = 0.0  # How long person has been on floor
    # Improvement 5: Acoustic confirmation
    acoustic_confirmed: bool = False
    # Improvement 6: Recovery detection
    recovered: bool = False       # Person stood back up after a fall


class _TargetTracker:
    """
    Improvement 4: Per-target tracking state.

    Each LD2450 target gets its own history deque, fall state, and
    lie-duration timer. This allows tracking multiple people
    independently (e.g., caregiver + patient).
    """

    def __init__(self, target_id: int, window_s: float) -> None:
        self.target_id = target_id
        self.history: deque[tuple[datetime, dict[str, Any]]] = deque()
        self._window_s = window_s
        self.last_fall_time: Optional[datetime] = None
        self.pending_fall: Optional[dict[str, Any]] = None
        self.pending_fall_time: Optional[datetime] = None
        # Improvement 3: Long-lie tracking
        self.fall_detected_time: Optional[datetime] = None  # When fall first detected
        self.lie_duration_s: float = 0.0
        # Improvement 6: Recovery tracking
        self.recovery_detected: bool = False

    def prune(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=self._window_s)
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def reset(self) -> None:
        self.history.clear()
        self.last_fall_time = None
        self.pending_fall = None
        self.pending_fall_time = None
        self.fall_detected_time = None
        self.lie_duration_s = 0.0
        self.recovery_detected = False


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
    DROP_TIME_MAX_S: float = 1.0         # Must drop this fast to count (fast fall)
    MIN_VELOCITY_MS: float = -1.5        # Downward (negative) threshold (fast fall)
    STILLNESS_DURATION_S: float = 3.0    # Must remain still this long
    STILLNESS_VELOCITY_MAX: float = 0.2  # Max movement during stillness
    HISTORY_WINDOW_S: float = 10.0       # How much history to retain
    COOLDOWN_S: float = 10.0             # Minimum between fall alerts

    # Improvement 2: Slow-fall parameters
    SLOW_FALL_WINDOW_S: float = 5.0       # Slower descent over 5 seconds
    SLOW_FALL_VELOCITY_MS: float = -0.3   # Gentle downward movement threshold
    SLOW_FALL_MIN_DESCENT_M: float = 0.5  # Must descend at least 0.5m

    # Improvement 3: Long-lie parameters
    LONG_LIE_THRESHOLD_S: float = 60.0   # >60s on floor = long lie
    LONG_LIE_ESCALATION_S: float = 300.0  # >5 min = critical escalation

    # Improvement 7: Confidence decay
    DECAY_HALF_LIFE_S: float = 5.0      # Evidence loses half its weight every 5s

    def __init__(self, history_window_s: float = HISTORY_WINDOW_S) -> None:
        self._history_window_s = history_window_s
        # Improvement 4: Multi-target tracking
        self._trackers: dict[int, _TargetTracker] = {}
        # General fallback tracker for LD2410B (single target)
        self._fallback_tracker = _TargetTracker(0, history_window_s)

    def _get_tracker(self, target_id: int) -> _TargetTracker:
        """Get or create a tracker for the given target ID."""
        if target_id not in self._trackers:
            self._trackers[target_id] = _TargetTracker(target_id, self._history_window_s)
        return self._trackers[target_id]

    def process(
        self,
        reading: SensorReading,
        acoustic_reading: Optional[SensorReading] = None,
    ) -> FallDetectionResult:
        """
        Process a single mmWave reading and return fall detection result.

        Improvement 5: Now accepts an optional acoustic_reading for
        acoustic-confirmed fall detection.

        This method is safe to call at the sensor sampling rate (~10 Hz).
        It only returns a detection event once per actual fall (cooldown enforced).
        """
        payload = reading.payload
        now = reading.timestamp

        # Extract targets
        targets = self._extract_targets(payload)

        if not targets:
            # No target visible — can't detect falls with nobody present
            return FallDetectionResult(
                fall_detected=False,
                confidence=0.0,
                severity=Severity.INFO,
                timestamp=now,
                details={"reason": "no_target"},
            )

        # Improvement 5: Check for acoustic thud if provided
        acoustic_thud = False
        acoustic_details: dict[str, Any] = {}
        if acoustic_reading is not None:
            acoustic_thud, acoustic_details = self._check_acoustic_thud(acoustic_reading)

        # Process the most relevant target (highest fall risk)
        # For multi-target: process the one at floor level or with fastest descent
        best_result = FallDetectionResult(
            fall_detected=False, confidence=0.0, severity=Severity.INFO,
            timestamp=now, details={"reason": "no_significant_event"}
        )

        for target in targets:
            tid = target.get("id", 0)
            tracker = self._get_tracker(tid)

            # Add to sliding window
            tracker.history.append((now, target))
            tracker.prune(now)

            # Check cooldown
            if tracker.last_fall_time is not None:
                elapsed = (now - tracker.last_fall_time).total_seconds()
                if elapsed < self.COOLDOWN_S:
                    continue

            # Run multi-factor classification
            result = self._classify_fall(tracker, now, target, acoustic_thud)

            # Improvement 6: Recovery detection
            if tracker.fall_detected_time is not None and not result.fall_detected:
                y_m = self._extract_y_meters(target)
                if y_m >= self.STANDING_HEIGHT_M:
                    # Person stood back up!
                    result = FallDetectionResult(
                        fall_detected=False,
                        confidence=result.confidence,
                        severity=Severity.INFO,
                        timestamp=now,
                        details={**result.details, "reason": "recovery_detected"},
                        target_id=tid,
                        recovered=True,
                    )
                    tracker.fall_detected_time = None
                    tracker.lie_duration_s = 0.0
                    tracker.recovery_detected = True

            # Improvement 3: Long-lie escalation
            if tracker.fall_detected_time is not None:
                lie_s = (now - tracker.fall_detected_time).total_seconds()
                tracker.lie_duration_s = lie_s
                if lie_s >= self.LONG_LIE_ESCALATION_S:
                    result.severity = Severity.EMERGENCY
                    result.details["lie_duration_s"] = lie_s
                    result.details["long_lie_escalation"] = True
                elif lie_s >= self.LONG_LIE_THRESHOLD_S:
                    if result.severity == Severity.INFO:
                        result.severity = Severity.WARNING
                    result.details["lie_duration_s"] = lie_s
                    result.details["long_lie"] = True

            if result.fall_detected:
                tracker.last_fall_time = now
                if tracker.fall_detected_time is None:
                    tracker.fall_detected_time = now
                result.target_id = tid
                result.acoustic_confirmed = acoustic_thud

            # Keep the most severe result across all targets
            if result.fall_detected or result.severity.value == "emergency":
                best_result = result
                break
            elif result.severity.value == "warning" and best_result.severity.value == "info":
                best_result = result
            elif result.confidence > best_result.confidence:
                best_result = result

        return best_result

    def reset(self) -> None:
        """Clear all history and state (e.g., after calibration)."""
        self._trackers.clear()
        self._fallback_tracker.reset()

    # ── Improvement 8: Clean y_meters extraction ──────────────────────────
    @staticmethod
    def _extract_y_meters(target: dict[str, Any]) -> float:
        """
        Improvement 8: Clean, unified height extraction.

        Handles both LD2450 (y_cm field) and LD2410B (distance_m field)
        without the fragile float/int conversion logic of v0.1.
        """
        # LD2450: y_cm is direct vertical coordinate
        if "y_cm" in target:
            y = target["y_cm"]
            if isinstance(y, (int, float)):
                return float(y) / 100.0
            return 0.0

        # LD2410B: distance_m is the radial distance (approximate height
        # when sensor is ceiling-mounted looking down)
        if "distance_m" in target:
            d = target["distance_m"]
            if isinstance(d, (int, float)):
                return float(d)
            return 0.0

        return 0.0

    # ── Target Extraction ──────────────────────────────────────────────
    def _extract_targets(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Extract all targets from mmWave payload.
        Improvement 4: Returns a list of targets for multi-target tracking.
        """
        if not payload.get("presence", False):
            return []

        # LD2450: use the target list
        targets = payload.get("targets", [])
        if targets:
            return targets

        # LD2410B fallback: synthesize a single target
        distance_m = payload.get("distance_m", 0.0)
        velocity_ms = payload.get("velocity_ms", 0.0)
        if distance_m > 0:
            return [{
                "id": 0,
                "x_cm": 0,
                "y_cm": int(distance_m * 100),
                "distance_m": distance_m,
                "speed_ms": abs(velocity_ms),
                "speed_cms": int(abs(velocity_ms) * 100),
                "velocity_ms": velocity_ms,
                "resolution": payload.get("signal_strength", 50),
            }]

        return []

    # ── Improvement 5: Acoustic thud detection ────────────────────────────
    @staticmethod
    def _check_acoustic_thud(reading: SensorReading) -> tuple[bool, dict[str, Any]]:
        """
        Improvement 5: Detect a sudden thud sound that could indicate
        a fall impact.

        A thud is characterized by:
          - High crest factor (>4.0) — transient, not sustained
          - High low-band energy ratio (>0.5) — low frequency impact
          - High spectral flux — sudden new sound

        Returns (is_thud, details_dict).
        """
        payload = reading.payload
        crest = payload.get("crest_factor", 0.0)
        low_band = payload.get("low_band_energy", 0.0)
        spectral_flux = payload.get("spectral_flux", 0.0)

        is_thud = (
            crest > 4.0
            and low_band > 0.5
            and spectral_flux > 0.01
        )

        return is_thud, {
            "crest_factor": crest,
            "low_band_energy": low_band,
            "spectral_flux": spectral_flux,
        }

    # ── Internal: Fall Classification ───────────────────────────────────
    def _classify_fall(
        self,
        tracker: _TargetTracker,
        now: datetime,
        current: dict[str, Any],
        acoustic_thud: bool,
    ) -> FallDetectionResult:
        """
        Apply the multi-factor fall classifier.

        Factors:
          A) Standing prior: target was at standing height recently
          B) Current position at floor level
          C) Velocity during recent drop (fast fall OR slow fall)
          D) Stillness: target has remained near floor level for N seconds
          E) Acoustic thud (improvement 5 — bonus factor)
        """
        details: dict[str, Any] = {}

        # Factor A: Prior upright posture (Improvement 1: fixed timestamp)
        standing_prior = self._has_standing_prior(tracker, now)
        details["standing_prior"] = standing_prior

        # Factor B: Current position at floor level (Improvement 8: clean extraction)
        current_y_m = self._extract_y_meters(current)
        at_floor = current_y_m < self.FLOOR_HEIGHT_M
        details["current_y_m"] = current_y_m
        details["at_floor"] = at_floor

        # Factor C: Velocity during recent drop
        fast_velocity = self._recent_downward_velocity(tracker, now, fast=True)
        slow_velocity = self._recent_downward_velocity(tracker, now, fast=False)
        fast_triggered = fast_velocity <= self.MIN_VELOCITY_MS
        slow_triggered = self._check_slow_fall(tracker, now)
        details["fast_velocity_ms"] = fast_velocity
        details["fast_triggered"] = fast_triggered
        details["slow_triggered"] = slow_triggered
        velocity_triggered = fast_triggered or slow_triggered

        # Factor D: Stillness at floor level
        stillness_duration = self._measure_floor_stillness(tracker, now)
        stillness_triggered = stillness_duration >= self.STILLNESS_DURATION_S
        details["stillness_duration_s"] = stillness_duration
        details["stillness_triggered"] = stillness_triggered

        # Factor E: Acoustic thud (Improvement 5)
        details["acoustic_thud"] = acoustic_thud

        # Improvement 7: Confidence decay — older evidence weighs less
        confidence = 0.0
        if standing_prior:
            confidence += self._decayed_weight(tracker, now, "standing", 0.25)
        if at_floor:
            confidence += 0.25
        if velocity_triggered:
            if fast_triggered:
                excess = abs(fast_velocity) - abs(self.MIN_VELOCITY_MS)
                confidence += 0.25 + min(excess * 0.1, 0.15)
            else:
                # Slow fall: lower confidence boost
                confidence += 0.20
        if stillness_triggered:
            confidence += 0.25
        if acoustic_thud:
            # Improvement 5: Acoustic confirmation bonus
            confidence += 0.10

        confidence = min(confidence, 1.0)
        details["confidence_breakdown"] = {
            "standing_prior": standing_prior,
            "at_floor": at_floor,
            "velocity_triggered": velocity_triggered,
            "stillness_triggered": stillness_triggered,
            "acoustic_thud": acoustic_thud,
        }

        # Decision: require at least B+D, and total confidence > 0.7
        if at_floor and stillness_triggered and confidence >= 0.7:
            return FallDetectionResult(
                fall_detected=True,
                confidence=confidence,
                severity=Severity.EMERGENCY,
                timestamp=now,
                details=details,
                target_id=tracker.target_id,
                acoustic_confirmed=acoustic_thud,
            )

        # Warning tier: fall-like pattern but insufficient confidence
        if at_floor and velocity_triggered and confidence >= 0.4:
            return FallDetectionResult(
                fall_detected=False,
                confidence=confidence,
                severity=Severity.WARNING,
                timestamp=now,
                details={**details, "reason": "partial_fall_pattern"},
                target_id=tracker.target_id,
            )

        return FallDetectionResult(
            fall_detected=False,
            confidence=confidence,
            severity=Severity.INFO,
            timestamp=now,
            details=details,
            target_id=tracker.target_id,
        )

    # ── Improvement 7: Confidence decay ──────────────────────────────────
    def _decayed_weight(
        self,
        tracker: _TargetTracker,
        now: datetime,
        event_type: str,
        base_weight: float,
    ) -> float:
        """
        Improvement 7: Apply exponential decay to historical evidence.

        Older evidence in the history window weighs exponentially less,
        preventing stale data from inflating confidence.

        Decay formula: weight * 0.5^(age / half_life)
        """
        # Find the most recent occurrence of this event type
        # For standing_prior: find the most recent standing-height reading
        best_age = None
        for ts, target in reversed(tracker.history):
            y_m = self._extract_y_meters(target)
            if event_type == "standing" and y_m >= self.STANDING_HEIGHT_M:
                age = (now - ts).total_seconds()
                best_age = age
                break

        if best_age is None:
            # Use base weight if event found in current reading
            return base_weight

        # Improvement 7: Exponential decay
        # For very recent evidence (< 0.1s), skip decay to avoid
        # floating-point rounding pushing confidence below thresholds
        if best_age < 0.1:
            return base_weight

        decay = 0.5 ** (best_age / self.DECAY_HALF_LIFE_S)
        return base_weight * decay

    # ── Improvement 1: Fixed timestamp in _has_standing_prior ─────────────
    def _has_standing_prior(self, tracker: _TargetTracker, now: datetime) -> bool:
        """
        Check if target was standing (>1.2m) in the last few seconds.

        Improvement 1: Uses `now` (from reading.timestamp) instead of
        datetime.now() — fixes replay/historical data processing.
        """
        if not tracker.history:
            return False
        cutoff = now - timedelta(seconds=3.0)
        for ts, target in reversed(tracker.history):
            if ts < cutoff:
                break
            y_m = self._extract_y_meters(target)
            if y_m >= self.STANDING_HEIGHT_M:
                return True
        return False

    def _recent_downward_velocity(
        self, tracker: _TargetTracker, now: datetime, fast: bool = True
    ) -> float:
        """
        Find the most negative (downward) velocity in recent history.

        fast=True: look back DROP_TIME_MAX_S (1 second) for fast falls
        fast=False: look back SLOW_FALL_WINDOW_S (5 seconds) for slow falls
        """
        window = self.DROP_TIME_MAX_S if fast else self.SLOW_FALL_WINDOW_S
        cutoff = now - timedelta(seconds=window)
        min_velocity = 0.0
        for ts, target in reversed(tracker.history):
            if ts < cutoff:
                break
            vel_ms = target.get("speed_ms", 0.0)
            if "velocity_ms" in target:
                vel_ms = target["velocity_ms"]
            if vel_ms < min_velocity:
                min_velocity = vel_ms
        return min_velocity

    # ── Improvement 2: Slow-fall detection ────────────────────────────────
    def _check_slow_fall(self, tracker: _TargetTracker, now: datetime) -> bool:
        """
        Improvement 2: Detect a slow, sustained descent (wall slide,
        chair slide).

        A slow fall is characterized by:
          - Sustained downward movement over 3-5 seconds
          - Total descent > 0.5m
          - Velocity below the fast-fall threshold but consistently
            downward (negative)
        """
        cutoff = now - timedelta(seconds=self.SLOW_FALL_WINDOW_S)
        relevant = [
            (ts, t) for ts, t in tracker.history if ts >= cutoff
        ]
        if len(relevant) < 3:
            return False

        # Check total descent
        oldest_y = self._extract_y_meters(relevant[0][1])
        newest_y = self._extract_y_meters(relevant[-1][1])
        descent = oldest_y - newest_y

        if descent < self.SLOW_FALL_MIN_DESCENT_M:
            return False

        # Check that movement was consistently downward
        downward_count = 0
        for i in range(1, len(relevant)):
            prev_y = self._extract_y_meters(relevant[i-1][1])
            curr_y = self._extract_y_meters(relevant[i][1])
            if curr_y < prev_y:
                downward_count += 1

        # At least 60% of readings should show downward movement
        consistency = downward_count / max(len(relevant) - 1, 1)
        return consistency >= 0.6

    def _measure_floor_stillness(self, tracker: _TargetTracker, now: datetime) -> float:
        """
        Measure how long the target has remained near floor level
        with minimal movement. Returns duration in seconds.
        """
        if not tracker.history:
            return 0.0

        duration = 0.0
        prev_ts = now
        for ts, target in reversed(tracker.history):
            y_m = self._extract_y_meters(target)
            speed = target.get("speed_ms", 0.0)

            if y_m > self.FLOOR_HEIGHT_M or speed > self.STILLNESS_VELOCITY_MAX:
                break

            duration += (prev_ts - ts).total_seconds()
            prev_ts = ts

        return duration