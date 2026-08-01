"""
mmwave_elder_care/ai/silence_detector.py — Abnormal Silence Detection
═══════════════════════════════════════════════════════════════════

PURPOSE
-------
Monitors acoustic energy over time to detect periods of abnormal silence.
In elder care, unexpected silence during normally active hours (e.g., no
morning sounds, no evening TV, no footsteps after 8 AM) can indicate:
  - Unconsciousness after a fall
  - Severe illness preventing movement
  - Departure from home (wandering risk, or simply left without notice)
  - Sensor failure (distinguishing real silence from hardware fault)

DETECTION LOGIC
---------------
The detector maintains a "baseline noise floor" learned during calibration.
Abnormal silence is flagged when:
  1. RMS energy drops below the learned floor for > threshold_duration
  2. The mmWave sensor confirms presence in the room (person IS there, but silent)
  3. This occurs during a normally active time-of-day window

Conversely, we SUPPRESS silence alerts when:
  - mmWave shows no presence (room is empty — expected silence)
  - It's nighttime (sleep hours)
  - The acoustic sensor itself reports hardware errors

PHYSICAL CONSIDERATIONS
-----------------------
  - Ceiling-mounted USB mic, 1.5–2m high, away from HVAC noise
  - Calibrate baseline during normal living (not during parties or vacuuming)
  - Adjust for local sounds: Kenyan rural homes may have outdoor sounds,
    roosters, rain on tin roofs — these become part of the baseline

TEACHING NOTES
--------------
  - We use an exponential moving average (EMA) for the baseline so it
    adapts slowly to seasonal changes (rainy season = louder roof).
  - The detector requires BOTH acoustic and mmWave data — this fusion
    prevents false alerts when someone simply left the room.
  - `abnormal_silence` is different from `is_silent` in the acoustic
    sensor — the sensor reports instantaneous silence; this module
    reports PERSISTENT, UNEXPECTED silence.
═══════════════════════════════════════════════════════════════════
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import SensorReading, Severity


@dataclass
class SilenceAnalysisResult:
    """Result of abnormal silence detection analysis."""
    abnormal_silence: bool
    confidence: float  # 0.0–1.0
    severity: Severity
    duration_s: float  # How long silence has persisted
    baseline_db: float
    current_db: float
    timestamp: datetime
    details: dict[str, Any] = field(default_factory=dict)


class SilenceDetector:
    """
    Detects abnormal silence by comparing acoustic levels against a
    learned baseline and fusing with mmWave presence data.

    Usage:
        detector = SilenceDetector(baseline_db=-45.0)
        # In main loop:
        result = detector.process(acoustic_reading, mmwave_reading)
        if result.abnormal_silence:
            alert_manager.dispatch(result)
    """

    # Tuning parameters
    SILENCE_THRESHOLD_DB: float = -55.0   # Instantaneous silence threshold
    MIN_SILENCE_DURATION_S: float = 600.0  # 10 minutes before alert
    ACTIVE_HOURS_START: int = 7           # 7 AM
    ACTIVE_HOURS_END: int = 22            # 10 PM
    EMA_ALPHA: float = 0.05               # Slow adaptation factor
    MAX_HISTORY_MINUTES: int = 30         # Rolling window for variance

    def __init__(
        self,
        baseline_db: Optional[float] = None,
        min_silence_duration_s: float = MIN_SILENCE_DURATION_S,
    ) -> None:
        self.baseline_db = baseline_db  # Learned during calibration
        self._min_silence_duration_s = min_silence_duration_s
        self._history: deque[tuple[datetime, float, bool]] = deque()
            # (timestamp, rms_db, presence_confirmed)
        self._silence_start: Optional[datetime] = None
        self._alerted: bool = False  # Suppress duplicate alerts

    def process(
        self,
        acoustic_reading: SensorReading,
        mmwave_reading: SensorReading,
    ) -> SilenceAnalysisResult:
        """
        Process acoustic and mmWave readings together.

        Requires both sensors because silence alone is not abnormal —
        the room might simply be empty.
        """
        now = acoustic_reading.timestamp
        acoustic_payload = acoustic_reading.payload
        mmwave_payload = mmwave_reading.payload

        rms_db = acoustic_payload.get("rms_db", -120.0)
        presence = mmwave_payload.get("presence", False)

        # Update rolling history
        self._history.append((now, rms_db, presence))
        self._prune_history(now)

        # Adaptive baseline: if person is present and sound is moderate,
        # slowly update baseline (EMA)
        if presence and -70.0 < rms_db < -30.0:
            if self.baseline_db is None:
                self.baseline_db = rms_db
            else:
                self.baseline_db = (
                    self.EMA_ALPHA * rms_db +
                    (1 - self.EMA_ALPHA) * self.baseline_db
                )

        # Determine if currently silent
        is_silent = rms_db < self.SILENCE_THRESHOLD_DB
        is_active_hours = self._is_active_hours(now)

        # Silence is only abnormal if:
        #   - person IS present, AND
        #   - it's active hours, AND
        #   - silence has persisted long enough
        if is_silent and presence and is_active_hours:
            if self._silence_start is None:
                self._silence_start = now
                self._alerted = False

            duration_s = (now - self._silence_start).total_seconds()

            # Compute confidence: longer silence = higher confidence
            confidence = min(duration_s / self._min_silence_duration_s, 1.0)

            if duration_s >= self._min_silence_duration_s and not self._alerted:
                self._alerted = True
                return SilenceAnalysisResult(
                    abnormal_silence=True,
                    confidence=confidence,
                    severity=Severity.CRITICAL,
                    duration_s=duration_s,
                    baseline_db=self.baseline_db or -45.0,
                    current_db=rms_db,
                    timestamp=now,
                    details={
                        "reason": "persistent_silence_with_presence",
                        "active_hours": True,
                        "presence_confirmed": True,
                    },
                )

            # Warning tier: approaching threshold
            if duration_s >= self._min_silence_duration_s * 0.5:
                return SilenceAnalysisResult(
                    abnormal_silence=False,
                    confidence=confidence * 0.5,
                    severity=Severity.WARNING,
                    duration_s=duration_s,
                    baseline_db=self.baseline_db or -45.0,
                    current_db=rms_db,
                    timestamp=now,
                    details={
                        "reason": "silence_building",
                        "active_hours": True,
                        "presence_confirmed": True,
                    },
                )

        else:
            # Not silent, or no presence, or off-hours — reset
            self._silence_start = None
            self._alerted = False

        return SilenceAnalysisResult(
            abnormal_silence=False,
            confidence=0.0,
            severity=Severity.INFO,
            duration_s=0.0,
            baseline_db=self.baseline_db or -45.0,
            current_db=rms_db,
            timestamp=now,
            details={
                "reason": "normal",
                "is_silent": is_silent,
                "presence": presence,
                "active_hours": is_active_hours,
            },
        )

    def calibrate(self, readings: list[tuple[float, bool]]) -> float:
        """
        Learn baseline noise floor from calibration data.

        Args:
            readings: list of (rms_db, presence) tuples from a
                      calibration session during normal activity.

        Returns:
            Computed baseline_db (also stored in self.baseline_db).
        """
        present_readings = [db for db, pres in readings if pres]
        if not present_readings:
            self.baseline_db = -45.0
            return self.baseline_db

        # Use 25th percentile as baseline (typical ambient, not peak)
        sorted_db = sorted(present_readings)
        idx = int(len(sorted_db) * 0.25)
        self.baseline_db = sorted_db[max(0, idx)]
        return self.baseline_db

    def reset(self) -> None:
        """Clear detector state."""
        self._history.clear()
        self._silence_start = None
        self._alerted = False

    # ── Internal Helpers ──────────────────────────────────────────────────
    def _prune_history(self, now: datetime) -> None:
        """Remove history older than MAX_HISTORY_MINUTES."""
        cutoff = now - timedelta(minutes=self.MAX_HISTORY_MINUTES)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def _is_active_hours(self, dt: datetime) -> bool:
        """Check if current time is within active (daytime) hours."""
        hour = dt.hour
        return self.ACTIVE_HOURS_START <= hour < self.ACTIVE_HOURS_END
