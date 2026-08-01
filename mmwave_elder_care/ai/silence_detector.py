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

IMPROVEMENTS (15–19)
--------------------
  15. Weekday/weekend-aware active hours — a per-day-of-week schedule so
      weekends can start later and end later than weekdays.
  16. Time-of-day adaptive baseline — instead of a single EMA, we keep a
      24-element per-hour baseline vector.  Morning kitchen clatter,
      afternoon quiet, evening TV each get their own learned floor.
  17. Sudden-sound event detection — a short burst (gasp, groan, thud)
      followed by silence is medically significant.  We track peak/RMS
      ratio and recent burst events and flag them.
  18. Sensor-health cross-check — if mmWave reports *no* presence but the
      acoustic stream shows typical activity levels, we suspect the
      mmWave sensor is malfunctioning rather than declaring an empty room.
  19. Departure detection — transition from presence+activity to
      no-presence+silence during active hours means the person likely
      left home; we track the last-seen timestamp and flag extended
      absence.
═══════════════════════════════════════════════════════════════════
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import SensorReading, Severity


# ── Default per-day-of-week active-hours schedule ───────────────────────────
# Keys are Python weekday() integers: 0 = Monday … 6 = Sunday.
# Each entry is (active_hours_start, active_hours_end) in 24h clock hours.
# Weekends (5 = Saturday, 6 = Sunday) start and end one hour later by default,
# reflecting common elder routines (later rise, later bedtime on weekends).
# Teaching note: keeping this as a plain dict makes it trivial for a
# caregiver to override per-day schedules via the constructor.
DEFAULT_WEEKDAY_SCHEDULE: dict[int, tuple[int, int]] = {
    0: (7, 22),   # Monday
    1: (7, 22),   # Tuesday
    2: (7, 22),   # Wednesday
    3: (7, 22),   # Thursday
    4: (7, 23),   # Friday  — slightly later bedtime
    5: (8, 23),   # Saturday — later start & end
    6: (8, 22),   # Sunday  — later start
}


@dataclass
class SilenceAnalysisResult:
    """Result of abnormal silence detection analysis.

    New fields (improvements 15–19) are optional with defaults so that
    existing callers and tests that construct this dataclass positionally
    keep working.
    """
    abnormal_silence: bool
    confidence: float  # 0.0–1.0
    severity: Severity
    duration_s: float  # How long silence has persisted
    baseline_db: float
    current_db: float
    timestamp: datetime
    details: dict[str, Any] = field(default_factory=dict)
    # ── New fields (improvements 15–19) ────────────────────────────────────
    # 15: which day-of-week schedule slot was used
    day_of_week: Optional[int] = None
    # 16: the per-hour baseline segment that applied at this moment
    hour_baseline_db: Optional[float] = None
    # 17: sudden-sound event (gasp/groan/thud) detected this cycle
    sudden_event: Optional["SuddenSoundEvent"] = None
    # 18: sensor-health cross-check suspicion
    sensor_disagreement: bool = False
    # 19: departure / extended-absence flag
    departed: bool = False
    absence_duration_s: Optional[float] = None


@dataclass
class SuddenSoundEvent:
    """A short burst of acoustic energy that may be medically significant.

    Teaching note: a *gasp*, *groan*, or *thud* is characterised by a sharp
    peak that rises well above the RMS floor and then dies away quickly.
    We approximate this with the peak-to-RMS ratio (crest factor) and the
    burst duration in samples/seconds.  The ``kind`` field is a heuristic
    label — we cannot truly classify the sound without an ML model, but
    the ratio gives a useful first cut.
    """
    timestamp: datetime
    peak_db: float
    rms_db: float
    crest_factor: float       # peak_db - rms_db
    duration_s: float          # estimated burst length
    kind: str = "burst"        # heuristic: "thud", "gasp", "groan", "burst"
    severity: Severity = Severity.WARNING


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

    Improvements 15–19 add optional behaviour that is *off by default* for
    the simplest constructor signature, so existing code keeps working:

        # Enable per-day active-hours schedule (15)
        detector = SilenceDetector(active_hours_schedule=DEFAULT_WEEKDAY_SCHEDULE)

        # Enable per-hour adaptive baseline (16)
        detector = SilenceDetector(use_hourly_baseline=True)

        # Enable sudden-sound detection (17)
        detector = SilenceDetector(detect_sudden_events=True)

        # Enable sensor-health cross-check (18)
        detector = SilenceDetector(cross_check_sensors=True)

        # Enable departure detection (19)
        detector = SilenceDetector(detect_departure=True)
    """

    # ── Tuning parameters (unchanged from original) ────────────────────────
    SILENCE_THRESHOLD_DB: float = -55.0   # Instantaneous silence threshold
    MIN_SILENCE_DURATION_S: float = 600.0  # 10 minutes before alert
    ACTIVE_HOURS_START: int = 7           # 7 AM  (fallback when no schedule)
    ACTIVE_HOURS_END: int = 22            # 10 PM (fallback when no schedule)
    EMA_ALPHA: float = 0.05               # Slow adaptation factor
    MAX_HISTORY_MINUTES: int = 30         # Rolling window for variance

    # ── Tuning parameters for new features (15–19) ────────────────────────
    # 16: per-hour baseline — how many recent samples each hour-slot keeps
    HOURLY_BASELINE_SLOTS: int = 24
    HOURLY_BASELINE_MIN_SAMPLES: int = 5   # before this, fall back to global EMA
    HOURLY_EMA_ALPHA: float = 0.10          # faster than global (per-hour data is sparser)

    # 17: sudden-sound event detection
    SUDDEN_EVENT_CREST_THRESHOLD: float = 15.0  # dB above RMS ⇒ burst
    SUDDEN_EVENT_MIN_PEAK_DB: float = -35.0     # ignore quiet bursts
    SUDDEN_EVENT_WINDOW_S: float = 3.0          # seconds to look back
    SUDDEN_EVENT_COOLDOWN_S: float = 30.0       # avoid flagging every footstep
    # If a sudden event is followed by this much silence, escalate severity
    SUDDEN_EVENT_SILENCE_FOLLOWUP_S: float = 60.0

    # 18: sensor-health cross-check
    SENSOR_DISAGREE_MIN_SAMPLES: int = 10      # need this many recent readings
    SENSOR_DISAGREE_RATIO: float = 0.7         # fraction showing acoustic activity
    SENSOR_DISAGREE_ACTIVITY_DB: float = -40.0  # dB above which = "activity"

    # 19: departure detection
    DEPARTURE_MIN_ACTIVITY_S: float = 120.0    # need prior activity this long
    DEPARTURE_FLAG_ABSENCE_S: float = 1800.0   # 30 min absence ⇒ alert
    DEPARTURE_MAX_ABSENCE_TRACK_H: float = 24.0  # track up to 24h of absence

    def __init__(
        self,
        baseline_db: Optional[float] = None,
        min_silence_duration_s: float = MIN_SILENCE_DURATION_S,
        *,
        # Improvement 15: per-day-of-week active-hours schedule
        active_hours_schedule: Optional[dict[int, tuple[int, int]]] = None,
        # Improvement 16: per-hour adaptive baseline
        use_hourly_baseline: bool = False,
        # Improvement 17: sudden-sound event detection
        detect_sudden_events: bool = False,
        # Improvement 18: sensor-health cross-check
        cross_check_sensors: bool = False,
        # Improvement 19: departure detection
        detect_departure: bool = False,
    ) -> None:
        self.baseline_db = baseline_db  # Learned during calibration (global EMA)
        self._min_silence_duration_s = min_silence_duration_s

        # Rolling history: (timestamp, rms_db, peak_db, presence)
        # Teaching note: we added peak_db to the tuple so sudden-event
        # detection (17) and sensor cross-check (18) can look back without
        # storing a second deque.
        self._history: deque[tuple[datetime, float, float, bool]] = deque()

        self._silence_start: Optional[datetime] = None
        self._alerted: bool = False  # Suppress duplicate alerts

        # ── Improvement 15: per-day-of-week schedule ───────────────────────
        # If None, we fall back to the original ACTIVE_HOURS_START/END pair
        # so behaviour is identical to the pre-improvement detector.
        self._active_hours_schedule: Optional[dict[int, tuple[int, int]]] = (
            dict(active_hours_schedule) if active_hours_schedule else None
        )

        # ── Improvement 16: per-hour baseline vector ────────────────────────
        # _hourly_baselines[hour] = list of recent rms_db samples (0–23)
        # We keep raw samples and compute the 25th-percentile floor on demand,
        # matching the philosophy of the global calibrate() method.
        self._use_hourly_baseline: bool = use_hourly_baseline
        self._hourly_baselines: list[list[float]] = [
            [] for _ in range(self.HOURLY_BASELINE_SLOTS)
        ]
        # EMA per hour for quick lookup (updated from samples)
        self._hourly_ema: list[Optional[float]] = [
            None for _ in range(self.HOURLY_BASELINE_SLOTS)
        ]

        # ── Improvement 17: sudden-sound event state ────────────────────────
        self._detect_sudden_events: bool = detect_sudden_events
        self._last_sudden_event: Optional[SuddenSoundEvent] = None
        self._last_sudden_event_ts: Optional[datetime] = None

        # ── Improvement 18: sensor-health cross-check state ────────────────
        self._cross_check_sensors: bool = cross_check_sensors
        self._sensor_disagree_streak: int = 0  # consecutive disagreeing samples

        # ── Improvement 19: departure detection state ─────────────────────
        self._detect_departure: bool = detect_departure
        self._last_seen_ts: Optional[datetime] = None
        self._activity_before_absence_s: float = 0.0
        self._departure_flagged: bool = False

    # ══════════════════════════════════════════════════════════════════════
    #  PUBLIC API
    # ══════════════════════════════════════════════════════════════════════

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
        peak_db = acoustic_payload.get("peak_db", rms_db)
        presence = mmwave_payload.get("presence", False)

        # ── Update rolling history (now includes peak_db) ──────────────────
        self._history.append((now, rms_db, peak_db, presence))
        self._prune_history(now)

        # ── Improvement 16: feed per-hour baseline ─────────────────────────
        hour_baseline = self._update_hourly_baseline(now, rms_db, presence)

        # ── Improvement 17: sudden-sound event detection ───────────────────
        sudden_event: Optional[SuddenSoundEvent] = None
        if self._detect_sudden_events:
            sudden_event = self._detect_sudden_event(now, rms_db, peak_db)

        # ── Improvement 18: sensor-health cross-check ─────────────────────
        sensor_disagree = False
        if self._cross_check_sensors:
            sensor_disagree = self._check_sensor_health(now, rms_db, presence)

        # ── Improvement 19: departure / absence tracking ──────────────────
        departed = False
        absence_duration_s: Optional[float] = None
        if self._detect_departure:
            departed, absence_duration_s = self._update_departure_state(
                now, rms_db, presence
            )

        # ── Adaptive baseline: global EMA (original behaviour) ─────────────
        # Teaching note: we keep the global EMA even when hourly baselines
        # are enabled, because it provides a stable fallback for hours that
        # haven't accumulated enough samples yet.
        if presence and -70.0 < rms_db < -30.0:
            if self.baseline_db is None:
                self.baseline_db = rms_db
            else:
                self.baseline_db = (
                    self.EMA_ALPHA * rms_db +
                    (1 - self.EMA_ALPHA) * self.baseline_db
                )

        # ── Determine effective baseline for this moment ──────────────────
        # If hourly baseline is available and has enough data, prefer it;
        # otherwise fall back to the global EMA.
        effective_baseline = hour_baseline if hour_baseline is not None else (
            self.baseline_db or -45.0
        )

        # ── Determine if currently silent ──────────────────────────────────
        is_silent = rms_db < self.SILENCE_THRESHOLD_DB

        # ── Improvement 15: active-hours check via per-day schedule ────────
        day_of_week = now.weekday()
        is_active_hours = self._is_active_hours(now)

        # ── Improvement 18 early-out: sensor disagreement ──────────────────
        # If the sensors disagree, the "silence" reading is unreliable; we
        # return an INFO result with the disagreement flagged rather than
        # potentially raising a false abnormal-silence alert.
        if sensor_disagree:
            self._silence_start = None
            self._alerted = False
            return SilenceAnalysisResult(
                abnormal_silence=False,
                confidence=0.0,
                severity=Severity.WARNING,
                duration_s=0.0,
                baseline_db=effective_baseline,
                current_db=rms_db,
                timestamp=now,
                details={
                    "reason": "sensor_disagreement",
                    "acoustic_activity": True,
                    "mmwave_presence": False,
                    "disagree_streak": self._sensor_disagree_streak,
                },
                day_of_week=day_of_week,
                hour_baseline_db=hour_baseline,
                sudden_event=sudden_event,
                sensor_disagreement=True,
                departed=departed,
                absence_duration_s=absence_duration_s,
            )

        # ── Improvement 19 early-out: departure / extended absence ──────────
        # If the person has departed, silence is *expected* — we surface it
        # as an INFO/WARNING departure event, not an abnormal-silence alert.
        if departed:
            self._silence_start = None
            self._alerted = False
            return SilenceAnalysisResult(
                abnormal_silence=False,
                confidence=min(
                    (absence_duration_s or 0.0) / self.DEPARTURE_FLAG_ABSENCE_S,
                    1.0,
                ),
                severity=(
                    Severity.WARNING
                    if (absence_duration_s or 0.0) >= self.DEPARTURE_FLAG_ABSENCE_S
                    else Severity.INFO
                ),
                duration_s=absence_duration_s or 0.0,
                baseline_db=effective_baseline,
                current_db=rms_db,
                timestamp=now,
                details={
                    "reason": "departure",
                    "last_seen": (
                        self._last_seen_ts.isoformat()
                        if self._last_seen_ts else None
                    ),
                    "absence_duration_s": absence_duration_s,
                    "activity_before_absence_s": self._activity_before_absence_s,
                },
                day_of_week=day_of_week,
                hour_baseline_db=hour_baseline,
                sudden_event=sudden_event,
                sensor_disagreement=False,
                departed=True,
                absence_duration_s=absence_duration_s,
            )

        # ── Core abnormal-silence logic (original, lightly extended) ──────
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

            # ── Improvement 17 escalation: sudden event then silence ────────
            # A gasp/groan/thud followed by persistent silence is more
            # urgent than silence alone.  Escalate severity when both occur.
            sudden_then_silence = (
                sudden_event is not None
                or (
                    self._last_sudden_event_ts is not None
                    and (now - self._last_sudden_event_ts).total_seconds()
                    <= self.SUDDEN_EVENT_SILENCE_FOLLOWUP_S
                )
            )

            if duration_s >= self._min_silence_duration_s and not self._alerted:
                self._alerted = True
                severity = (
                    Severity.EMERGENCY if sudden_then_silence else Severity.CRITICAL
                )
                return SilenceAnalysisResult(
                    abnormal_silence=True,
                    confidence=confidence,
                    severity=severity,
                    duration_s=duration_s,
                    baseline_db=effective_baseline,
                    current_db=rms_db,
                    timestamp=now,
                    details={
                        "reason": "persistent_silence_with_presence",
                        "active_hours": True,
                        "presence_confirmed": True,
                        "sudden_event_preceded": sudden_then_silence,
                    },
                    day_of_week=day_of_week,
                    hour_baseline_db=hour_baseline,
                    sudden_event=sudden_event or self._last_sudden_event,
                    sensor_disagreement=False,
                    departed=False,
                    absence_duration_s=None,
                )

            # Warning tier: approaching threshold
            if duration_s >= self._min_silence_duration_s * 0.5:
                return SilenceAnalysisResult(
                    abnormal_silence=False,
                    confidence=confidence * 0.5,
                    severity=Severity.WARNING,
                    duration_s=duration_s,
                    baseline_db=effective_baseline,
                    current_db=rms_db,
                    timestamp=now,
                    details={
                        "reason": "silence_building",
                        "active_hours": True,
                        "presence_confirmed": True,
                        "sudden_event_preceded": sudden_then_silence,
                    },
                    day_of_week=day_of_week,
                    hour_baseline_db=hour_baseline,
                    sudden_event=sudden_event or self._last_sudden_event,
                    sensor_disagreement=False,
                    departed=False,
                    absence_duration_s=None,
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
            baseline_db=effective_baseline,
            current_db=rms_db,
            timestamp=now,
            details={
                "reason": "normal",
                "is_silent": is_silent,
                "presence": presence,
                "active_hours": is_active_hours,
            },
            day_of_week=day_of_week,
            hour_baseline_db=hour_baseline,
            sudden_event=sudden_event,
            sensor_disagreement=False,
            departed=False,
            absence_duration_s=None,
        )

    def calibrate(self, readings: list[tuple[float, bool]]) -> float:
        """
        Learn baseline noise floor from calibration data.

        Args:
            readings: list of (rms_db, presence) tuples from a
                      calibration session during normal activity.

        Returns:
            Computed baseline_db (also stored in self.baseline_db).

        Teaching note: calibrate() only sets the *global* baseline.  The
        per-hour baselines (improvement 16) are learned online as real
        readings arrive, because a calibration session rarely spans all
        24 hours.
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
        """Clear detector state, including all improvement 15–19 state."""
        self._history.clear()
        self._silence_start = None
        self._alerted = False
        # 16
        self._hourly_baselines = [
            [] for _ in range(self.HOURLY_BASELINE_SLOTS)
        ]
        self._hourly_ema = [
            None for _ in range(self.HOURLY_BASELINE_SLOTS)
        ]
        # 17
        self._last_sudden_event = None
        self._last_sudden_event_ts = None
        # 18
        self._sensor_disagree_streak = 0
        # 19
        self._last_seen_ts = None
        self._activity_before_absence_s = 0.0
        self._departure_flagged = False

    # ══════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 15 — Weekday/weekend-aware active hours
    # ══════════════════════════════════════════════════════════════════════

    def set_active_hours_schedule(
        self, schedule: dict[int, tuple[int, int]]
    ) -> None:
        """Install or replace the per-day-of-week active-hours schedule.

        Args:
            schedule: mapping of ``weekday()`` int (0=Mon … 6=Sun) to
                      ``(start_hour, end_hour)`` in 24h clock.

        Teaching note: exposing this as a setter lets a caregiver app
        change the schedule at runtime (e.g., a holiday) without
        recreating the detector.
        """
        # Validate keys and hour ranges
        for day, (start, end) in schedule.items():
            if not (0 <= day <= 6):
                raise ValueError(f"Invalid weekday key {day}; must be 0–6")
            if not (0 <= start <= 24 and 0 <= end <= 24):
                raise ValueError(
                    f"Invalid hours ({start},{end}) for day {day}; must be 0–24"
                )
        self._active_hours_schedule = dict(schedule)

    def _is_active_hours(self, dt: datetime) -> bool:
        """Check if current time is within active (daytime) hours.

        Improvement 15: if a per-day-of-week schedule is configured, use
        the start/end pair for ``dt.weekday()``; otherwise fall back to
        the original ACTIVE_HOURS_START/END class attributes.
        """
        hour = dt.hour
        if self._active_hours_schedule is not None:
            start, end = self._active_hours_schedule.get(
                dt.weekday(), (self.ACTIVE_HOURS_START, self.ACTIVE_HOURS_END)
            )
        else:
            start, end = self.ACTIVE_HOURS_START, self.ACTIVE_HOURS_END
        return start <= hour < end

    # ══════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 16 — Time-of-day adaptive baseline
    # ══════════════════════════════════════════════════════════════════════

    def _update_hourly_baseline(
        self, now: datetime, rms_db: float, presence: bool
    ) -> Optional[float]:
        """Update and return the per-hour baseline for the current hour.

        We only learn from readings where the person is present and the
        sound level is plausible ambient (not silence, not a loud burst),
        mirroring the global EMA's guard.

        Returns the effective baseline dB for ``now.hour`` or ``None`` if
        the feature is disabled or insufficient data has accumulated.
        """
        if not self._use_hourly_baseline:
            return None

        hour = now.hour
        # Guard: only learn from plausible ambient samples
        if presence and -70.0 < rms_db < -30.0:
            self._hourly_baselines[hour].append(rms_db)
            # Keep a bounded window per hour (last 200 samples ≈ minutes)
            if len(self._hourly_baselines[hour]) > 200:
                self._hourly_baselines[hour] = self._hourly_baselines[hour][-200:]
            # Maintain a running EMA for quick lookup
            if self._hourly_ema[hour] is None:
                self._hourly_ema[hour] = rms_db
            else:
                self._hourly_ema[hour] = (
                    self.HOURLY_EMA_ALPHA * rms_db
                    + (1 - self.HOURLY_EMA_ALPHA) * self._hourly_ema[hour]
                )

        # Need a minimum number of samples before trusting the hourly value
        if len(self._hourly_baselines[hour]) < self.HOURLY_BASELINE_MIN_SAMPLES:
            return None

        # Use the 25th percentile of recent samples as the floor, matching
        # the global calibrate() philosophy.
        samples = sorted(self._hourly_baselines[hour])
        idx = int(len(samples) * 0.25)
        return samples[max(0, idx)]

    def get_hourly_baselines(self) -> list[Optional[float]]:
        """Return the 24-element per-hour baseline vector (for diagnostics).

        Teaching note: this is handy for a dashboard that wants to show
        the learned "normal sound floor" curve across the day.
        """
        result: list[Optional[float]] = []
        for hour in range(self.HOURLY_BASELINE_SLOTS):
            samples = self._hourly_baselines[hour]
            if len(samples) < self.HOURLY_BASELINE_MIN_SAMPLES:
                result.append(None)
            else:
                s = sorted(samples)
                idx = int(len(s) * 0.25)
                result.append(s[max(0, idx)])
        return result

    # ══════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 17 — Sudden sound event detection
    # ══════════════════════════════════════════════════════════════════════

    def _detect_sudden_event(
        self, now: datetime, rms_db: float, peak_db: float
    ) -> Optional[SuddenSoundEvent]:
        """Detect a short burst (gasp/groan/thud) in the current sample.

        Heuristic: the *crest factor* (peak − RMS) spikes during a burst.
        A sustained loud noise (TV) has a low crest factor; a sharp thud
        or gasp has a high one.  We also require the peak to exceed a
        minimum absolute level so we don't flag tiny clicks.

        Teaching note: a real classifier would feed spectral features
        (spectral centroid, rolloff, zero-crossing rate) into an ML
        model.  The crest factor is a cheap, zero-dependency approximation
        that works well enough to flag events for human review.
        """
        # Cooldown: don't fire on every sample of a long burst
        if (
            self._last_sudden_event_ts is not None
            and (now - self._last_sudden_event_ts).total_seconds()
            < self.SUDDEN_EVENT_COOLDOWN_S
        ):
            return None

        crest = peak_db - rms_db
        if (
            crest >= self.SUDDEN_EVENT_CREST_THRESHOLD
            and peak_db >= self.SUDDEN_EVENT_MIN_PEAK_DB
        ):
            # Heuristic kind label based on crest factor magnitude
            if crest >= 30.0:
                kind = "thud"      # very sharp transient
            elif crest >= 22.0:
                kind = "gasp"      # sharp vocal-like burst
            else:
                kind = "groan"     # moderate burst

            # Estimate burst duration from recent history: count contiguous
            # recent samples whose peak was elevated.
            burst_s = self._estimate_burst_duration(now)

            event = SuddenSoundEvent(
                timestamp=now,
                peak_db=peak_db,
                rms_db=rms_db,
                crest_factor=crest,
                duration_s=burst_s,
                kind=kind,
                severity=Severity.WARNING,
            )
            self._last_sudden_event = event
            self._last_sudden_event_ts = now
            return event

        return None

    def _estimate_burst_duration(self, now: datetime) -> float:
        """Estimate how long the current burst has lasted, in seconds.

        Looks back through history for contiguous elevated-peak samples
        ending at the most recent entry.
        """
        window_start = now - timedelta(seconds=self.SUDDEN_EVENT_WINDOW_S)
        elevated = 0
        # Walk backwards from the newest history entry
        for ts, _rms, peak, _pres in reversed(self._history):
            if ts < window_start:
                break
            if peak >= self.SUDDEN_EVENT_MIN_PEAK_DB:
                elevated += 1
            else:
                break
        # Approximate: assume ~1 sample per second (typical for this system)
        return float(elevated)

    # ══════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 18 — Sensor health cross-check
    # ══════════════════════════════════════════════════════════════════════

    def _check_sensor_health(
        self, now: datetime, rms_db: float, presence: bool
    ) -> bool:
        """Flag when acoustic shows activity but mmWave reports no presence.

        Logic: if mmWave says "no one is here" but the microphone hears
        typical activity-level sounds in the recent window, the mmWave
        sensor is probably malfunctioning (or severely occluded).  We
        require a *streak* of disagreeing samples to avoid reacting to a
        single noisy frame.

        Returns True if the sensors are currently disagreeing.
        """
        # Acoustic "activity" = sound above the activity threshold
        acoustic_active = rms_db >= self.SENSOR_DISAGREE_ACTIVITY_DB

        # Count recent readings where acoustic was active
        recent = [
            (ts, r, p)
            for ts, r, _pk, p in self._history
        ]
        if len(recent) < self.SENSOR_DISAGREE_MIN_SAMPLES:
            # Not enough data to judge yet
            self._sensor_disagree_streak = 0
            return False

        # Look at the most recent window of samples
        window = recent[-self.SENSOR_DISAGREE_MIN_SAMPLES:]
        active_count = sum(1 for _ts, r, _p in window if r >= self.SENSOR_DISAGREE_ACTIVITY_DB)
        activity_ratio = active_count / len(window)

        if not presence and acoustic_active and activity_ratio >= self.SENSOR_DISAGREE_RATIO:
            self._sensor_disagree_streak += 1
            # Require at least a short streak (2) to declare disagreement
            return self._sensor_disagree_streak >= 2
        else:
            # Reset streak when sensors agree
            self._sensor_disagree_streak = 0
            return False

    # ══════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 19 — Departure detection
    # ══════════════════════════════════════════════════════════════════════

    def _update_departure_state(
        self, now: datetime, rms_db: float, presence: bool
    ) -> tuple[bool, Optional[float]]:
        """Track presence→absence transitions and flag extended absence.

        A "departure" is: the person was present and active, then both
        presence and acoustic activity cease during active hours.  We
        track the last-seen timestamp and, if absence exceeds
        ``DEPARTURE_FLAG_ABSENCE_S``, flag it.

        Returns ``(departed, absence_duration_s)``.
        """
        is_active = rms_db >= self.SENSOR_DISAGREE_ACTIVITY_DB
        is_active_hours = self._is_active_hours(now)

        if presence and is_active:
            # Person is present and active — record activity and reset absence
            self._last_seen_ts = now
            if self._activity_before_absence_s == 0.0:
                # Start of a new activity period
                pass
            # Accumulate activity time (approximate: 1 sample ≈ 1 second)
            self._activity_before_absence_s += 1.0
            self._departure_flagged = False
            return (False, None)

        if presence and not is_active:
            # Present but quiet (e.g., reading, napping) — keep last-seen fresh
            self._last_seen_ts = now
            # Don't accumulate activity, but don't reset it either
            return (False, None)

        # ── No presence ───────────────────────────────────────────────────
        if self._last_seen_ts is None:
            # We've never seen the person — nothing to flag yet
            return (False, None)

        absence_s = (now - self._last_seen_ts).total_seconds()

        # Only consider it a "departure" if there was prior activity and
        # we're in active hours (at night, absence is normal sleep).
        prior_activity = self._activity_before_absence_s >= self.DEPARTURE_MIN_ACTIVITY_S
        if not prior_activity or not is_active_hours:
            # Reset activity accumulator when we leave active hours or had
            # no real activity period.
            if not is_active_hours:
                self._activity_before_absence_s = 0.0
            return (False, absence_s)

        # Absence during active hours after prior activity = departed
        # Flag once the absence is long enough to be meaningful.
        if absence_s >= self.DEPARTURE_FLAG_ABSENCE_S:
            self._departure_flagged = True
            return (True, absence_s)

        # Departure in progress but not yet long enough to flag
        return (False, absence_s)

    # ══════════════════════════════════════════════════════════════════════
    #  Internal Helpers (original)
    # ══════════════════════════════════════════════════════════════════════

    def _prune_history(self, now: datetime) -> None:
        """Remove history older than MAX_HISTORY_MINUTES."""
        cutoff = now - timedelta(minutes=self.MAX_HISTORY_MINUTES)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()