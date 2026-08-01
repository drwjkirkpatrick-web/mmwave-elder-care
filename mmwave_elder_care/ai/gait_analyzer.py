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
  - Stride frequency (Hz): how often steps occur (autocorrelation-based)
  - Cadence (steps/minute): standard clinical metric
  - Walking speed (m/s): average horizontal velocity during walking
  - Stride regularity (CV): coefficient of variation of step intervals
  - Posture: upright, stooped, cane-assisted (from height + stability + speed)
  - Freezing-of-gait (FOG): Parkinson's pattern detection
  - Step count (zero-crossing method): accurate regardless of path direction
  - Trend: week-over-week decline flagging for multi-day tracking

DETECTION LOGIC
---------------
An irregular gait alert triggers when:
  1. Stride frequency deviates >30% from baseline for >30 seconds
  2. Walking speed drops >40% below typical (possible fatigue/weakness)
  3. Stride regularity CV exceeds 0.3 (very irregular, shuffling, freezing)
  4. Freezing-of-gait detected (speed <0.2 m/s with high step attempts)
  5. Week-over-week speed decline of 5%+ sustained for 3+ weeks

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
    The autocorrelation function R(τ) measures how similar a signal is
    to itself at a lag τ. For a periodic walking signal, peaks in R(τ)
    occur at multiples of the stride period. We find the first
    significant peak (excluding lag 0) to determine stride frequency.
  - We store baseline per "person_label" (anonymous, e.g. "resident_a")
    so multiple residents can be tracked independently.
  - The "freezing of gait" (Parkinson's) pattern shows as sudden
    speed drop with increased step frequency — captured by the
    FOG detector which looks for speed <0.2 m/s combined with
    elevated step-frequency attempts (tremor-like oscillations).
  - Rolling overlapping windows (default 30s window, sliding by 10s)
    keep metrics continuous instead of resetting every 30 seconds,
    so short gaps don't lose accumulated context.
  - Zero-crossing step detection: by detrending the x-position signal
    (subtracting the moving average) and counting zero crossings,
    steps are detected regardless of walking path direction. This is
    more robust than a fixed threshold on raw position.
  - Multi-day trending: daily baseline snapshots are stored and
    compared week-over-week. A sustained 5%+ weekly speed decline for
    3+ weeks flags gradual functional decline — clinically important
    for early intervention.
  - Posture classification now uses three signals: average height,
    position variance (stability), and height-to-speed ratio, yielding
    upright / stooped / cane-assisted categories.
════════════════════════════════════════════════════════════
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import SensorReading, Severity


# ── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass
class GaitMetrics:
    """Computed gait characteristics for a time window."""
    stride_freq_hz: float = 0.0
    cadence_steps_per_min: float = 0.0
    avg_speed_ms: float = 0.0
    stride_regularity_cv: float = 0.0
    estimated_posture: str = "unknown"
    duration_s: float = 0.0
    # ── New fields (improvements 9–14), all default-valued for backward compat ──
    step_count: int = 0                  # Total steps detected in the window
    fog_detected: bool = False           # Freezing-of-gait flag
    fog_episodes: int = 0                # Number of FOG episodes in the window
    position_stability: float = 0.0     # 1/variance of x,y position (higher = more stable)
    trend_decline_weeks: int = 0         # Consecutive weeks of decline (0 = no decline)


@dataclass
class DailyBaselineSnapshot:
    """
    Snapshot of gait baseline for a single day.

    Stored once per day so we can compute week-over-week trends
    (improvement 12).
    """
    day: date
    avg_speed_ms: float
    stride_freq_hz: float
    stride_regularity_cv: float
    estimated_posture: str
    recorded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class GaitAnalysisResult:
    """Result of gait analysis with deviation flags."""
    irregular_gait: bool
    confidence: float
    severity: Severity
    metrics: GaitMetrics
    baseline_deviation: dict[str, float] = field(default_factory=dict)
    # ── New fields (improvements 9–14) ──
    fog_detected: bool = False            # Freezing-of-gait in this window
    trend_decline: bool = False           # Multi-week decline flagged
    trend_summary: str = ""               # Human-readable trend description
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ── GaitAnalyzer ─────────────────────────────────────────────────────────────

class GaitAnalyzer:
    """
    Analyzes mmWave position data to extract gait metrics and detect
    deviations from normal walking patterns.

    Usage:
        analyzer = GaitAnalyzer(baseline={"stride_freq_hz": 1.8, ...})
        result = analyzer.process(reading)
        if result.irregular_gait:
            alert_manager.dispatch(result)

    Improvements implemented (9–14):
      9.  Autocorrelation-based stride frequency (proper peak picking)
     10.  Freezing-of-gait (FOG) detection (Parkinson's pattern)
     11.  Rolling overlapping windows (continuous metrics, no reset)
     12.  Multi-day baseline trending (week-over-week decline)
     13.  Posture estimation via stability + height-to-speed ratio
     14.  Zero-crossing step detection on detrended x signal
    """

    # ── Tuning parameters ────────────────────────────────────────────────────
    WALKING_SPEED_MIN_MS: float = 0.3       # Below this = not walking
    WALKING_SPEED_MAX_MS: float = 1.8       # Above this = running/other
    WINDOW_DURATION_S: float = 30.0         # Analysis window length
    WINDOW_STEP_S: float = 10.0             # Rolling window slide interval (improvement 11)
    STRIDE_FREQ_MIN_HZ: float = 0.5         # Normal human walking
    STRIDE_FREQ_MAX_HZ: float = 2.5         # Upper bound
    FREQUENCY_DEVIATION_THRESHOLD: float = 0.30  # 30% deviation
    SPEED_DEVIATION_THRESHOLD: float = 0.40     # 40% drop
    REGULARITY_CV_THRESHOLD: float = 0.30        # Coefficient of variation

    # ── FOG detection parameters (improvement 10) ────────────────────────────
    FOG_SPEED_THRESHOLD_MS: float = 0.2    # Speed below this = near-stationary
    FOG_MIN_STEP_FREQ_HZ: float = 1.5      # High step-frequency attempts (tremor-like)
    FOG_MIN_EPISODE_S: float = 2.0         # Minimum episode duration to count as FOG

    # ── Rolling window / continuity parameters (improvement 11) ──────────────
    HISTORY_MAX_S: float = 60.0            # Max retained history (2× window for overlap)

    # ── Multi-day trending parameters (improvement 12) ───────────────────────
    TREND_WEEKLY_DECLINE_PCT: float = 0.05  # 5% per week
    TREND_MIN_WEEKS: int = 3                # 3+ weeks to flag
    TREND_MAX_SNAPSHOTS: int = 90          # Keep ~3 months of daily snapshots

    # ── Posture estimation parameters (improvement 13) ──────────────────────
    POSTURE_STOOP_HEIGHT_M: float = 1.0    # Below = likely stooped
    POSTURE_UPRIGHT_HEIGHT_M: float = 1.4  # Above = likely upright
    POSTURE_STABILITY_LOW: float = 0.3      # stability score below this = unstable (cane)
    POSTURE_HEIGHT_SPEED_RATIO_CANE: float = 2.5  # height/speed ratio above this → cane/stooped

    # ── Zero-crossing step detection parameters (improvement 14) ────────────
    ZC_MIN_STEP_INTERVAL_S: float = 0.25   # Min time between detected steps
    ZC_DETREND_WINDOW: int = 5             # Moving-average window for detrending (samples)
    ZC_MIN_AMPLITUDE_CM: float = 3.0        # Min signal amplitude to count a crossing

    def __init__(
        self,
        baseline: Optional[dict[str, Any]] = None,
        window_duration_s: float = WINDOW_DURATION_S,
        window_step_s: float = WINDOW_STEP_S,
    ) -> None:
        self.baseline = baseline or {}
        self._window_duration_s = window_duration_s
        self._window_step_s = window_step_s
        # Rolling history of (timestamp, target) pairs — improvement 11
        self._history: deque[tuple[datetime, dict[str, Any]]] = deque()
        # Step events from zero-crossing detection (improvement 14)
        self._step_events: list[datetime] = []
        self._last_step_time: Optional[datetime] = None
        # Last time we emitted an analysis (for rolling window cadence)
        self._last_analysis_time: Optional[datetime] = None
        # Multi-day baseline snapshots (improvement 12)
        self._daily_snapshots: list[DailyBaselineSnapshot] = []
        self._last_snapshot_day: Optional[date] = None
        # FOG episode tracking (improvement 10)
        self._fog_episode_active: bool = False
        self._fog_episode_start: Optional[datetime] = None
        self._fog_episode_count: int = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, reading: SensorReading) -> GaitAnalysisResult:
        """Process one mmWave reading and return gait analysis."""
        payload = reading.payload
        now = reading.timestamp

        target = self._extract_walking_target(payload)
        if target is None:
            # No walking person detected — flush old data but keep
            # multi-day snapshots (improvement 11: don't lose context)
            self._flush_if_expired(now)
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(),
                baseline_deviation={},
                timestamp=now,
            )

        # Add to rolling history (improvement 11)
        self._history.append((now, target))
        # Zero-crossing step detection (improvement 14)
        self._detect_step_zero_crossing(now, target)

        # Prune history beyond max retention window (rolling window)
        self._prune_history(now)

        # Rolling window analysis: emit analysis every window_step_s
        result = self._analyze_rolling_window(now)
        return result

    def reset(self) -> None:
        """Clear all gait tracking state (except multi-day snapshots)."""
        self._history.clear()
        self._step_events.clear()
        self._last_step_time = None
        self._last_analysis_time = None
        self._fog_episode_active = False
        self._fog_episode_start = None
        self._fog_episode_count = 0

    def reset_all(self) -> None:
        """Clear ALL state including multi-day snapshots."""
        self.reset()
        self._daily_snapshots.clear()
        self._last_snapshot_day = None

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

    def record_daily_snapshot(self, metrics: GaitMetrics) -> Optional[DailyBaselineSnapshot]:
        """
        Record a daily baseline snapshot for multi-day trending
        (improvement 12). Call this once per day (e.g., end of day).

        Returns the snapshot, or None if one already exists for today.
        """
        today = datetime.now(timezone.utc).date()
        if self._last_snapshot_day == today:
            return None  # Already recorded today

        snapshot = DailyBaselineSnapshot(
            day=today,
            avg_speed_ms=metrics.avg_speed_ms,
            stride_freq_hz=metrics.stride_freq_hz,
            stride_regularity_cv=metrics.stride_regularity_cv,
            estimated_posture=metrics.estimated_posture,
        )
        self._daily_snapshots.append(snapshot)
        self._last_snapshot_day = today

        # Cap stored snapshots
        if len(self._daily_snapshots) > self.TREND_MAX_SNAPSHOTS:
            self._daily_snapshots = self._daily_snapshots[-self.TREND_MAX_SNAPSHOTS:]

        return snapshot

    def get_trend(self) -> tuple[int, str]:
        """
        Compute week-over-week speed trend (improvement 12).

        Returns:
            (decline_weeks, summary_text)
            decline_weeks: number of consecutive weeks with >=5% speed decline
            summary_text: human-readable description
        """
        # Need at least 2 week buckets to compare. If we have few
        # snapshots, check how many distinct weeks they span.
        week_set = set()
        for snap in self._daily_snapshots:
            iso_year, iso_week, _ = snap.day.isocalendar()
            week_set.add(iso_year * 100 + iso_week)
        if len(week_set) < 2:
            return 0, "Insufficient data for trend (need >=2 weeks)"

        # Group snapshots by ISO week, averaging speed per week
        weekly_speeds: list[tuple[int, float]] = []  # (week_index, avg_speed)
        week_buckets: dict[int, list[float]] = {}
        for snap in self._daily_snapshots:
            # ISO week number — use isocalendar for a stable week key
            iso_year, iso_week, _ = snap.day.isocalendar()
            week_key = iso_year * 100 + iso_week
            week_buckets.setdefault(week_key, []).append(snap.avg_speed_ms)

        for week_key in sorted(week_buckets.keys()):
            speeds = week_buckets[week_key]
            avg = sum(speeds) / len(speeds) if speeds else 0.0
            weekly_speeds.append((week_key, avg))

        if len(weekly_speeds) < 2:
            return 0, "Insufficient weekly data for trend"

        # Count consecutive weeks of >=5% decline (most recent first)
        # Teaching note: we use a small epsilon (1e-6) to handle
        # floating-point rounding when the decline is exactly at the
        # threshold (e.g., 0.95^n compound decline computes to
        # 0.0499999... due to IEEE 754 representation).
        decline_weeks = 0
        for i in range(len(weekly_speeds) - 1, 0, -1):
            prev_speed = weekly_speeds[i - 1][1]
            curr_speed = weekly_speeds[i][1]
            if prev_speed <= 0:
                break
            decline_pct = (prev_speed - curr_speed) / prev_speed
            if decline_pct >= self.TREND_WEEKLY_DECLINE_PCT - 1e-6:
                decline_weeks += 1
            else:
                break  # Streak broken

        if decline_weeks > 0:
            summary = (
                f"Speed declining {self.TREND_WEEKLY_DECLINE_PCT*100:.0f}%+/week "
                f"for {decline_weeks} consecutive week(s)"
            )
        else:
            summary = "No sustained decline detected"

        return decline_weeks, summary

    # ── Internal: Target Extraction ────────────────────────────────────────────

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

    # ── Internal: Zero-Crossing Step Detection (improvement 14) ────────────────

    def _detect_step_zero_crossing(self, now: datetime, target: dict[str, Any]) -> None:
        """
        Detect steps using zero-crossing of the detrended x-position signal.

        Teaching notes (improvement 14):
          The raw x-position drifts as the person walks across the room.
          To find steps (the oscillation around the walking path), we
          detrend by subtracting a short moving average, then count
          zero crossings. Each crossing where the signal swings past a
          minimum amplitude counts as a step. This works regardless of
          walking direction (forward, backward, diagonal) because we
          measure the oscillation, not absolute position.

          This replaces the old fixed-threshold method (|x| > 15cm)
          which only counted steps when the person walked past a fixed
          point and missed steps for people walking in other directions.
        """
        x = target.get("x_cm", 0.0)
        # Normalize to float
        try:
            x_val = float(x)
        except (TypeError, ValueError):
            x_val = 0.0

        # We need enough history for detrending
        if len(self._history) < self.ZC_DETREND_WINDOW:
            return

        # Compute moving average of recent x values for detrending
        recent_x = []
        for _, t in list(self._history)[-self.ZC_DETREND_WINDOW:]:
            xv = t.get("x_cm", 0.0)
            try:
                recent_x.append(float(xv))
            except (TypeError, ValueError):
                recent_x.append(0.0)

        moving_avg = sum(recent_x) / len(recent_x) if recent_x else 0.0
        detrended = x_val - moving_avg  # Oscillation around the trend

        # Track previous detrended value for zero-crossing detection
        # We store the last detrended value as an attribute
        prev_detrended = getattr(self, "_prev_detrended", None)

        if prev_detrended is not None:
            # Zero crossing: sign change between previous and current
            crossed = (prev_detrended < 0 and detrended >= 0) or \
                      (prev_detrended > 0 and detrended <= 0)
            # Amplitude check: ensure it's a real step, not noise
            amplitude = abs(detrended - prev_detrended)
            if crossed and amplitude >= self.ZC_MIN_AMPLITUDE_CM:
                # Min interval check to avoid double-counting
                if self._last_step_time is None:
                    self._step_events.append(now)
                    self._last_step_time = now
                else:
                    elapsed = (now - self._last_step_time).total_seconds()
                    if elapsed >= self.ZC_MIN_STEP_INTERVAL_S:
                        self._step_events.append(now)
                        self._last_step_time = now

        self._prev_detrended = detrended  # type: ignore[attr-defined]

    # ── Internal: Rolling Window Management (improvement 11) ──────────────────

    def _prune_history(self, now: datetime) -> None:
        """
        Prune history older than HISTORY_MAX_S seconds.

        Teaching notes (improvement 11):
          Instead of clearing ALL history after each 30s window, we
          retain a rolling buffer of HISTORY_MAX_S seconds. This allows
          overlapping windows: each analysis uses the most recent 30s,
          but we never lose more than the slide interval (10s) of data.
          Short gaps (person briefly out of view) don't reset the entire
          analysis.
        """
        cutoff = now - timedelta(seconds=self.HISTORY_MAX_S)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
        # Prune step events similarly
        while self._step_events and self._step_events[0] < cutoff:
            self._step_events.pop(0)

    def _flush_if_expired(self, now: datetime) -> None:
        """Clear old data if no walking detected for a while."""
        if self._history:
            last = self._history[-1][0]
            if (now - last).total_seconds() > self.HISTORY_MAX_S:
                self._history.clear()
                self._step_events.clear()
                self._last_step_time = None
                self._last_analysis_time = None
                # Reset FOG episode state too
                self._fog_episode_active = False
                self._fog_episode_start = None

    # ── Internal: Window Analysis (improvement 11: rolling) ───────────────────

    def _analyze_rolling_window(self, now: datetime) -> GaitAnalysisResult:
        """
        Analyze the most recent rolling window of data.

        Teaching notes (improvement 11):
          The window covers the last _window_duration_s seconds of
          history. Analysis is emitted every _window_step_s seconds
          (overlapping windows), so metrics update continuously
          rather than in discrete 30s blocks. We never clear history
          after an analysis — it's pruned by time in _prune_history.
        """
        if len(self._history) < 10:
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(),
                baseline_deviation={},
                timestamp=now,
            )

        # Determine the window: last _window_duration_s of data
        window_start = now - timedelta(seconds=self._window_duration_s)
        window_history = [
            (ts, t) for ts, t in self._history if ts >= window_start
        ]
        window_step_events = [
            se for se in self._step_events if se >= window_start
        ]

        if len(window_history) < 10:
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(),
                baseline_deviation={},
                timestamp=now,
            )

        first_ts = window_history[0][0]
        duration_s = (now - first_ts).total_seconds()

        if duration_s < self._window_duration_s * 0.3:
            # Not enough data in the window yet
            return GaitAnalysisResult(
                irregular_gait=False,
                confidence=0.0,
                severity=Severity.INFO,
                metrics=GaitMetrics(duration_s=duration_s),
                baseline_deviation={},
                timestamp=now,
            )

        # Compute metrics using the windowed data
        metrics = self._compute_metrics(duration_s, window_history, window_step_events)

        # FOG detection (improvement 10)
        fog_detected, fog_episodes = self._detect_fog(now, window_history, metrics)
        metrics.fog_detected = fog_detected
        metrics.fog_episodes = fog_episodes

        # Multi-day trend (improvement 12)
        decline_weeks, trend_summary = self.get_trend()
        metrics.trend_decline_weeks = decline_weeks
        trend_decline_flag = decline_weeks >= self.TREND_MIN_WEEKS

        # Baseline comparison
        deviation, irregular, confidence = self._compare_to_baseline(metrics)

        # FOG also counts as irregular
        irregular = irregular or fog_detected
        # Multi-week decline also flags irregular
        irregular = irregular or trend_decline_flag

        # Severity escalation
        severity = Severity.INFO
        if irregular:
            severity = Severity.WARNING
        if confidence > 0.8 or fog_detected:
            severity = Severity.CRITICAL
        if trend_decline_flag:
            # Gradual decline is WARNING, not CRITICAL (chronic, not acute)
            if severity.value == "info":
                severity = Severity.WARNING

        # Record daily snapshot if it's a new day (improvement 12)
        self._maybe_record_daily_snapshot(metrics, now)

        # Update last analysis time for rolling cadence
        self._last_analysis_time = now

        return GaitAnalysisResult(
            irregular_gait=irregular,
            confidence=confidence,
            severity=severity,
            metrics=metrics,
            baseline_deviation=deviation,
            fog_detected=fog_detected,
            trend_decline=trend_decline_flag,
            trend_summary=trend_summary,
            timestamp=now,
        )

    # ── Internal: Metric Computation ──────────────────────────────────────────

    def _compute_metrics(
        self,
        duration_s: float,
        window_history: list[tuple[datetime, dict[str, Any]]],
        window_step_events: list[datetime],
    ) -> GaitMetrics:
        """
        Compute gait metrics from the given window of data.

        Teaching notes:
          - Stride frequency now uses autocorrelation (improvement 9)
            instead of simple step-count division.
          - Step count uses zero-crossing events (improvement 14).
          - Posture uses stability + height-to-speed ratio (improvement 13).
        """
        # ── Step count from zero-crossing events (improvement 14) ──
        step_count = len(window_step_events)

        # ── Stride frequency: autocorrelation-based (improvement 9) ──
        stride_freq_hz = self._autocorrelation_stride_freq(window_history)

        # Fall back to step-count method if autocorrelation fails
        if stride_freq_hz <= 0 and len(window_step_events) >= 2:
            intervals = [
                (window_step_events[i] - window_step_events[i - 1]).total_seconds()
                for i in range(1, len(window_step_events))
            ]
            avg_interval = sum(intervals) / len(intervals) if intervals else 0.0
            if avg_interval > 0:
                stride_freq_hz = 1.0 / avg_interval

        cadence = stride_freq_hz * 60.0

        # ── Stride regularity: CV of step intervals ──
        if len(window_step_events) >= 3:
            intervals = [
                (window_step_events[i] - window_step_events[i - 1]).total_seconds()
                for i in range(1, len(window_step_events))
            ]
            mean_interval = sum(intervals) / len(intervals)
            variance = sum((iv - mean_interval) ** 2 for iv in intervals) / len(intervals)
            std = math.sqrt(variance)
            cv = std / mean_interval if mean_interval > 0 else 0.0
        else:
            cv = 0.0

        # ── Average walking speed ──
        speeds = [t.get("speed_ms", 0) for _, t in window_history if t.get("speed_ms", 0) > 0]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0

        # ── Posture estimation (improvement 13) ──
        posture, stability = self._estimate_posture(window_history, avg_speed)

        return GaitMetrics(
            stride_freq_hz=round(stride_freq_hz, 2),
            cadence_steps_per_min=round(cadence, 1),
            avg_speed_ms=round(avg_speed, 2),
            stride_regularity_cv=round(cv, 3),
            estimated_posture=posture,
            duration_s=round(duration_s, 1),
            step_count=step_count,
            fog_detected=False,  # Set by _detect_fog later
            fog_episodes=0,       # Set by _detect_fog later
            position_stability=round(stability, 2),
            trend_decline_weeks=0,  # Set by get_trend later
        )

    # ── Internal: Autocorrelation Stride Frequency (improvement 9) ─────────────

    def _autocorrelation_stride_freq(
        self, window_history: list[tuple[datetime, dict[str, Any]]]
    ) -> float:
        """
        Compute stride frequency via autocorrelation of the x-position signal.

        Teaching notes (improvement 9):
          The autocorrelation R(τ) = Σ x(t)·x(t+τ) measures self-similarity
          at lag τ. For periodic walking, R(τ) peaks at the stride period
          and its multiples. We:

          1. Extract the x-position time series and its sample timestamps.
          2. Normalize (subtract mean) so we measure oscillation.
          3. Compute R(τ) for lags up to 2 seconds (stride period 0.4–2.0 s).
          4. Find the first significant peak after lag 0 → stride period.
          5. Stride frequency = 1 / stride_period.

          This is the same technique used in pedometer algorithms and
          is far more robust than counting threshold crossings, because
          it exploits the periodicity of the entire signal rather than
          relying on individual detection events.

          We use the timestamps to compute the effective sampling rate
          so the lag-to-frequency conversion is accurate even with
          irregular sampling intervals.
        """
        if len(window_history) < 10:
            return 0.0

        # Extract x-position series with timestamps
        times: list[float] = []
        x_vals: list[float] = []
        for ts, target in window_history:
            xv = target.get("x_cm", 0.0)
            try:
                x_vals.append(float(xv))
            except (TypeError, ValueError):
                x_vals.append(0.0)
            # Relative time in seconds from the first sample
            t_rel = (ts - window_history[0][0]).total_seconds()
            times.append(t_rel)

        if len(x_vals) < 10:
            return 0.0

        # Estimate effective sampling rate
        total_time = times[-1] - times[0] if len(times) > 1 else 0.0
        if total_time <= 0:
            return 0.0
        fs = len(x_vals) / total_time  # samples per second

        # Normalize: subtract mean (detrend DC component)
        mean_x = sum(x_vals) / len(x_vals)
        normalized = [x - mean_x for x in x_vals]

        # Variance for significance thresholding
        variance = sum(v * v for v in normalized) / len(normalized)
        if variance <= 0:
            return 0.0  # No oscillation (person standing still)

        # Compute autocorrelation for lags corresponding to 0.4–2.0 s
        # (human stride period range: 0.5–2.5 Hz)
        min_lag_s = 1.0 / self.STRIDE_FREQ_MAX_HZ  # 0.4 s
        max_lag_s = 1.0 / self.STRIDE_FREQ_MIN_HZ  # 2.0 s
        min_lag = max(1, int(min_lag_s * fs))
        max_lag = min(len(normalized) - 1, int(max_lag_s * fs))

        if max_lag <= min_lag:
            return 0.0

        # Compute R(τ) for each lag
        autocorr: list[tuple[int, float]] = []  # (lag, r_value)
        for lag in range(min_lag, max_lag + 1):
            # R(τ) = Σ x(t)·x(t+τ) for overlapping portion
            n = len(normalized) - lag
            if n <= 0:
                continue
            r = sum(normalized[i] * normalized[i + lag] for i in range(n)) / n
            # Normalize by variance for a 0–1 scale
            r_norm = r / variance if variance > 0 else 0.0
            autocorr.append((lag, r_norm))

        if not autocorr:
            return 0.0

        # Find peaks: local maxima above a significance threshold
        SIGNIFICANCE = 0.25  # R(τ) must exceed 0.25 to be a real peak
        peaks: list[tuple[int, float]] = []
        for i in range(1, len(autocorr) - 1):
            lag, r = autocorr[i]
            prev_r = autocorr[i - 1][1]
            next_r = autocorr[i + 1][1]
            if r > prev_r and r > next_r and r >= SIGNIFICANCE:
                peaks.append((lag, r))

        if not peaks:
            return 0.0

        # The first significant peak = fundamental stride period
        best_lag = peaks[0][0]
        stride_period_s = best_lag / fs if fs > 0 else 0.0
        if stride_period_s <= 0:
            return 0.0

        stride_freq = 1.0 / stride_period_s

        # Sanity check: within human walking range
        if self.STRIDE_FREQ_MIN_HZ <= stride_freq <= self.STRIDE_FREQ_MAX_HZ:
            return stride_freq
        return 0.0

    # ── Internal: FOG Detection (improvement 10) ───────────────────────────────

    def _detect_fog(
        self,
        now: datetime,
        window_history: list[tuple[datetime, dict[str, Any]]],
        metrics: GaitMetrics,
    ) -> tuple[bool, int]:
        """
        Detect freezing-of-gait (FOG) — Parkinson's disease pattern.

        Teaching notes (improvement 10):
          Freezing of gait is characterized by:
            - Speed drops below 0.2 m/s (person feels "stuck")
            - BUT step-frequency attempts remain high (1.5+ Hz)
              because the person tries to initiate steps (tremor-like
              leg oscillations) without actually moving forward.

          This is the opposite of normal slow walking (where both speed
          and step frequency drop together). The mismatch between low
          speed and high step-frequency attempts is the FOG signature.

          We detect FOG episodes by scanning the window for segments
          where speed < 0.2 m/s while step frequency remains high. An
          episode must persist for at least FOG_MIN_EPISODE_S seconds.

          Returns (fog_in_current_window, total_episode_count).
        """
        fog_episodes = self._fog_episode_count

        # Check the most recent segment for FOG conditions
        # Use the last few seconds of the window for a real-time check
        recent_segment = window_history[-min(15, len(window_history)):] \
            if window_history else []

        if not recent_segment:
            return False, fog_episodes

        # Compute recent average speed
        recent_speeds = [
            abs(t.get("speed_ms", 0)) for _, t in recent_segment
            if t.get("speed_ms", 0) != 0
        ]
        recent_speeds = [s for s in recent_speeds if s > 0]
        recent_avg_speed = sum(recent_speeds) / len(recent_speeds) if recent_speeds else 0.0

        # Current stride frequency (from metrics or step events)
        current_freq = metrics.stride_freq_hz

        # FOG condition: low speed + high step-frequency attempts
        is_fog_condition = (
            recent_avg_speed > 0
            and recent_avg_speed < self.FOG_SPEED_THRESHOLD_MS
            and current_freq >= self.FOG_MIN_STEP_FREQ_HZ
        )

        # Also consider the case where speed is very low but we see
        # many rapid zero-crossings (step attempts) even if the
        # autocorrelation freq is moderate — count recent step events
        recent_step_count = len([
            se for se in self._step_events
            if (now - se).total_seconds() <= 5.0  # last 5 seconds
        ])
        # If 4+ steps in 5s while barely moving → FOG-like
        if recent_avg_speed < self.FOG_SPEED_THRESHOLD_MS and recent_step_count >= 4:
            is_fog_condition = True

        # Episode tracking: track start/end for minimum duration
        if is_fog_condition:
            if not self._fog_episode_active:
                self._fog_episode_active = True
                self._fog_episode_start = now
        else:
            # FOG condition ended — check if it was long enough to count
            if self._fog_episode_active and self._fog_episode_start is not None:
                episode_duration = (now - self._fog_episode_start).total_seconds()
                if episode_duration >= self.FOG_MIN_EPISODE_S:
                    self._fog_episode_count += 1
                    fog_episodes = self._fog_episode_count
                self._fog_episode_active = False
                self._fog_episode_start = None

        # If FOG is currently active and has lasted long enough, flag it
        fog_in_window = False
        if self._fog_episode_active and self._fog_episode_start is not None:
            episode_duration = (now - self._fog_episode_start).total_seconds()
            if episode_duration >= self.FOG_MIN_EPISODE_S:
                fog_in_window = True

        return fog_in_window, fog_episodes

    # ── Internal: Posture Estimation (improvement 13) ──────────────────────────

    def _estimate_posture(
        self,
        window_history: list[tuple[datetime, dict[str, Any]]],
        avg_speed: float,
    ) -> tuple[str, float]:
        """
        Estimate posture using height, position stability, and
        height-to-speed ratio.

        Teaching notes (improvement 13):
          The old code used only average height (<1.0m = stooped,
          <1.4m = upright). This is fragile — a tall person stooping
          can still register >1.4m, and a short upright person can
          register <1.0m.

          The improved method combines three signals:

          1. Average height (y_cm) — the primary signal.
          2. Height stability — inverse of the variance of the y
             (vertical) position. We use HEIGHT variance, not x-position
             variance, because x oscillation is the normal walking
             stride pattern itself, not instability. A person whose
             height fluctuates (stooping and straightening) is less
             stable. High height variance → unsteady (cane-assisted).
          3. Height-to-speed ratio — a stooped person often walks slower
             relative to their height. A high ratio (tall but slow)
             suggests stooping or cane-assisted gait.

          Classification:
            - "stooped": low height OR high height-to-speed ratio
            - "cane-assisted": low height stability (fluctuating height)
            - "upright": good height + stable height + normal ratio
            - "unknown": insufficient data

          Returns (posture_label, stability_score).
          stability_score = 1.0 / (1.0 + height_variance) — higher
          means more stable (less height fluctuation).
        """
        # Collect heights (y_cm) for stability and height estimation
        heights_m: list[float] = []   # Heights in meters
        y_raw: list[float] = []       # Raw y_cm values for variance

        for _, t in window_history:
            y = t.get("y_cm", 0)
            if isinstance(y, (int, float)) and y > 0:
                heights_m.append(y / 100.0)  # Convert cm → meters
                y_raw.append(float(y))

        avg_height = sum(heights_m) / len(heights_m) if heights_m else 0.0

        # Height variance → stability score
        # We use HEIGHT (y) variance, not x-position variance, because
        # x oscillation is the normal stride pattern. Height fluctuation
        # indicates postural instability (stooping/straightening cycles).
        if len(y_raw) >= 3:
            mean_y = sum(y_raw) / len(y_raw)
            var_y = sum((y - mean_y) ** 2 for y in y_raw) / len(y_raw)
        else:
            var_y = 0.0

        # Stability score: higher = more stable.
        # Normalize height variance (in cm²) to a 0–1 scale.
        # var_y of ~50 cm² (±7cm height fluctuation) gives stability ~0.67.
        # var_y of ~200 cm² (±14cm) gives stability ~0.33.
        stability = 1.0 / (1.0 + var_y / 100.0) if var_y >= 0 else 0.0

        # Height-to-speed ratio (how slow relative to height)
        if avg_speed > 0 and avg_height > 0:
            height_speed_ratio = avg_height / avg_speed
        else:
            height_speed_ratio = 0.0

        # Classification logic — order matters (most specific first)
        if avg_height <= 0:
            posture = "unknown"
        elif avg_height < self.POSTURE_STOOP_HEIGHT_M:
            # Very low height → stooped
            posture = "stooped"
        elif avg_height >= self.POSTURE_UPRIGHT_HEIGHT_M:
            # Good height — check stability and ratio
            if stability < self.POSTURE_STABILITY_LOW and avg_speed > 0:
                # Good height but unstable (height fluctuating) → cane-assisted
                posture = "cane-assisted"
            elif height_speed_ratio > self.POSTURE_HEIGHT_SPEED_RATIO_CANE and avg_speed > 0:
                # Tall but very slow → likely stooped or cane-assisted
                posture = "cane-assisted"
            else:
                # Good height + acceptable stability + normal ratio → upright
                posture = "upright"
        else:
            # Moderate height (1.0–1.4m) — borderline
            if stability < self.POSTURE_STABILITY_LOW and avg_speed > 0:
                posture = "cane-assisted"
            elif height_speed_ratio > self.POSTURE_HEIGHT_SPEED_RATIO_CANE and avg_speed > 0:
                posture = "stooped"
            else:
                posture = "stooped" if stability < 0.3 else "upright"

        return posture, stability

    # ── Internal: Multi-day Snapshot Recording (improvement 12) ───────────────

    def _maybe_record_daily_snapshot(self, metrics: GaitMetrics, now: datetime) -> None:
        """
        Automatically record a daily snapshot if it's a new day.

        Teaching notes (improvement 12):
          We record one snapshot per day to track long-term trends.
          This is called automatically during analysis, but can also
          be triggered manually via record_daily_snapshot().
        """
        today = now.date()
        if self._last_snapshot_day == today:
            return  # Already recorded today

        # Only record if we have meaningful data (person was walking)
        if metrics.avg_speed_ms <= 0 or metrics.duration_s < 5.0:
            return

        snapshot = DailyBaselineSnapshot(
            day=today,
            avg_speed_ms=metrics.avg_speed_ms,
            stride_freq_hz=metrics.stride_freq_hz,
            stride_regularity_cv=metrics.stride_regularity_cv,
            estimated_posture=metrics.estimated_posture,
            recorded_at=now,
        )
        self._daily_snapshots.append(snapshot)
        self._last_snapshot_day = today

        # Cap stored snapshots
        if len(self._daily_snapshots) > self.TREND_MAX_SNAPSHOTS:
            self._daily_snapshots = self._daily_snapshots[-self.TREND_MAX_SNAPSHOTS:]

    # ── Internal: Baseline Comparison ─────────────────────────────────────────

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