"""
mmwave_elder_care/ai/anomaly_scorer.py — Multi-Sensor Anomaly Scoring
═══════════════════════════════════════════════════════════════════

PURPOSE
-------
Fuses outputs from multiple AI detectors (fall, gait, silence) and
sensor readings (smoke, CO, gas, appliance) into a unified anomaly score
with severity tiering. Prevents alert fatigue by requiring sufficient
evidence before escalation.

SEVERITY TIERS
--------------
  Tier 1 (INFO):    Normal monitoring, no action needed
  Tier 2 (WARNING): Unusual pattern, log but don't alert family yet
  Tier 3 (CRITICAL): Confirmed anomaly, alert family immediately
  Tier 4 (EMERGENCY): Life-threatening, alert family + escalate

FUSION LOGIC
------------
  - Each detector contributes a confidence [0.0, 1.0]
  - Weighted sum based on sensor reliability (mmWave > acoustic > environmental)
  - Cross-sensor confirmation boosts confidence (e.g., fall + silence = higher)
  - Single-sensor detections require higher confidence to reach Tier 3+
  - Environmental sensors (smoke/CO) can single-handedly trigger Tier 4

IMPROVEMENTS IMPLEMENTED (v0.2.0)
---------------------------------
  20. Temporal correlation between sensor events — events from different
      sensors within a configurable time window correlate; fall at T=0 +
      silence at T=5s = stronger signal
  21. Context-aware weight adaptation — reduce fall weight during known
      exercise periods; increase silence weight during typically
      active hours
  22. Bayesian probability fusion — replace weighted average with naive
      Bayes combination of independent sensor probabilities
  23. "All clear" downgrade mechanism — when anomaly conditions normalize,
      emit a resolution event that downgrades the active alert tier

TEACHING NOTES
--------------
  - Sensor fusion is critical because no single sensor is perfect.
  - A "fall" detected only by mmWave with no acoustic change might be
    someone dropping a pillow. Same fall + sudden silence = real emergency.
  - Environmental sensors get high weights because they detect objective
    physical hazards independent of interpretation.
  - Bayesian fusion: P(anomaly|evidence) = P(evidence|anomaly)*P(anomaly)
    / P(evidence). We use a simplified naive Bayes where each sensor
    contributes an independent likelihood ratio.
═════════════════════════════════════════════════════════════════
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import SensorReading, Severity


@dataclass
class AnomalyScore:
    """Unified anomaly score from multi-sensor fusion."""
    score: float              # 0.0–1.0 fused confidence
    severity: Severity
    tier: int                 # 1–4
    primary_source: str       # Which detector/source triggered
    sources: list[dict[str, Any]] = field(default_factory=list)
    recommended_action: str = "none"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    is_resolution: bool = False  # Improvement 23: "all clear" signal
    prior_tier: int = 0          # Previous tier (for resolution events)


@dataclass
class TemporalEvent:
    """Improvement 20: A timestamped sensor event for temporal correlation."""
    source: str        # "fall", "silence", "smoke", etc.
    timestamp: datetime
    confidence: float
    payload: dict[str, Any] = field(default_factory=dict)


class AnomalyScorer:
    """
    Fuses multi-sensor detector outputs into a unified anomaly score.

    Usage:
        scorer = AnomalyScorer()
        score = scorer.fuse(
            fall_result=fall_detector.process(...),
            gait_result=gait_analyzer.process(...),
            silence_result=silence_detector.process(...),
            env_readings=[smoke_reading, co_reading],
            appliance_readings=[stove_reading],
        )
        if score.tier >= 3:
            alert_manager.dispatch(score)
    """

    # Sensor reliability weights (base — adapted by context, improvement 21)
    BASE_WEIGHTS: dict[str, float] = {
        "fall": 1.0,
        "gait": 0.7,
        "silence": 0.6,
        "smoke": 1.0,
        "co": 1.0,
        "gas": 0.9,
        "appliance_timeout": 0.5,
        "appliance_overtemp": 0.8,
    }

    # Tier thresholds
    TIER_THRESHOLDS: list[float] = [0.0, 0.4, 0.65, 0.85]

    # Improvement 20: Temporal correlation window
    TEMPORAL_WINDOW_S: float = 30.0  # Events within 30s correlate

    # Improvement 22: Bayesian prior probabilities
    # P(anomaly) — base rate given a detector has fired (conditional prior)
    # We use a higher prior than the unconditional base rate because by
    # the time fuse() is called, a detector has already signalled something.
    # This is a practical Bayes choice, not a theoretical one.
    PRIOR_ANOMALY: float = 0.15   # ~15% conditional on a detector firing
    PRIOR_NORMAL: float = 0.85    # complement

    # Improvement 22: Likelihoods P(evidence|anomaly) and P(evidence|normal)
    # These are simplified sensor reliability estimates
    LIKELIHOODS: dict[str, tuple[float, float]] = {
        # (P(detected|anomaly), P(detected|normal)) — (sensitivity, false-positive rate)
        "fall":               (0.92, 0.05),
        "gait":                (0.75, 0.10),
        "silence":             (0.80, 0.08),
        "smoke":               (0.95, 0.01),
        "co":                  (0.97, 0.01),
        "gas":                 (0.90, 0.03),
        "appliance_timeout":   (0.70, 0.15),
        "appliance_overtemp":  (0.85, 0.05),
    }

    # Improvement 21: Context profiles for weight adaptation
    # (start_hour, end_hour, weight_multipliers)
    CONTEXT_PROFILES: dict[str, tuple[int, int, dict[str, float]]] = {
        "exercise":  (6, 8, {"fall": 0.6, "gait": 0.5}),    # Morning exercise: reduce fall/gait weight
        "active":    (8, 11, {"silence": 1.3}),             # Morning active: boost silence weight
        "lunch":     (11, 14, {"silence": 1.2}),
        "evening":   (17, 21, {"silence": 1.2}),            # Evening: boost silence weight
        "night":     (22, 7, {"silence": 0.3, "gait": 0.5}),# Night: reduce silence/gait weight
    }

    def __init__(self) -> None:
        # Improvement 20: Rolling event buffer for temporal correlation
        self._event_buffer: deque[TemporalEvent] = deque(maxlen=100)
        # Improvement 23: Track active tier for resolution detection
        self._active_tier: int = 1
        self._active_sources: set[str] = set()
        self._last_score: Optional[AnomalyScore] = None

    def fuse(
        self,
        fall_result: Any = None,
        gait_result: Any = None,
        silence_result: Any = None,
        env_readings: list[SensorReading] | None = None,
        appliance_readings: list[SensorReading] | None = None,
        now: Optional[datetime] = None,
    ) -> AnomalyScore:
        """
        Fuse all detector outputs into a single AnomalyScore.

        Each argument may be None if that detector is not configured or
        produced no result in this cycle.

        Improvement 20: Events are timestamped and correlated within
        TEMPORAL_WINDOW_S seconds.

        Improvement 21: Weights are adapted based on time of day context.

        Improvement 22: Uses naive Bayes probability fusion instead of
        simple weighted average.

        Improvement 23: Detects when anomaly conditions normalize and
        emits a resolution event.
        """
        now = now or datetime.now(timezone.utc)
        sources: list[dict[str, Any]] = []
        primary_source = "none"

        # ── Improvement 21: Context-aware weight adaptation ──────────────
        weights = self._adapt_weights(now)

        # ── Collect active sources (same logic as before, but using
        #    adapted weights) ─────────────────────────────────────────────
        active_events: list[TemporalEvent] = []

        # Fall detection
        if fall_result is not None and getattr(fall_result, "fall_detected", False):
            conf = getattr(fall_result, "confidence", 0.0)
            weight = weights["fall"]
            recovered = getattr(fall_result, "recovered", False)
            sources.append({
                "type": "fall",
                "confidence": conf,
                "weight": weight,
                "recovered": recovered,
            })
            active_events.append(TemporalEvent("fall", now, conf, {"recovered": recovered}))
            if conf > 0 and not recovered:
                primary_source = "fall"

        # Gait analysis
        if gait_result is not None and getattr(gait_result, "irregular_gait", False):
            conf = getattr(gait_result, "confidence", 0.0)
            weight = weights["gait"]
            sources.append({
                "type": "gait",
                "confidence": conf,
                "weight": weight,
                "metrics": getattr(gait_result, "metrics", {}),
            })
            active_events.append(TemporalEvent("gait", now, conf, {}))
            if conf > 0 and primary_source == "none":
                primary_source = "gait"

        # Abnormal silence
        if silence_result is not None and getattr(silence_result, "abnormal_silence", False):
            conf = getattr(silence_result, "confidence", 0.0)
            weight = weights["silence"]
            sources.append({
                "type": "silence",
                "confidence": conf,
                "weight": weight,
                "duration_s": getattr(silence_result, "duration_s", 0.0),
            })
            active_events.append(TemporalEvent("silence", now, conf, {}))
            if conf > 0 and primary_source == "none":
                primary_source = "silence"

        # Environmental sensors (smoke, CO, gas)
        env_readings = env_readings or []
        for reading in env_readings:
            payload = reading.payload
            if payload.get("alert_triggered", False):
                gas_name = payload.get("gas_name", "unknown")
                conf = reading.confidence
                weight = weights.get(gas_name, 0.5)
                sources.append({
                    "type": gas_name,
                    "confidence": conf,
                    "weight": weight,
                    "ppm": payload.get("ppm_estimate", 0.0),
                })
                active_events.append(TemporalEvent(gas_name, now, conf, {}))
                if conf > 0 and primary_source == "none":
                    primary_source = gas_name

        # Appliance monitors
        appliance_readings = appliance_readings or []
        for reading in appliance_readings:
            payload = reading.payload
            if payload.get("timeout_alert", False):
                conf = 0.8
                weight = weights["appliance_timeout"]
                sources.append({
                    "type": "appliance_timeout",
                    "confidence": conf,
                    "weight": weight,
                    "duration_min": payload.get("duration_minutes", 0),
                })
                active_events.append(TemporalEvent("appliance_timeout", now, conf, {}))
                if conf > 0 and primary_source == "none":
                    primary_source = "appliance_timeout"

            if payload.get("overtemp_alert", False):
                conf = 0.9
                weight = weights["appliance_overtemp"]
                sources.append({
                    "type": "appliance_overtemp",
                    "confidence": conf,
                    "weight": weight,
                    "temp_c": payload.get("temp_c", 0),
                })
                active_events.append(TemporalEvent("appliance_overtemp", now, conf, {}))
                if conf > 0 and primary_source == "none":
                    primary_source = "appliance_overtemp"

        # ── Improvement 20: Temporal correlation bonus ──────────────────
        # Add events to buffer and check for temporal clustering
        for evt in active_events:
            self._event_buffer.append(evt)
        temporal_bonus = self._compute_temporal_bonus(now)

        # ── Improvement 22: Bayesian probability fusion ──────────────────
        fused_score = self._bayesian_fusion(sources, active_events)

        # Apply temporal correlation bonus
        if temporal_bonus > 0:
            fused_score = min(fused_score + temporal_bonus, 1.0)

        # Multi-source bonus (original logic, retained)
        if len(sources) > 1:
            fused_score = min(fused_score + 0.05, 1.0)

        # Cross-sensor confirmation (fall + silence, retained)
        has_fall = any(s["type"] == "fall" for s in sources)
        has_silence = any(s["type"] == "silence" for s in sources)
        if has_fall and has_silence:
            fused_score = min(fused_score + 0.15, 1.0)

        # Determine tier and severity
        tier = self._score_to_tier(fused_score)
        severity = self._tier_to_severity(tier, primary_source)
        action = self._tier_to_action(tier)

        # ── Improvement 23: "All clear" downgrade mechanism ──────────────
        is_resolution = False
        prior_tier = self._active_tier
        if len(sources) == 0 and self._active_tier > 1:
            # Anomaly conditions have normalized — emit resolution
            is_resolution = True
            tier = max(1, self._active_tier - 1)  # Downgrade by one tier
            severity = Severity.INFO
            action = "log_resolution"
            fused_score = 0.0
            primary_source = "resolution"

        # Update active tracking
        if not is_resolution:
            self._active_tier = tier
            self._active_sources = {s["type"] for s in sources}
        else:
            self._active_tier = tier
            self._active_sources.clear()

        result = AnomalyScore(
            score=round(fused_score, 3),
            severity=severity,
            tier=tier,
            primary_source=primary_source,
            sources=sources,
            recommended_action=action,
            is_resolution=is_resolution,
            prior_tier=prior_tier,
        )
        self._last_score = result
        return result

    # ── Improvement 20: Temporal Correlation ─────────────────────────────
    def _compute_temporal_bonus(self, now: datetime) -> float:
        """
        Improvement 20: Compute bonus for temporally clustered events.

        If multiple different sensor sources fired within
        TEMPORAL_WINDOW_S seconds, they likely describe the same real
        event — boost the fused confidence.

        Returns a bonus in [0.0, 0.15].
        """
        cutoff = now - timedelta(seconds=self.TEMPORAL_WINDOW_S)
        recent = [
            e for e in self._event_buffer
            if e.timestamp >= cutoff and e.timestamp <= now
        ]

        # Count unique source types in the window
        source_types = set(e.source for e in recent if e.source != "resolution")

        if len(source_types) < 2:
            return 0.0

        # Bonus scales with number of correlated sources
        bonus = min(0.05 * (len(source_types) - 1), 0.15)
        return bonus

    # ── Improvement 21: Context-Aware Weight Adaptation ──────────────────
    def _adapt_weights(self, now: datetime) -> dict[str, float]:
        """
        Improvement 21: Adapt sensor weights based on time-of-day context.

        During exercise periods, fall detection weight is reduced (expected
    movement). During active hours, silence weight is increased (more
        notable). At night, silence and gait weights are reduced (sleep).

        Returns a copy of BASE_WEIGHTS with context-specific multipliers
        applied.
        """
        weights = dict(self.BASE_WEIGHTS)
        hour = now.hour

        # Find matching context profile
        for profile_name, (start, end, multipliers) in self.CONTEXT_PROFILES.items():
            if start < end:
                in_window = start <= hour < end
            else:
                # Wraps midnight (e.g. night: 22–7)
                in_window = hour >= start or hour < end

            if in_window:
                for source, multiplier in multipliers.items():
                    if source in weights:
                        weights[source] *= multiplier
                break  # Only apply first matching profile

        return weights

    # ── Improvement 22: Bayesian Probability Fusion ─────────────────────
    def _bayesian_fusion(
        self,
        sources: list[dict[str, Any]],
        active_events: list[TemporalEvent],
    ) -> float:
        """
        Improvement 22: Naive Bayes fusion of sensor evidence.

        For each active source, compute a likelihood ratio:
            LR = P(detected | anomaly) / P(detected | normal)

        Then combine via:
            posterior_odds = prior_odds * product(LR_i)
            P(anomaly | evidence) = posterior_odds / (1 + posterior_odds)

        Falls back to weighted average if likelihoods are missing.

        Teaching notes:
            - Bayes' rule: P(A|E) = P(E|A)*P(A) / P(E)
            - With multiple independent sensors (naive assumption):
              P(A|E1..En) ∝ P(A) * ∏ P(Ei|A)
            - Odds form is numerically more stable:
              posterior_odds = prior_odds * ∏ LR_i
        """
        if not sources:
            return 0.0

        # Prior odds = P(anomaly) / P(normal)
        prior_odds = self.PRIOR_ANOMALY / self.PRIOR_NORMAL

        # Compute likelihood ratios
        log_lr_sum = 0.0
        has_valid_likelihoods = False

        for src in sources:
            src_type = src["type"]
            conf = src["confidence"]

            likelihood = self.LIKELIHOODS.get(src_type)
            if likelihood is None:
                continue

            has_valid_likelihoods = True
            p_detect_anomaly, p_detect_normal = likelihood

            # Scale sensitivity by detector confidence
            # If the detector itself is only 50% confident, reduce the
            # likelihood ratio accordingly
            effective_sensitivity = p_detect_anomaly * conf
            effective_fpr = p_detect_normal * (1.0 - conf * 0.5)

            # Avoid division by zero
            effective_fpr = max(effective_fpr, 0.001)

            lr = effective_sensitivity / effective_fpr
            log_lr_sum += math.log(lr)

        if not has_valid_likelihoods:
            # Fallback to weighted average (original logic)
            weighted_sum = sum(s["confidence"] * s["weight"] for s in sources)
            total_weight = sum(s["weight"] for s in sources)
            return weighted_sum / total_weight if total_weight > 0 else 0.0

        # Posterior odds
        posterior_odds = prior_odds * math.exp(log_lr_sum)

        # Convert to probability
        posterior_prob = posterior_odds / (1.0 + posterior_odds)

        return min(posterior_prob, 1.0)

    # ── Internal Helpers (retained from v0.1) ───────────────────────────
    def _score_to_tier(self, score: float) -> int:
        """Map fused score to tier 1–4."""
        for tier, threshold in enumerate(self.TIER_THRESHOLDS):
            if score < threshold:
                return max(1, tier)
        return 4

    def _tier_to_severity(self, tier: int, primary_source: str) -> Severity:
        """Map tier to severity, with source-specific overrides."""
        if primary_source in ("smoke", "co", "gas") and tier >= 3:
            return Severity.EMERGENCY
        if primary_source == "fall" and tier >= 3:
            return Severity.EMERGENCY
        mapping = {
            1: Severity.INFO,
            2: Severity.WARNING,
            3: Severity.CRITICAL,
            4: Severity.EMERGENCY,
        }
        return mapping.get(tier, Severity.INFO)

    def _tier_to_action(self, tier: int) -> str:
        """Recommend action based on tier."""
        actions = {
            1: "none",
            2: "log_only",
            3: "alert_family",
            4: "alert_family_and_escalate",
        }
        return actions.get(tier, "none")

    def get_active_tier(self) -> int:
        """Improvement 23: Return the currently active alert tier."""
        return self._active_tier

    def reset(self) -> None:
        """Clear all state (e.g., after calibration or restart)."""
        self._event_buffer.clear()
        self._active_tier = 1
        self._active_sources.clear()
        self._last_score = None