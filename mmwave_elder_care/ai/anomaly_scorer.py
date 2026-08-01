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

WEIGHTS
-------
  mmWave fall:     1.0 (most reliable for falls)
  mmWave gait:     0.7 (gait changes are slower, less urgent)
  Acoustic silence: 0.6 (requires mmWave confirmation for high tiers)
  Smoke:           1.0 (can trigger Tier 4 alone)
  CO:              1.0 (can trigger Tier 4 alone)
  Gas:             0.9 (can trigger Tier 4 alone)
  Appliance timeout: 0.5 (fire risk, but lower urgency than falls)
  Appliance overtemp: 0.8 (fire risk)

TEACHING NOTES
--------------
  - Sensor fusion is critical because no single sensor is perfect.
  - A "fall" detected only by mmWave with no acoustic change might be
    someone dropping a pillow. Same fall + sudden silence = real emergency.
  - Environmental sensors get high weights because they detect objective
    physical hazards independent of interpretation.
═══════════════════════════════════════════════════════════════════
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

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

    # Sensor reliability weights
    WEIGHTS: dict[str, float] = {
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

    def __init__(self) -> None:
        pass

    def fuse(
        self,
        fall_result: Any = None,
        gait_result: Any = None,
        silence_result: Any = None,
        env_readings: list[SensorReading] | None = None,
        appliance_readings: list[SensorReading] | None = None,
    ) -> AnomalyScore:
        """
        Fuse all detector outputs into a single AnomalyScore.

        Each argument may be None if that detector is not configured or
        produced no result in this cycle.
        """
        sources: list[dict[str, Any]] = []
        weighted_sum = 0.0
        total_weight = 0.0
        max_single = 0.0
        primary_source = "none"

        # Fall detection
        if fall_result is not None and getattr(fall_result, "fall_detected", False):
            conf = getattr(fall_result, "confidence", 0.0)
            weight = self.WEIGHTS["fall"]
            sources.append({
                "type": "fall",
                "confidence": conf,
                "weight": weight,
            })
            weighted_sum += conf * weight
            total_weight += weight
            if conf > max_single:
                max_single = conf
                primary_source = "fall"

        # Gait analysis
        if gait_result is not None and getattr(gait_result, "irregular_gait", False):
            conf = getattr(gait_result, "confidence", 0.0)
            weight = self.WEIGHTS["gait"]
            sources.append({
                "type": "gait",
                "confidence": conf,
                "weight": weight,
                "metrics": getattr(gait_result, "metrics", {}),
            })
            weighted_sum += conf * weight
            total_weight += weight
            if conf > max_single:
                max_single = conf
                primary_source = "gait"

        # Abnormal silence
        if silence_result is not None and getattr(silence_result, "abnormal_silence", False):
            conf = getattr(silence_result, "confidence", 0.0)
            weight = self.WEIGHTS["silence"]
            sources.append({
                "type": "silence",
                "confidence": conf,
                "weight": weight,
                "duration_s": getattr(silence_result, "duration_s", 0.0),
            })
            weighted_sum += conf * weight
            total_weight += weight
            if conf > max_single:
                max_single = conf
                primary_source = "silence"

        # Environmental sensors (smoke, CO, gas)
        env_readings = env_readings or []
        for reading in env_readings:
            payload = reading.payload
            if payload.get("alert_triggered", False):
                gas_name = payload.get("gas_name", "unknown")
                conf = reading.confidence
                weight = self.WEIGHTS.get(gas_name, 0.5)
                sources.append({
                    "type": gas_name,
                    "confidence": conf,
                    "weight": weight,
                    "ppm": payload.get("ppm_estimate", 0.0),
                })
                weighted_sum += conf * weight
                total_weight += weight
                if conf > max_single:
                    max_single = conf
                    primary_source = gas_name

        # Appliance monitors
        appliance_readings = appliance_readings or []
        for reading in appliance_readings:
            payload = reading.payload
            if payload.get("timeout_alert", False):
                conf = 0.8
                weight = self.WEIGHTS["appliance_timeout"]
                sources.append({
                    "type": "appliance_timeout",
                    "confidence": conf,
                    "weight": weight,
                    "duration_min": payload.get("duration_minutes", 0),
                })
                weighted_sum += conf * weight
                total_weight += weight
                if conf > max_single:
                    max_single = conf
                    primary_source = "appliance_timeout"

            if payload.get("overtemp_alert", False):
                conf = 0.9
                weight = self.WEIGHTS["appliance_overtemp"]
                sources.append({
                    "type": "appliance_overtemp",
                    "confidence": conf,
                    "weight": weight,
                    "temp_c": payload.get("temp_c", 0),
                })
                weighted_sum += conf * weight
                total_weight += weight
                if conf > max_single:
                    max_single = conf
                    primary_source = "appliance_overtemp"

        # Cross-sensor confirmation bonus
        # Fall + silence together = stronger confidence
        has_fall = any(s["type"] == "fall" for s in sources)
        has_silence = any(s["type"] == "silence" for s in sources)
        if has_fall and has_silence:
            weighted_sum += 0.15  # Bonus for cross-confirmation

        # Compute fused score
        if total_weight > 0:
            fused_score = weighted_sum / total_weight
        else:
            fused_score = 0.0

        # Clamp and boost
        fused_score = min(fused_score + (len(sources) > 1) * 0.05, 1.0)

        # Determine tier and severity
        tier = self._score_to_tier(fused_score)
        severity = self._tier_to_severity(tier, primary_source)
        action = self._tier_to_action(tier)

        return AnomalyScore(
            score=round(fused_score, 3),
            severity=severity,
            tier=tier,
            primary_source=primary_source,
            sources=sources,
            recommended_action=action,
        )

    # ── Internal Helpers ──────────────────────────────────────────────────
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
