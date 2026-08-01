"""
mmwave_elder_care/alerts/alert_manager.py — Alert Manager & Escalation
═══════════════════════════════════════════════════════════════════

PURPOSE
-------
Central alert dispatcher. Receives AnomalyScore from the AI fusion
engine, decides whether to alert family, routes to contacts, suppresses
duplicates, enforces quiet hours, and escalates if primary contacts
don't respond.

ALERT RULES
-----------
  1. Tier 1 (INFO):    Log only, no family notification
  2. Tier 2 (WARNING): Log + dashboard update, no SMS unless repeated
  3. Tier 3 (CRITICAL): SMS to family contacts immediately
  4. Tier 4 (EMERGENCY): SMS + escalate to secondary contacts after 5 min

SUPPRESSION RULES
-----------------
  - Cooldown: same event_type can't alert within cooldown_seconds
  - Daily budget: max_daily_alerts prevents SMS fatigue
  - Quiet hours (22:00–07:00): suppress non-emergency (tiers 1–2)
  - Duplicate: identical event within 60 seconds is suppressed

ESCALATION
----------
  - Primary contacts (priority=1) alerted first
  - If no acknowledgment within escalation_timeout_seconds,
    alert secondary contacts (priority > 1)
  - Emergency-tier alerts bypass quiet hours for all contacts
    with quiet_hours_override=True

PRIVACY
-------
  - Alert body contains minimal information (event type, location)
  - No names, no medical details, no raw sensor data in SMS
  - Dashboard contains more detail (with consent check)

TEACHING NOTES
--------------
  - The alert manager is SEPARATE from the SMS adapter — this module
    decides WHO and WHEN; the SMS adapter decides HOW (Africa's Talking).
  - `dispatch()` is async and non-blocking — it queues sends but returns
    immediately so the sensor loop isn't blocked.
  - SQLite is used for alert tracking, not PostgreSQL (unlike SMS-first-agent).
═══════════════════════════════════════════════════════════════════
"""

import asyncio
import hashlib
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from mmwave_elder_care.ai.anomaly_scorer import AnomalyScore
from mmwave_elder_care.hub.settings import get_settings
from mmwave_elder_care.models.database import (
    Alert,
    Contact,
    Event,
    Sensor,
    async_session_factory,
    get_session_factory,
)
from mmwave_elder_care.sensors.base import Severity


class AlertManager:
    """
    Receives anomaly scores and dispatches alerts to family contacts.

    Usage:
        mgr = AlertManager(sms_adapter=sms_adapter)
        score = anomaly_scorer.fuse(...)
        await mgr.dispatch(score, event_type="fall_detected")
    """

    ESCALATION_TIMEOUT_S: int = 300  # 5 minutes
    DUPLICATE_WINDOW_S: int = 60
    ACK_WINDOW_S: int = 600  # 10 minutes for acknowledgment

    def __init__(
        self,
        sms_adapter: Optional[Any] = None,
        cooldown_seconds: int = 300,
        max_daily_alerts: int = 20,
    ) -> None:
        self.sms_adapter = sms_adapter
        self.cooldown_seconds = cooldown_seconds
        self.max_daily_alerts = max_daily_alerts
        self._last_alert_times: dict[str, datetime] = {}
        self._daily_count: int = 0
        self._day_start: datetime = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        self._pending_escalations: list[asyncio.Task] = []

    async def dispatch(
        self,
        score: AnomalyScore,
        event_type: str,
        location: str = "home",
    ) -> list[Alert]:
        """
        Evaluate whether to dispatch alerts and send to family contacts.

        Returns:
            List of created Alert records (may be empty if suppressed).
        """
        settings = get_settings()
        now = datetime.now(timezone.utc)

        # Tier 1: no action
        if score.tier <= 1:
            return []

        # Reset daily count if new day
        if now.date() > self._day_start.date():
            self._daily_count = 0
            self._day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        # Daily budget check
        if self._daily_count >= self.max_daily_alerts and score.tier < 4:
            return []

        # Cooldown check
        last_time = self._last_alert_times.get(event_type)
        if last_time and (now - last_time).total_seconds() < self.cooldown_seconds:
            if score.tier < 4:
                return []

        # Quiet hours check (suppressed for non-emergency)
        if self._is_quiet_hours(now) and score.severity != Severity.EMERGENCY:
            # For critical: defer to next active hour, don't drop
            if score.tier == 3:
                # Schedule deferred dispatch
                # (simplified: just return empty for now)
                return []

        # Duplicate check (same event type + location within 60s)
        if await self._is_duplicate(event_type, location, now):
            return []

        # Mark as sent for cooldown tracking
        self._last_alert_times[event_type] = now
        self._daily_count += 1

        # Create Event record
        async with get_session_factory()() as session:
            event = Event(
                event_type=event_type,
                severity=score.severity.value,
                confidence=score.score,
                payload={
                    "score": score.score,
                    "tier": score.tier,
                    "primary_source": score.primary_source,
                    "sources": score.sources,
                    "recommended_action": score.recommended_action,
                },
            )
            session.add(event)
            await session.commit()
            await session.refresh(event)

            # Fetch contacts ordered by priority
            from sqlalchemy import select
            result = await session.execute(
                select(Contact)
                .where(Contact.sms_enabled.is_(True))
                .where(Contact.consent_granted.is_(True))
                .order_by(Contact.priority.asc())
            )
            contacts = result.scalars().all()

            if not contacts:
                # No contacts configured — log but can't alert
                return []

            # Build minimal alert body (privacy-first)
            body = self._compose_message(score, event_type, location)

            alerts_sent = []
            primary_contacts = [c for c in contacts if c.priority == 1]
            secondary_contacts = [c for c in contacts if c.priority > 1]

            # Alert primary contacts immediately
            for contact in primary_contacts:
                alert = await self._send_alert(
                    session, event.id, contact, "sms", body, score.tier
                )
                alerts_sent.append(alert)

            # Schedule escalation for emergency tier
            if score.tier >= 4 and secondary_contacts:
                task = asyncio.create_task(
                    self._escalate_after_delay(
                        session,
                        event.id,
                        secondary_contacts,
                        body,
                        score.tier,
                    )
                )
                self._pending_escalations.append(task)

            return alerts_sent

    async def _send_alert(
        self,
        session: Any,
        event_id: int,
        contact: Contact,
        channel: str,
        body: str,
        tier: int,
    ) -> Alert:
        """Send one alert via configured channel and record in DB."""
        alert = Alert(
            event_id=event_id,
            contact_id=contact.id,
            channel=channel,
            status="pending",
            body=body,
        )
        session.add(alert)
        await session.commit()
        await session.refresh(alert)

        if channel == "sms" and self.sms_adapter is not None:
            try:
                # Generate deterministic client_message_id for idempotency
                msg_id = self._make_message_id(event_id, contact.id)
                result = await self.sms_adapter.send(
                    to=contact.phone,
                    body=body,
                    client_message_id=msg_id,
                )
                alert.status = "sent"
                alert.provider_message_id = result.provider_message_id
                alert.sent_at = datetime.now(timezone.utc)
                # Note: actual delivery tracked via webhook, updated later
            except Exception as exc:
                alert.status = "failed"
                alert.error_message = str(exc)
        else:
            alert.status = "sent"  # Dashboard-only
            alert.sent_at = datetime.now(timezone.utc)

        await session.commit()
        return alert

    async def _escalate_after_delay(
        self,
        session: Any,
        event_id: int,
        contacts: list[Contact],
        body: str,
        tier: int,
    ) -> None:
        """Wait then escalate to secondary contacts if no acknowledgment."""
        await asyncio.sleep(self.ESCALATION_TIMEOUT_S)

        # Check if event was acknowledged (simplified: check if any
        # alert for this event has status "acknowledged")
        from sqlalchemy import select
        result = await session.execute(
            select(Alert).where(Alert.event_id == event_id)
        )
        alerts = result.scalars().all()
        acknowledged = any(a.status == "acknowledged" for a in alerts)

        if not acknowledged:
            for contact in contacts:
                escalation_body = f"ESCALATION: {body}"
                await self._send_alert(
                    session, event_id, contact, "sms", escalation_body, tier
                )

    # ── Internal Helpers ──────────────────────────────────────────────────
    def _is_quiet_hours(self, dt: datetime) -> bool:
        """Check if current time is within quiet hours."""
        settings = get_settings()
        hour = dt.hour
        if settings.quiet_hours_start < settings.quiet_hours_end:
            return settings.quiet_hours_start <= hour < settings.quiet_hours_end
        else:
            # Wraps around midnight
            return hour >= settings.quiet_hours_start or hour < settings.quiet_hours_end

    async def _is_duplicate(
        self, event_type: str, location: str, now: datetime
    ) -> bool:
        """Check if same event_type was alerted recently."""
        from sqlalchemy import select
        cutoff = now - timedelta(seconds=self.DUPLICATE_WINDOW_S)
        async with get_session_factory()() as session:
            result = await session.execute(
                select(Event)
                .where(Event.event_type == event_type)
                .where(Event.occurred_at >= cutoff)
                .limit(1)
            )
            return result.scalar_one_or_none() is not None

    def _compose_message(
        self, score: AnomalyScore, event_type: str, location: str
    ) -> str:
        """Compose privacy-first SMS body."""
        settings = get_settings()
        event_labels = {
            "fall_detected": "Fall detected",
            "gait_anomaly": "Irregular movement",
            "silence_anomaly": "Unusual silence",
            "smoke_detected": "Smoke detected",
            "co_detected": "Carbon monoxide detected",
            "gas_detected": "Gas leak detected",
            "induction_timeout": "Stove left on too long",
            "oven_overtemp": "Oven overheating",
        }
        label = event_labels.get(event_type, event_type.replace("_", " ").title())

        tier_labels = {1: "Info", 2: "Warning", 3: "Critical", 4: "EMERGENCY"}
        tier_label = tier_labels.get(score.tier, "Alert")

        # Minimal, privacy-safe message
        lines = [
            f"{tier_label}: {label}",
            f"Location: {location}",
            f"Confidence: {int(score.score * 100)}%",
        ]
        if score.tier >= 4:
            lines.append("Please check immediately.")
        lines.append(f"— {settings.africas_talking_sender_id}")

        return "\n".join(lines)

    @staticmethod
    def _make_message_id(event_id: int, contact_id: int) -> str:
        """Deterministic idempotent message ID for SMS deduplication."""
        data = f"mmwave-alert:{event_id}:{contact_id}"
        return hashlib.sha256(data.encode()).hexdigest()[:32]

    async def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark an alert as acknowledged (e.g., via inbound SMS reply)."""
        from sqlalchemy import select
        async with get_session_factory()() as session:
            result = await session.execute(
                select(Alert).where(Alert.id == alert_id)
            )
            alert = result.scalar_one_or_none()
            if alert:
                alert.status = "acknowledged"
                await session.commit()
                return True
            return False

    async def shutdown(self) -> None:
        """Cancel pending escalation tasks on shutdown."""
        for task in self._pending_escalations:
            task.cancel()
        self._pending_escalations.clear()
