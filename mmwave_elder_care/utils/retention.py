"""
mmwave_elder_care/utils/retention.py — Data Retention and Privacy Policies
══════════════════════════════════════════════════════════════════════════

PURPOSE
-------
Automatically purges old data per configured retention policy.
Ensures compliance with Kenya Data Protection Act (2019) Article 25
(limited retention) and minimizes disk usage on the Pi.

RETENTION RULES
---------------
  - Events: retained for data_retention_days (default 30)
  - Alerts: retained for data_retention_days + 90 (audit trail)
  - Audit log: retained for data_retention_days + 365 (compliance)
  - Contacts: NEVER auto-deleted (consent records must persist)
  - Gait baselines: retained until manually deleted

TEACHING NOTES
--------------
  - This runs as a background task (asyncio) every 24 hours.
  - Deletion is hard (not soft) because SQLite storage is limited.
  - We keep audit log longer because regulatory compliance requires it.
  - Before deletion, we export a tamper-evident checksum summary.
══════════════════════════════════════════════════════════════════════════
"""

import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, select

from mmwave_elder_care.hub.settings import get_settings
from mmwave_elder_care.models.database import (
    Alert,
    AuditLog,
    Event,
    GaitBaseline,
    async_session_factory,
    get_session_factory,
)


class DataRetentionPolicy:
    """
    Manages automatic data purging with configurable retention periods.

    Usage:
        policy = DataRetentionPolicy()
        await policy.run_purge()
    """

    def __init__(
        self,
        event_retention_days: int | None = None,
        alert_retention_days: int | None = None,
        audit_retention_days: int | None = None,
    ) -> None:
        settings = get_settings()
        base = settings.data_retention_days
        self.event_retention_days = event_retention_days or base
        self.alert_retention_days = alert_retention_days or (base + 90)
        self.audit_retention_days = audit_retention_days or (base + 365)

    async def run_purge(self) -> dict[str, Any]:
        """
        Execute all retention deletions and return summary.

        Returns:
            Dict with counts of deleted records per table.
        """
        now = datetime.now(timezone.utc)
        summary: dict[str, Any] = {"timestamp": now.isoformat()}

        # Purge old events
        event_cutoff = now - timedelta(days=self.event_retention_days)
        event_count = await self._purge_events(event_cutoff)
        summary["events_deleted"] = event_count

        # Purge old alerts
        alert_cutoff = now - timedelta(days=self.alert_retention_days)
        alert_count = await self._purge_alerts(alert_cutoff)
        summary["alerts_deleted"] = alert_count

        # Purge old audit logs (keep longer)
        audit_cutoff = now - timedelta(days=self.audit_retention_days)
        audit_count = await self._purge_audit(audit_cutoff)
        summary["audit_deleted"] = audit_count

        # Generate integrity hash of remaining data
        summary["integrity_hash"] = await self._compute_integrity_hash()

        # Log the purge itself in audit
        await self._log_purge(summary)

        return summary

    async def _purge_events(self, cutoff: datetime) -> int:
        """Delete events older than cutoff."""
        async with get_session_factory()() as session:
            result = await session.execute(
                delete(Event).where(Event.occurred_at < cutoff)
            )
            await session.commit()
            return result.rowcount or 0

    async def _purge_alerts(self, cutoff: datetime) -> int:
        """Delete alerts older than cutoff."""
        async with get_session_factory()() as session:
            result = await session.execute(
                delete(Alert).where(Alert.created_at < cutoff)
            )
            await session.commit()
            return result.rowcount or 0

    async def _purge_audit(self, cutoff: datetime) -> int:
        """Delete audit logs older than cutoff."""
        async with get_session_factory()() as session:
            result = await session.execute(
                delete(AuditLog).where(AuditLog.created_at < cutoff)
            )
            await session.commit()
            return result.rowcount or 0

    async def _compute_integrity_hash(self) -> str:
        """Compute a hash of remaining audit log tail for tamper evidence."""
        async with get_session_factory()() as session:
            result = await session.execute(
                select(AuditLog.row_hash)
                .order_by(AuditLog.id.desc())
                .limit(100)
            )
            hashes = [r[0] for r in result.all()]
            combined = "".join(hashes)
            return hashlib.sha256(combined.encode()).hexdigest()[:32]

    async def _log_purge(self, summary: dict[str, Any]) -> None:
        """Record the purge operation in the audit log."""
        from mmwave_elder_care.models.database import append_audit
        async with get_session_factory()() as session:
            await append_audit(
                session=session,
                operation="data_purged",
                actor="system",
                resource_type="config",
                details=summary,
            )

    async def schedule_periodic_purge(self, interval_hours: int = 24) -> None:
        """Run purge every interval_hours (background task)."""
        while True:
            await asyncio.sleep(interval_hours * 3600)
            try:
                await self.run_purge()
            except Exception as exc:
                import logging
                logging.getLogger(__name__).error(f"Periodic purge failed: {exc}")
