"""
mmwave_elder_care/utils/audit.py — Audit Logger Utilities
═════════════════════════════════════════════════════════

PURPOSE
-------
Convenience utilities for creating audit log entries from other modules.
Ensures every significant operation (alert dispatch, contact changes,
config updates, data export) is recorded immutably.

The audit log is append-only with chained SHA-256 hashes, making
tampering detectable (though not cryptographically prevented).

TEACHING NOTES
--------------
  - Always use these helpers rather than creating AuditLog directly.
  - The `log_alert_dispatched` helper records WHO was alerted and WHY.
  - The `log_config_change` helper records WHAT changed and BY WHOM.
═════════════════════════════════════════════════════════
"""

from datetime import datetime, timezone
from typing import Any

from mmwave_elder_care.models.database import append_audit


async def log_alert_dispatched(
    session: Any,
    event_id: int,
    contact_id: int,
    channel: str,
    body_preview: str,
) -> None:
    """Record that an alert was dispatched to a contact."""
    await append_audit(
        session=session,
        operation="alert_dispatched",
        actor="system",
        resource_type="alert",
        resource_id=event_id,
        details={
            "contact_id": contact_id,
            "channel": channel,
            "body_preview": body_preview[:100],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


async def log_contact_added(
    session: Any,
    contact_id: int,
    name: str,
    phone_masked: str,
    by_actor: str = "admin",
) -> None:
    """Record that a family contact was added."""
    await append_audit(
        session=session,
        operation="contact_added",
        actor=by_actor,
        resource_type="contact",
        resource_id=contact_id,
        details={
            "name": name,
            "phone_masked": phone_masked,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


async def log_contact_deleted(
    session: Any,
    contact_id: int,
    by_actor: str = "admin",
) -> None:
    """Record that a family contact was deleted (right to erasure)."""
    await append_audit(
        session=session,
        operation="contact_deleted",
        actor=by_actor,
        resource_type="contact",
        resource_id=contact_id,
        details={"timestamp": datetime.now(timezone.utc).isoformat()},
    )


async def log_config_changed(
    session: Any,
    setting_name: str,
    old_value: Any,
    new_value: Any,
    by_actor: str = "admin",
) -> None:
    """Record that a configuration setting was changed."""
    await append_audit(
        session=session,
        operation="config_changed",
        actor=by_actor,
        resource_type="config",
        details={
            "setting": setting_name,
            "old_value": str(old_value)[:100],
            "new_value": str(new_value)[:100],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


async def log_data_export(
    session: Any,
    exported_tables: list[str],
    record_count: int,
    by_actor: str = "admin",
) -> None:
    """Record that data was exported (GDPR/Kenya DPA data portability)."""
    await append_audit(
        session=session,
        operation="data_export",
        actor=by_actor,
        resource_type="config",
        details={
            "tables": exported_tables,
            "record_count": record_count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
