"""
mmwave_elder_care/models/database.py — Async SQLite Database and ORM Models
════════════════════════════════════════════════════════════════════════════
"""

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, relationship

from mmwave_elder_care.hub.settings import get_db_uri, get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


# ── Sensor Metadata Table ──────────────────────────────────────────────────
class Sensor(Base):
    __tablename__ = "sensors"

    id = Column(Integer, primary_key=True)
    sensor_type = Column(String(32), nullable=False)
    name = Column(String(64), nullable=False)
    location = Column(String(128), nullable=False)
    serial_port = Column(String(32), nullable=True)
    i2c_address = Column(Integer, nullable=True)
    spi_bus = Column(Integer, nullable=True)
    enabled = Column(Boolean, default=True)
    calibrated_at = Column(DateTime, nullable=True)
    calibration_data = Column(JSON, nullable=True)
    health_status = Column(String(16), default="unknown")
    last_reading_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    events = relationship("Event", back_populates="sensor")


# ── Raw Events Table ───────────────────────────────────────────────────────
class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True)
    sensor_id = Column(
        ForeignKey("sensors.id", ondelete="SET NULL"), nullable=True
    )
    event_type = Column(String(32), nullable=False)
    severity = Column(String(16), default="info")
    confidence = Column(Float, default=0.0)
    payload = Column(JSON, default=dict)
    occurred_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    sensor = relationship("Sensor", back_populates="events")
    alerts = relationship("Alert", back_populates="event")


# ── Alerts Table ────────────────────────────────────────────────────────────
class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True)
    event_id = Column(
        ForeignKey("events.id", ondelete="CASCADE"), nullable=False
    )
    contact_id = Column(
        ForeignKey("contacts.id", ondelete="SET NULL"), nullable=True
    )
    channel = Column(String(16), nullable=False)
    status = Column(String(16), default="pending")
    provider_message_id = Column(String(64), nullable=True)
    body = Column(Text, nullable=False)
    sent_at = Column(DateTime, nullable=True)
    delivered_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    event = relationship("Event", back_populates="alerts")
    contact = relationship("Contact", back_populates="alerts")


# ── Family Contacts Table ──────────────────────────────────────────────────
class Contact(Base):
    __tablename__ = "contacts"

    id = Column(Integer, primary_key=True)
    name = Column(String(64), nullable=False)
    phone = Column(String(16), nullable=False, unique=True)
    priority = Column(Integer, default=1)
    relation = Column(String(32), default="family")
    sms_enabled = Column(Boolean, default=True)
    voice_enabled = Column(Boolean, default=False)
    consent_granted = Column(Boolean, default=False)
    consent_granted_at = Column(DateTime, nullable=True)
    quiet_hours_override = Column(Boolean, default=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    alerts = relationship("Alert", back_populates="contact")


# ── Appliance State Table ─────────────────────────────────────────────────
class ApplianceState(Base):
    __tablename__ = "appliance_states"

    id = Column(Integer, primary_key=True)
    appliance_type = Column(String(32), nullable=False)
    appliance_name = Column(String(64), nullable=False)
    location = Column(String(128), nullable=False)
    state = Column(String(16), default="off")
    turned_on_at = Column(DateTime, nullable=True)
    turned_off_at = Column(DateTime, nullable=True)
    current_temp_c = Column(Float, nullable=True)
    max_temp_seen_c = Column(Float, nullable=True)
    current_amps = Column(Float, nullable=True)
    timeout_minutes = Column(Integer, default=30)
    alerted = Column(Boolean, default=False)
    updated_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


# ── Gait Baseline Table ───────────────────────────────────────────────────
class GaitBaseline(Base):
    __tablename__ = "gait_baselines"

    id = Column(Integer, primary_key=True)
    person_label = Column(String(32), nullable=False)
    avg_stride_freq_hz = Column(Float, nullable=True)
    avg_walking_speed_ms = Column(Float, nullable=True)
    typical_posture = Column(String(16), default="upright")
    baseline_recorded_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    calibration_events = Column(Integer, default=0)


# ── Audit Log Table ──────────────────────────────────────────────────────────
class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True)
    operation = Column(String(32), nullable=False)
    actor = Column(String(32), nullable=False)
    resource_type = Column(String(32), nullable=False)
    resource_id = Column(Integer, nullable=True)
    details = Column(JSON, default=dict)
    previous_hash = Column(String(64), nullable=True)
    row_hash = Column(String(64), nullable=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


# ── Engine and Session Factory ─────────────────────────────────────────────
_engine = None
_async_session_factory = None


def _build_engine():
    """Create async SQLite engine with WAL mode."""
    global _engine
    if _engine is None:
        db_uri = get_db_uri()
        _engine = create_async_engine(
            db_uri,
            echo=get_settings().app_env == "development",
            future=True,
        )
    return _engine


def get_session_factory():
    """Return async session factory, creating it on first call."""
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(
            _build_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _async_session_factory


async def async_session_factory():
    """Convenience: yield a new async session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


async def init_db():
    """Create all tables on startup. Safe to call multiple times."""
    engine = _build_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """Dispose engine on shutdown."""
    global _engine
    if _engine is not None:
        await _engine.dispose()
        _engine = None


async def check_db_connection():
    """Health check: can we connect to the database?"""
    try:
        async with get_session_factory()() as session:
            from sqlalchemy import text
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


# ── Audit Helper ──────────────────────────────────────────────────────────
async def append_audit(
    session,
    operation,
    actor,
    resource_type,
    resource_id=None,
    details=None,
):
    """Append an immutable audit log entry with chained SHA-256 hash."""
    from sqlalchemy import select
    result = await session.execute(
        select(AuditLog).order_by(AuditLog.id.desc()).limit(1)
    )
    previous = result.scalar_one_or_none()
    previous_hash = previous.row_hash if previous else None

    details = details or {}
    row_data = json.dumps({
        "operation": operation,
        "actor": actor,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "details": details,
        "previous_hash": previous_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, sort_keys=True)
    row_hash = hashlib.sha256(row_data.encode("utf-8")).hexdigest()

    entry = AuditLog(
        operation=operation,
        actor=actor,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details,
        previous_hash=previous_hash,
        row_hash=row_hash,
    )
    session.add(entry)
    await session.commit()
    return entry
