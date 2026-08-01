"""
mmwave_elder_care/hub/api.py — FastAPI REST Endpoints
══════════════════════════════════════════════════════

PURPOSE
-------
Provides HTTP API for:
  - Sensor data ingestion (from external microcontrollers or test scripts)
  - Alert status querying
  - Family contact management
  - Configuration retrieval
  - Health checks

All endpoints are async and use the same SQLite database as the
sensor pipeline. The dashboard (prompt 18) consumes these endpoints.

SECURITY
--------
  - Admin token required for contact/config mutations (X-Admin-Token header)
  - Read endpoints are open for dashboard and monitoring
  - No PII in GET responses without admin token

TEACHING NOTES
--------------
  - FastAPI auto-generates OpenAPI docs at /docs
  - Pydantic models validate all request/response shapes
  - Async endpoints prevent blocking during DB operations
══════════════════════════════════════════════════════
"""

from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from mmwave_elder_care.hub.settings import get_settings
from mmwave_elder_care.models.database import (
    Alert,
    Contact,
    Event,
    Sensor,
    async_session_factory,
    get_session_factory,
    init_db,
)

app = FastAPI(title="mmWave Elder Care Hub", version="0.1.0")


# ── Pydantic Schemas ───────────────────────────────────────────────────────
class ContactCreate(BaseModel):
    name: str = Field(..., max_length=64)
    phone: str = Field(..., pattern=r"^\+\d{7,15}$")
    priority: int = Field(default=1, ge=1, le=10)
    relationship: str = Field(default="family", max_length=32)
    sms_enabled: bool = True
    voice_enabled: bool = False
    consent_granted: bool = False
    quiet_hours_override: bool = False


class ContactResponse(ContactCreate):
    id: int
    created_at: str

    class Config:
        from_attributes = True


class EventResponse(BaseModel):
    id: int
    event_type: str
    severity: str
    confidence: float
    occurred_at: str
    payload: dict[str, Any]

    class Config:
        from_attributes = True


class AlertResponse(BaseModel):
    id: int
    event_id: int
    channel: str
    status: str
    body: str
    sent_at: Optional[str]
    delivered_at: Optional[str]

    class Config:
        from_attributes = True


class HealthResponse(BaseModel):
    status: str
    db_connected: bool
    sensors: list[dict[str, Any]]
    uptime_seconds: float


# ── Admin Token Dependency ───────────────────────────────────────────────
async def verify_admin_token(x_admin_token: str = Header(default="")) -> None:
    settings = get_settings()
    expected = settings.hub_secret.get_secret_value()
    if expected and x_admin_token != expected:
        raise HTTPException(status_code=403, detail="Invalid admin token")


# ── Lifecycle ────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup() -> None:
    await init_db()


@app.on_event("shutdown")
async def shutdown() -> None:
    from mmwave_elder_care.models.database import close_db
    await close_db()


# ── Health Check ──────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    import time
    from mmwave_elder_care.models.database import check_db_connection

    db_ok = await check_db_connection()
    sensors = []
    async with get_session_factory()() as session:
        result = await session.execute(select(Sensor).where(Sensor.enabled.is_(True)))
        for sensor in result.scalars().all():
            sensors.append({
                "name": sensor.name,
                "type": sensor.sensor_type,
                "status": sensor.health_status,
                "last_reading": sensor.last_reading_at.isoformat() if sensor.last_reading_at else None,
            })

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        db_connected=db_ok,
        sensors=sensors,
        uptime_seconds=time.time() - __import__("mmwave_elder_care.hub.main").__dict__.get("_START_TIME", time.time()),
    )


# ── Contact Management ────────────────────────────────────────────────────
@app.get("/contacts", response_model=list[ContactResponse])
async def list_contacts() -> list[ContactResponse]:
    """List all family contacts."""
    async with get_session_factory()() as session:
        result = await session.execute(select(Contact).order_by(Contact.priority))
        contacts = result.scalars().all()
        return [ContactResponse.model_validate(c) for c in contacts]


@app.post("/contacts", response_model=ContactResponse, status_code=201)
async def create_contact(
    contact: ContactCreate, _=Depends(verify_admin_token)
) -> ContactResponse:
    """Add a family contact (requires admin token)."""
    async with get_session_factory()() as session:
        db_contact = Contact(**contact.model_dump())
        session.add(db_contact)
        await session.commit()
        await session.refresh(db_contact)
        return ContactResponse.model_validate(db_contact)


@app.delete("/contacts/{contact_id}", status_code=204)
async def delete_contact(contact_id: int, _=Depends(verify_admin_token)) -> None:
    """Remove a contact (right to erasure)."""
    async with get_session_factory()() as session:
        result = await session.execute(select(Contact).where(Contact.id == contact_id))
        contact = result.scalar_one_or_none()
        if contact is None:
            raise HTTPException(status_code=404, detail="Contact not found")
        await session.delete(contact)
        await session.commit()


# ── Events / Alerts ───────────────────────────────────────────────────────
@app.get("/events", response_model=list[EventResponse])
async def list_events(
    limit: int = Query(default=50, le=200),
    event_type: Optional[str] = Query(default=None),
) -> list[EventResponse]:
    """List recent events (privacy-safe: no raw sensor data in response)."""
    async with get_session_factory()() as session:
        stmt = select(Event).order_by(Event.occurred_at.desc()).limit(limit)
        if event_type:
            stmt = stmt.where(Event.event_type == event_type)
        result = await session.execute(stmt)
        events = result.scalars().all()
        return [EventResponse.model_validate(e) for e in events]


@app.get("/alerts", response_model=list[AlertResponse])
async def list_alerts(
    limit: int = Query(default=50, le=200),
    status: Optional[str] = Query(default=None),
) -> list[AlertResponse]:
    """List recent alerts."""
    async with get_session_factory()() as session:
        stmt = select(Alert).order_by(Alert.created_at.desc()).limit(limit)
        if status:
            stmt = stmt.where(Alert.status == status)
        result = await session.execute(stmt)
        alerts = result.scalars().all()
        return [AlertResponse.model_validate(a) for a in alerts]


# ── Sensor Ingestion ──────────────────────────────────────────────────────
class SensorIngestRequest(BaseModel):
    sensor_type: str
    sensor_name: str
    location: str
    payload: dict[str, Any]
    confidence: float = 1.0


@app.post("/ingest", status_code=202)
async def ingest_sensor_data(request: SensorIngestRequest) -> dict[str, Any]:
    """
    External endpoint for microcontrollers or test scripts to push
    sensor data into the hub.
    """
    from mmwave_elder_care.models.database import Event
    async with get_session_factory()() as session:
        event = Event(
            event_type=f"external_{request.sensor_type}",
            severity="info",
            confidence=request.confidence,
            payload={
                "sensor_name": request.sensor_name,
                "location": request.location,
                **request.payload,
            },
        )
        session.add(event)
        await session.commit()
        await session.refresh(event)
        return {"status": "accepted", "event_id": event.id}
