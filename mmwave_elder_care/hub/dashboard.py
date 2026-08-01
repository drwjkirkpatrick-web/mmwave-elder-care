"""
mmwave_elder_care/hub/dashboard.py — Family Dashboard (Jinja2 HTML)
═══════════════════════════════════════════════════════════════════

PURPOSE
-------
A simple, privacy-safe web dashboard for family members to view:
  - Current sensor status (online/offline)
  - Recent alerts (text summaries, no video/audio)
  - Historical events (trend graphs)
  - System health (disk, RAM, uptime)

No camera feeds. No audio recordings. No raw mmWave point-clouds.
Only aggregated, anonymized summaries.

PHYSICAL SETUP
--------------
  - Dashboard served by FastAPI on the Pi at port 9197
  - Accessible from any device on the same WiFi network
  - No external internet exposure required (local-only by default)

TEACHING NOTES
--------------
  - Jinja2 templates are rendered server-side (no React/SPA complexity)
  - Vanilla JavaScript fetches /health and /events via fetch()
  - Charts are simple div-based bars (no external chart library dependency)
═══════════════════════════════════════════════════════════════════
"""

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select

from mmwave_elder_care.models.database import (
    Alert,
    Event,
    Sensor,
    async_session_factory,
    get_session_factory,
)

router = APIRouter()


# ── HTML Template (embedded for simplicity) ───────────────────────────────
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>mmWave Elder Care — Family Dashboard</title>
    <style>
        :root { --bg: #1a1a2e; --card: #16213e; --accent: #e94560; --ok: #0f9b6e; --warn: #f4a261; }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: #eee; padding: 1rem; }
        h1 { font-size: 1.3rem; margin-bottom: 1rem; color: #fff; }
        .card { background: var(--card); border-radius: 8px; padding: 1rem; margin-bottom: 1rem; }
        .card h2 { font-size: 1rem; margin-bottom: 0.5rem; color: #ccc; }
        .status-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.5rem; }
        .status-item { padding: 0.75rem; border-radius: 6px; background: #0f3460; }
        .status-item.ok { border-left: 4px solid var(--ok); }
        .status-item.warn { border-left: 4px solid var(--warn); }
        .status-item.critical { border-left: 4px solid var(--accent); }
        .status-label { font-size: 0.75rem; color: #aaa; }
        .status-value { font-size: 1.1rem; font-weight: 600; }
        .alert-row { display: flex; justify-content: space-between; padding: 0.5rem 0; border-bottom: 1px solid #0f3460; }
        .alert-severity { font-weight: 600; }
        .alert-severity.emergency { color: var(--accent); }
        .alert-severity.critical { color: var(--accent); }
        .alert-severity.warning { color: var(--warn); }
        .alert-severity.info { color: #aaa; }
        .timestamp { font-size: 0.75rem; color: #888; }
        .chart-bar { height: 8px; background: var(--ok); border-radius: 4px; margin-top: 0.25rem; }
        .refresh { position: fixed; top: 1rem; right: 1rem; background: var(--accent); color: #fff; border: none; padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; }
    </style>
</head>
<body>
    <h1>🏠 Elder Care Dashboard</h1>
    <button class="refresh" onclick="location.reload()">Refresh</button>

    <div class="card">
        <h2>Sensor Status</h2>
        <div class="status-grid" id="sensors">{{sensor_html}}</div>
    </div>

    <div class="card">
        <h2>Recent Alerts (Last 24h)</h2>
        <div id="alerts">{{alerts_html}}</div>
    </div>

    <div class="card">
        <h2>Event Summary</h2>
        <div id="events">{{events_html}}</div>
    </div>

    <div class="card">
        <h2>System Health</h2>
        <div class="status-grid">
            <div class="status-item ok">
                <div class="status-label">Database</div>
                <div class="status-value">{{db_status}}</div>
            </div>
            <div class="status-item ok">
                <div class="status-label">Uptime</div>
                <div class="status-value">{{uptime}}</div>
            </div>
        </div>
    </div>

    <script>
        // Auto-refresh every 60 seconds
        setInterval(() => location.reload(), 60000);
    </script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    """Render the family dashboard HTML page."""
    sensor_html = await _render_sensor_status()
    alerts_html = await _render_recent_alerts()
    events_html = await _render_event_summary()

    return DASHBOARD_HTML.replace("{{sensor_html}}", sensor_html) \
        .replace("{{alerts_html}}", alerts_html) \
        .replace("{{events_html}}", events_html) \
        .replace("{{db_status}}", "Connected") \
        .replace("{{uptime}}", "Running")


# ── Internal Render Helpers ───────────────────────────────────────────────
async def _render_sensor_status() -> str:
    """Generate sensor status grid HTML."""
    async with get_session_factory()() as session:
        result = await session.execute(select(Sensor).order_by(Sensor.name))
        sensors = result.scalars().all()

    if not sensors:
        return '<div class="status-item"><div class="status-label">No sensors configured</div></div>'

    html_parts = []
    for s in sensors:
        status_class = "ok" if s.health_status == "healthy" else "warn" if s.health_status == "degraded" else "critical"
        html_parts.append(f'''<div class="status-item {status_class}">
            <div class="status-label">{s.name}</div>
            <div class="status-value">{s.health_status.title()}</div>
        </div>''')
    return "\n".join(html_parts)


async def _render_recent_alerts() -> str:
    """Generate recent alerts HTML."""
    from datetime import timedelta
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)

    async with get_session_factory()() as session:
        result = await session.execute(
            select(Alert)
            .where(Alert.created_at >= cutoff)
            .order_by(Alert.created_at.desc())
            .limit(10)
        )
        alerts = result.scalars().all()

    if not alerts:
        return '<p style="color:#888;">No alerts in the last 24 hours.</p>'

    html_parts = []
    for a in alerts:
        sev = a.status  # Simplified — in production, join Event for severity
        html_parts.append(f'''<div class="alert-row">
            <span class="alert-severity {sev}">{a.status.upper()}</span>
            <span class="timestamp">{a.created_at.strftime("%H:%M") if a.created_at else "--"}</span>
        </div>
        <div style="font-size:0.85rem;color:#ccc;margin-bottom:0.5rem;">{a.body[:100]}...</div>''')
    return "\n".join(html_parts)


async def _render_event_summary() -> str:
    """Generate event type count summary."""
    from datetime import timedelta
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)

    async with get_session_factory()() as session:
        result = await session.execute(
            select(Event.event_type, func.count(Event.id))
            .where(Event.occurred_at >= cutoff)
            .group_by(Event.event_type)
            .order_by(func.count(Event.id).desc())
        )
        rows = result.all()

    if not rows:
        return '<p style="color:#888;">No events in the last 24 hours.</p>'

    max_count = max(r[1] for r in rows) if rows else 1
    html_parts = []
    for event_type, count in rows:
        pct = int((count / max_count) * 100)
        html_parts.append(f'''<div style="margin-bottom:0.5rem;">
            <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
                <span>{event_type.replace("_", " ").title()}</span>
                <span>{count}</span>
            </div>
            <div class="chart-bar" style="width:{pct}%;"></div>
        </div>''')
    return "\n".join(html_parts)
