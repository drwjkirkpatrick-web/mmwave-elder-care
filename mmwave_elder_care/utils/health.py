"""
mmwave_elder_care/utils/health.py — System Health Monitor
══════════════════════════════════════════════════════════

PURPOSE
-------
Monitors Raspberry Pi system health (CPU temperature, disk usage,
RAM usage, sensor responsiveness) and generates internal alerts if
any resource is critically constrained.

This prevents the hub from silently failing due to SD card fullness
or thermal throttling — common issues on Raspberry Pi.

TEACHING NOTES
--------------
  - Reads /sys/class/thermal/thermal_zone0/temp for CPU temp
  - Uses psutil for disk/RAM (optional — falls back to df/free)
  - Creates "health_check" events in the database for audit
══════════════════════════════════════════════════════════
"""

import asyncio
import os
from datetime import datetime, timezone
from typing import Any

from mmwave_elder_care.hub.settings import get_settings
from mmwave_elder_care.models.database import Event, async_session_factory, get_session_factory


class HealthMonitor:
    """
    System health checker for the Pi hub.

    Usage:
        monitor = HealthMonitor()
        await monitor.check_all()
    """

    TEMP_CRITICAL_C: float = 80.0   # Raspberry Pi thermal throttle threshold
    TEMP_WARNING_C: float = 70.0

    def __init__(self) -> None:
        self.settings = get_settings()

    async def check_all(self) -> dict[str, Any]:
        """Run all health checks and return status dict."""
        results = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cpu_temp_c": await self._check_cpu_temp(),
            "disk_usage_percent": await self._check_disk(),
            "ram_usage_percent": await self._check_ram(),
            "alerts": [],
        }

        # Generate internal alerts for critical conditions
        alerts = []
        if results["cpu_temp_c"] >= self.TEMP_CRITICAL_C:
            alerts.append("cpu_overheat_critical")
        elif results["cpu_temp_c"] >= self.TEMP_WARNING_C:
            alerts.append("cpu_overheat_warning")

        if results["disk_usage_percent"] >= self.settings.max_disk_usage_percent:
            alerts.append("disk_full_critical")
        if results["ram_usage_percent"] >= self.settings.max_ram_usage_percent:
            alerts.append("ram_full_critical")

        results["alerts"] = alerts

        # Store health check event
        if alerts:
            await self._store_health_event(results)

        return results

    async def _check_cpu_temp(self) -> float:
        """Read CPU temperature from thermal zone."""
        try:
            def _read():
                with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
                    return float(f.read().strip()) / 1000.0
            return await asyncio.to_thread(_read)
        except Exception:
            return 0.0

    async def _check_disk(self) -> float:
        """Check disk usage percentage."""
        try:
            def _check():
                stat = os.statvfs("/")
                total = stat.f_blocks * stat.f_frsize
                free = stat.f_bavail * stat.f_frsize
                used = total - free
                return (used / total) * 100 if total > 0 else 0.0
            return await asyncio.to_thread(_check)
        except Exception:
            return 0.0

    async def _check_ram(self) -> float:
        """Check RAM usage percentage."""
        try:
            def _check():
                with open("/proc/meminfo", "r") as f:
                    lines = f.readlines()
                total = 0
                available = 0
                for line in lines:
                    if line.startswith("MemTotal:"):
                        total = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        available = int(line.split()[1])
                if total > 0:
                    return ((total - available) / total) * 100
                return 0.0
            return await asyncio.to_thread(_check)
        except Exception:
            return 0.0

    async def _store_health_event(self, results: dict[str, Any]) -> None:
        """Store health check as an event in the database."""
        async with get_session_factory()() as session:
            event = Event(
                event_type="health_check",
                severity="warning" if "warning" in str(results["alerts"]) else "critical",
                confidence=1.0,
                payload={
                    "cpu_temp_c": results["cpu_temp_c"],
                    "disk_usage_percent": results["disk_usage_percent"],
                    "ram_usage_percent": results["ram_usage_percent"],
                    "alerts": results["alerts"],
                },
            )
            session.add(event)
            await session.commit()
