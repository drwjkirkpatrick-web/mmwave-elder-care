"""
mmwave_elder_care/utils/coverage.py — Sensor Coverage Planner
═══════════════════════════════════════════════════════════════

PURPOSE
-------
Analyzes room geometry and sensor positions to estimate coverage,
detect blind spots, and recommend optimal sensor placement.

Useful for installers who want to verify placement BEFORE drilling holes.

TEACHING NOTES
--------------
  - This is a geometric simulation — no sensor hardware required.
  - It models mmWave as a 120° cone with 6m range.
  - It models acoustic as a sphere with 40m² floor coverage.
  - Blind spots are areas not covered by any sensor.
═══════════════════════════════════════════════════════════════
"""

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class Point2D:
    x: float  # meters
    y: float  # meters


@dataclass
class Room:
    """Rectangular room dimensions."""
    width_m: float
    length_m: float
    height_m: float = 2.5


@dataclass
class SensorPlacement:
    """Position and orientation of one sensor."""
    name: str
    sensor_type: str  # "mmwave", "acoustic"
    position: Point2D
    height_m: float
    facing_deg: float  # 0 = +x axis, 90 = +y axis
    range_m: float
    angle_deg: float  # cone half-angle


class CoveragePlanner:
    """
    Simulates sensor coverage in a room.

    Usage:
        room = Room(width_m=6, length_m=8)
        planner = CoveragePlanner(room)
        planner.add_sensor(SensorPlacement("mm1", "mmwave", Point2D(1,1), 2.2, 45, 6, 60))
        report = planner.analyze()
    """

    def __init__(self, room: Room, grid_resolution_m: float = 0.25) -> None:
        self.room = room
        self.resolution = grid_resolution_m
        self.sensors: list[SensorPlacement] = []

        # Build coverage grid
        self.nx = int(room.width_m / grid_resolution_m) + 1
        self.ny = int(room.length_m / grid_resolution_m) + 1
        self.grid: list[list[float]] = [[0.0 for _ in range(self.ny)] for _ in range(self.nx)]

    def add_sensor(self, sensor: SensorPlacement) -> None:
        """Add a sensor to the plan."""
        self.sensors.append(sensor)

    def analyze(self) -> dict[str, Any]:
        """
        Compute coverage statistics and return report.

        Returns dict with:
          - coverage_percent: float
          - blind_spots: list of (x, y) tuples
          - overlap_percent: float
          - recommendations: list[str]
        """
        coverage = self._compute_coverage()
        blind = self._find_blind_spots()
        overlap = self._compute_overlap()

        recommendations = []
        if coverage < 0.9:
            recommendations.append(
                f"Coverage is only {coverage:.0%}. Add another mmWave sensor "
                f"on the opposite wall."
            )
        if blind:
            avg_x = sum(b[0] for b in blind) / len(blind)
            avg_y = sum(b[1] for b in blind) / len(blind)
            recommendations.append(
                f"Blind spot detected near ({avg_x:.1f}, {avg_y:.1f}). "
                f"Consider repositioning a sensor."
            )
        if overlap > 0.5:
            recommendations.append(
                f"Sensor overlap is {overlap:.0%}. Sensors may be too close. "
                f"Spread them apart or reduce one sensor's angle."
            )

        return {
            "room": {
                "width_m": self.room.width_m,
                "length_m": self.room.length_m,
                "height_m": self.room.height_m,
            },
            "sensor_count": len(self.sensors),
            "coverage_percent": round(coverage * 100, 1),
            "blind_spot_count": len(blind),
            "blind_spots": [(round(b[0], 2), round(b[1], 2)) for b in blind[:10]],
            "overlap_percent": round(overlap * 100, 1),
            "recommendations": recommendations,
        }

    def _compute_coverage(self) -> float:
        """Fraction of floor area covered by at least one sensor."""
        covered = 0
        total = self.nx * self.ny
        for i in range(self.nx):
            for j in range(self.ny):
                x = i * self.resolution
                y = j * self.resolution
                for sensor in self.sensors:
                    if self._is_in_sensor_fov(sensor, x, y):
                        covered += 1
                        break
        return covered / total if total > 0 else 0.0

    def _find_blind_spots(self) -> list[tuple[float, float]]:
        """Find grid cells not covered by any sensor."""
        spots = []
        for i in range(self.nx):
            for j in range(self.ny):
                x = i * self.resolution
                y = j * self.resolution
                covered = any(
                    self._is_in_sensor_fov(s, x, y) for s in self.sensors
                )
                if not covered:
                    spots.append((x, y))
        return spots

    def _compute_overlap(self) -> float:
        """Fraction of floor area covered by more than one sensor."""
        overlap_count = 0
        total = self.nx * self.ny
        for i in range(self.nx):
            for j in range(self.ny):
                x = i * self.resolution
                y = j * self.resolution
                count = sum(1 for s in self.sensors if self._is_in_sensor_fov(s, x, y))
                if count > 1:
                    overlap_count += 1
        return overlap_count / total if total > 0 else 0.0

    @staticmethod
    def _is_in_sensor_fov(sensor: SensorPlacement, x: float, y: float) -> bool:
        """Check if floor point (x,y) is within sensor field of view."""
        # Distance from sensor projection on floor
        dx = x - sensor.position.x
        dy = y - sensor.position.y
        distance = math.sqrt(dx * dx + dy * dy)

        if distance > sensor.range_m:
            return False

        # Angle from sensor facing direction
        sensor_angle_rad = math.radians(sensor.facing_deg)
        target_angle_rad = math.atan2(dy, dx)
        angle_diff = abs(target_angle_rad - sensor_angle_rad)
        # Normalize to [0, π]
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        angle_diff = abs(angle_diff)

        half_angle = math.radians(sensor.angle_deg / 2)
        return angle_diff <= half_angle


def example_plan() -> dict[str, Any]:
    """Generate example coverage analysis for a standard Kenyan living room."""
    room = Room(width_m=6.0, length_m=8.0)
    planner = CoveragePlanner(room)

    # Two mmWave sensors on opposite walls
    planner.add_sensor(SensorPlacement(
        "mmwave_left", "mmwave", Point2D(1.0, 1.0), 2.2, 45.0, 6.0, 120.0
    ))
    planner.add_sensor(SensorPlacement(
        "mmwave_right", "mmwave", Point2D(5.0, 7.0), 2.2, 225.0, 6.0, 120.0
    ))
    # One acoustic sensor center ceiling
    planner.add_sensor(SensorPlacement(
        "mic_center", "acoustic", Point2D(3.0, 4.0), 2.0, 0.0, 6.0, 360.0
    ))

    return planner.analyze()
