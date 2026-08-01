"""
tests/unit/test_coverage.py — Unit Tests for Coverage Planner
═════════════════════════════════════════════════════════════
"""

import pytest
from mmwave_elder_care.utils.coverage import CoveragePlanner, Point2D, Room, SensorPlacement, example_plan


def test_empty_room_no_coverage():
    """Room with no sensors has 0% coverage."""
    room = Room(width_m=4.0, length_m=4.0)
    planner = CoveragePlanner(room)
    report = planner.analyze()
    assert report["coverage_percent"] == 0.0
    assert report["blind_spot_count"] > 0


def test_single_sensor_partial_coverage():
    """One mmWave sensor covers approximately half the room."""
    room = Room(width_m=4.0, length_m=4.0)
    planner = CoveragePlanner(room)
    planner.add_sensor(SensorPlacement(
        "mm1", "mmwave", Point2D(1.0, 1.0), 2.2, 45.0, 6.0, 120.0
    ))
    report = planner.analyze()
    assert report["coverage_percent"] > 30
    assert report["coverage_percent"] < 100


def test_dual_sensor_full_coverage():
    """Two strategically placed sensors should cover most of the room."""
    room = Room(width_m=6.0, length_m=8.0)
    planner = CoveragePlanner(room)
    planner.add_sensor(SensorPlacement(
        "mm1", "mmwave", Point2D(1.0, 1.0), 2.2, 45.0, 6.0, 120.0
    ))
    planner.add_sensor(SensorPlacement(
        "mm2", "mmwave", Point2D(5.0, 7.0), 2.2, 225.0, 6.0, 120.0
    ))
    report = planner.analyze()
    assert report["coverage_percent"] >= 75


def test_example_plan():
    """The example plan returns valid structure."""
    report = example_plan()
    assert "coverage_percent" in report
    assert "recommendations" in report
    assert isinstance(report["recommendations"], list)
