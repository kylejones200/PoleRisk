"""Exercise the assessment-to-report path shown in the README."""

from datetime import datetime

import pytest

from polerisk import MaintenanceScheduler, PoleHealthAssessment, PoleInfo, SoilSample


def test_schedule_and_report():
    pole = PoleInfo(
        "P-1", 29.76, -95.37, "wood", "Southern Pine", 45, datetime(1985, 6, 1),
        "distribution", "tangent",
    )
    sample = SoilSample("P-1", datetime(2025, 3, 1), 12, 0.38, ph=5.1)
    metrics = PoleHealthAssessment().assess_pole_health(pole, [sample])
    scheduler = MaintenanceScheduler()
    schedule = scheduler.create_maintenance_schedule([(pole, metrics)])
    report = scheduler.generate_maintenance_report(schedule, budget_limit=100_000)
    assert report["summary"]["total_poles"] == 1
    assert report["by_priority"]["counts"] == {metrics.maintenance_priority: 1}
    assert report["summary"]["total_estimated_cost"] == pytest.approx(
        schedule["estimated_cost"].sum()
    )
