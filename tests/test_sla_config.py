"""Unit tests for src/sla_config.py."""

import pytest

from src.service_registry import CloudService
from src.sla_config import SLAConfig, evaluate_sla


def test_compliant_service_and_boundary_equality():
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    svc = CloudService("CMP-T1", "Test-Boundary", "Compute", 100.0, 9.99, 99.0, 99.0, True)
    res = evaluate_sla(svc, sla, expected_category="Compute")
    # Cost is intentionally NOT a hard SLA constraint
    assert res.eligible is True
    assert res.violated_constraints == []


def test_unavailable_service_rejected():
    sla = SLAConfig()
    svc = CloudService("CMP-T2", "Test-Down", "Compute", 40.0, 0.1, 99.9, 99.9, False)
    res = evaluate_sla(svc, sla)
    assert res.eligible is False
    assert "operational_status" in res.violated_constraints


def test_individual_and_multiple_sla_violations():
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)

    lat_bad = CloudService("CMP-L", "HighLat", "Compute", 145.0, 0.1, 99.5, 99.5, True)
    assert evaluate_sla(lat_bad, sla).violated_constraints == ["latency"]

    av_bad = CloudService("CMP-A", "LowAvail", "Compute", 40.0, 0.1, 98.5, 99.5, True)
    assert evaluate_sla(av_bad, sla).violated_constraints == ["availability"]

    rel_bad = CloudService("CMP-R", "LowRel", "Compute", 40.0, 0.1, 99.5, 98.0, True)
    assert evaluate_sla(rel_bad, sla).violated_constraints == ["reliability"]

    multi_bad = CloudService("CMP-M", "MultiBad", "Compute", 180.0, 0.1, 95.0, 96.0, False)
    res = evaluate_sla(multi_bad, sla, expected_category="Storage")
    assert res.eligible is False
    assert set(res.violated_constraints) == {
        "category",
        "operational_status",
        "latency",
        "availability",
        "reliability",
    }
    assert "Rejected" in res.format_rejection_summary()


def test_invalid_sla_config_rejected():
    with pytest.raises(ValueError):
        SLAConfig(max_latency=-10.0)
    with pytest.raises(ValueError):
        SLAConfig(min_availability=101.0)
    with pytest.raises(ValueError):
        SLAConfig(min_reliability=float("nan"))
