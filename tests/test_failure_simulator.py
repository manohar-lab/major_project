"""Unit tests for src/failure_simulator.py."""

import pytest

from src.analytics import AnalyticsManager
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import MonitoringEngine
from src.recommendation_engine import RecommendationEngine
from src.service_registry import ServiceRegistry


def test_latency_availability_reliability_outage_and_restore():
    reg = ServiceRegistry()
    sim = FailureSimulator()

    f_lat = sim.inject_latency_spike(reg, "CMP-01", 180.0, cycle=1)
    assert f_lat.fault_type == "LATENCY_SPIKE"
    assert reg.get_service("CMP-01").latency == 180.0

    f_av = sim.reduce_availability(reg, "CMP-01", 97.5, cycle=2)
    assert f_av.fault_type == "AVAILABILITY_REDUCTION"
    assert reg.get_service("CMP-01").availability == 97.5

    f_rel = sim.reduce_reliability(reg, "CMP-01", 96.5, cycle=3)
    assert f_rel.fault_type == "RELIABILITY_REDUCTION"
    assert reg.get_service("CMP-01").reliability == 96.5

    f_out = sim.inject_outage(reg, "CMP-01", cycle=4)
    assert f_out.fault_type == "COMPLETE_OUTAGE"
    assert reg.get_service("CMP-01").operational_status is False

    f_res = sim.restore_service(reg, "CMP-01", cycle=5)
    assert f_res.fault_type == "SERVICE_RESTORATION"
    restored = reg.get_service("CMP-01")
    assert restored.operational_status is True
    assert restored.latency == 40.0
    assert restored.availability == 99.80
    assert restored.reliability == 99.50


def test_invalid_fault_inputs_rejected():
    reg = ServiceRegistry()
    sim = FailureSimulator()
    with pytest.raises(ValueError):
        sim.inject_latency_spike(reg, "CMP-01", -20.0)
    with pytest.raises(ValueError):
        sim.inject_latency_spike(reg, "CMP-01", float("inf"))
    with pytest.raises(ValueError):
        sim.reduce_availability(reg, "CMP-01", 105.0)
    with pytest.raises(ValueError):
        sim.reduce_reliability(reg, "CMP-01", float("nan"))


def test_global_reset_clears_all_components():
    reg = ServiceRegistry()
    sim = FailureSimulator()
    mon = MonitoringEngine()
    rec = RecommendationEngine()
    an = AnalyticsManager()

    mon.run_cycle(reg, rec_sla := __import__("src.sla_config", fromlist=["SLAConfig"]).SLAConfig())
    sim.inject_outage(reg, "CMP-01", cycle=1)
    an.record_fault(sim.get_last_fault())
    rec.recommend(registry=reg, category="Compute", sla_config=rec_sla, cycle=1)

    sim.reset_all(reg, monitoring_engine=mon, recommendation_engine=rec, analytics=an)
    assert reg.get_service("CMP-01").operational_status is True
    assert sim.get_history() == []
    assert mon.cycle_count == 0
    assert rec.get_active_service_id("Compute") is None
    assert rec.get_switch_count() == 0
    assert an.get_events() == []
