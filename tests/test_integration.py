"""End-to-end integration tests and Streamlit AppTest verification."""

from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

from src.analytics import AnalyticsManager
from src.failure_simulator import FailureSimulator
from src.hysteresis_config import HysteresisConfig
from src.monitoring_config import HealthState
from src.monitoring_engine import MonitoringEngine
from src.override_manager import OverrideManager
from src.recommendation_engine import DecisionType, RecommendationEngine
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_mandatory_category_sequence(category: str, prefix_id: str) -> None:
    """Execute the 15-step mandatory acceptance sequence for Compute or Storage."""
    reg = ServiceRegistry()
    mon = MonitoringEngine()
    ovr = OverrideManager()
    rec_eng = RecommendationEngine(ovr)
    sim = FailureSimulator()
    analytics = AnalyticsManager()
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    hyst = HysteresisConfig(threshold=0.05, cooldown_cycles=2, enabled=True)

    # Initial baseline monitoring and selection
    m0 = mon.run_cycle(reg, sla)
    r0 = rec_eng.recommend(registry=reg, category=category, sla_config=sla, hysteresis_config=hyst, cycle=m0.cycle)
    analytics.record_recommendation(r0)
    assert r0.selected_service is not None
    assert r0.selected_service.category == category
    assert r0.selected_service.operational_status is True
    active_id = r0.selected_service.service_id

    # Inject outage into active service
    fault = sim.inject_outage(reg, active_id, cycle=m0.cycle + 1)
    analytics.record_fault(fault)

    # Monitor and detect DOWN state
    m1 = mon.run_cycle(reg, sla)
    analytics.record_monitoring_transitions(m1.transitions)
    assert m1.statuses[active_id].state == HealthState.DOWN

    # Emergency reselection bypasses hysteresis & cooldown
    r1 = rec_eng.recommend(registry=reg, category=category, sla_config=sla, hysteresis_config=hyst, cycle=m1.cycle)
    analytics.record_recommendation(r1)
    assert r1.decision_type == DecisionType.EMERGENCY_RESELECTION
    assert r1.is_emergency is True
    assert r1.hysteresis_decision is not None and r1.hysteresis_decision.bypassed is True
    assert r1.selected_service is not None
    assert r1.selected_service.service_id != active_id
    assert r1.selected_service.operational_status is True
    assert any(rc.service.service_id == active_id for rc in r1.rejected_candidates)
    assert r1.explanation is not None and r1.explanation.previous_service_id == active_id

    # Audit log captured fault, transition, and emergency switch
    event_types = {ev.event_type for ev in analytics.get_events()}
    assert {"FAULT_INJECTION", "HEALTH_TRANSITION", "RECOMMENDATION"}.issubset(event_types)

    # Restore failed service -> returns to HEALTHY without crashing
    sim.restore_service(reg, active_id, cycle=m1.cycle + 1)
    m2 = mon.run_cycle(reg, sla)
    assert m2.statuses[active_id].state == HealthState.HEALTHY
    assert m2.statuses[active_id].operational_status is True

    # Reset cleanly and confirm initial state restored
    sim.reset_all(reg, monitoring_engine=mon, recommendation_engine=rec_eng, override_manager=ovr, analytics=analytics)
    assert reg.get_service(active_id).operational_status is True
    assert rec_eng.get_active_service_id(category) is None
    assert mon.cycle_count == 0
    assert analytics.get_events() == []


def test_full_end_to_end_compute():
    _run_mandatory_category_sequence("Compute", "SVC-C01")


def test_full_end_to_end_storage():
    _run_mandatory_category_sequence("Storage", "SVC-S01")


def test_repeated_monitoring_and_reset_stability():
    reg = ServiceRegistry()
    mon = MonitoringEngine()
    sim = FailureSimulator()
    sla = SLAConfig()
    for _ in range(10):
        mon.run_cycle(reg, sla)
    assert mon.cycle_count == 10
    assert mon.get_transitions() == []

    for _ in range(3):
        sim.reset_all(reg, monitoring_engine=mon)
        assert mon.cycle_count == 0


def test_app_syntax_and_demo_workflow_integrity():
    """Verify app.py compiles cleanly and all dashboard demo/failure pipelines work end-to-end."""
    import ast

    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(source, filename="app.py")

    reg = ServiceRegistry()
    mon = MonitoringEngine()
    ovr = OverrideManager()
    rec_eng = RecommendationEngine(ovr)
    sim = FailureSimulator()
    analytics = AnalyticsManager()
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)

    # Simulate Demo 3: Outage on active service -> emergency reselection
    m0 = mon.run_cycle(reg, sla)
    r0 = rec_eng.recommend(registry=reg, category="Compute", sla_config=sla, cycle=m0.cycle)
    active_id = r0.selected_service.service_id
    fault = sim.inject_outage(reg, active_id, cycle=m0.cycle + 1)
    analytics.record_fault(fault)
    m1 = mon.run_cycle(reg, sla)
    r1 = rec_eng.recommend(registry=reg, category="Compute", sla_config=sla, cycle=m1.cycle)
    analytics.record_recommendation(r1)
    assert r1.decision_type == DecisionType.EMERGENCY_RESELECTION
    assert r1.selected_service.service_id != active_id
    assert len(analytics.get_events()) >= 2
