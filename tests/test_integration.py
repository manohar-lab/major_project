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
    _run_mandatory_category_sequence("Compute", "CMP-01")


def test_full_end_to_end_storage():
    _run_mandatory_category_sequence("Storage", "STR-01")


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


def test_streamlit_dashboard_startup_and_demo_interactions(tmp_path, monkeypatch):
    """Verify Streamlit app launches without exceptions and interactive demo buttons execute real logic."""
    st_dir = tmp_path / ".streamlit"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    app_path = str(PROJECT_ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Click Demo 3 (Complete Cloud Failure)
    demo3 = next(b for b in at.button if b.key == "demo_btn_3")
    demo3.click().run()
    assert not at.exception
    assert at.session_state["recommendation_engine"].get_last_result("Compute").decision_type == "EMERGENCY_RESELECTION"
    assert at.session_state["recommendation_engine"].get_active_service_id("Compute") == "CMP-02"

    # Click Demo 4 (Hysteresis Protection)
    demo4 = next(b for b in at.button if b.key == "demo_btn_4")
    demo4.click().run()
    assert not at.exception
    assert at.session_state["recommendation_engine"].get_last_result("Compute").decision_type == "RETAIN_CURRENT"

    # Click Demo 6 (No Eligible Service)
    demo6 = next(b for b in at.button if b.key == "demo_btn_6")
    demo6.click().run()
    assert not at.exception
    assert at.session_state["recommendation_engine"].get_last_result("Compute").decision_type == "NO_ELIGIBLE_SERVICE"
    assert at.session_state["recommendation_engine"].get_active_service_id("Compute") is None

    # Click Reset Demo
    reset_btn = next(b for b in at.button if b.key == "demo_reset_btn")
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["recommendation_engine"].get_active_service_id("Compute") == "CMP-01"
