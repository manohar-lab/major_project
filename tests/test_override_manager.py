"""Unit tests for src/override_manager.py."""

from src.override_manager import OperatingMode, OverrideManager
from src.recommendation_engine import DecisionType, RecommendationEngine
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig


def test_valid_manual_override_accepted_and_return_to_auto():
    reg = ServiceRegistry()
    mgr = OverrideManager()
    engine = RecommendationEngine(mgr)
    sla = SLAConfig()

    val, rec = engine.apply_manual_override(
        registry=reg,
        service_id="SVC-C02",
        category="Compute",
        sla_config=sla,
        cycle=1,
    )
    assert val.accepted is True
    assert mgr.get_mode("Compute") == OperatingMode.MANUAL_OVERRIDE
    assert rec.selected_service.service_id == "SVC-C02"
    assert rec.decision_type == DecisionType.MANUAL_SELECTION

    engine.return_to_automatic("Compute")
    assert mgr.get_mode("Compute") == OperatingMode.AUTOMATIC


def test_unsafe_and_wrong_category_overrides_rejected():
    reg = ServiceRegistry()
    mgr = OverrideManager()
    engine = RecommendationEngine(mgr)
    sla = SLAConfig(max_latency=100.0)

    # Wrong category
    val_wrong, _ = engine.apply_manual_override(
        registry=reg, service_id="SVC-S01", category="Compute", sla_config=sla
    )
    assert val_wrong.accepted is False
    assert val_wrong.decision_type == "MANUAL_OVERRIDE_REJECTED"

    # Down service
    reg.set_operational_status("SVC-C04", False)
    val_down, _ = engine.apply_manual_override(
        registry=reg, service_id="SVC-C04", category="Compute", sla_config=sla
    )
    assert val_down.accepted is False
    assert mgr.get_mode("Compute") == OperatingMode.AUTOMATIC


def test_emergency_revocation_on_active_manual_override():
    reg = ServiceRegistry()
    mgr = OverrideManager()
    engine = RecommendationEngine(mgr)
    sla = SLAConfig(max_latency=100.0)

    val, _ = engine.apply_manual_override(
        registry=reg, service_id="SVC-C02", category="Compute", sla_config=sla, cycle=1
    )
    assert val.accepted is True

    # Inject outage on manually selected service
    reg.set_operational_status("SVC-C02", False)
    rec = engine.recommend(registry=reg, category="Compute", sla_config=sla, cycle=2)

    assert rec.override_revoked is True
    assert mgr.get_mode("Compute") == OperatingMode.AUTOMATIC
    assert rec.decision_type == DecisionType.EMERGENCY_RESELECTION
    assert rec.selected_service.service_id != "SVC-C02"
    assert rec.selected_service.operational_status is True
