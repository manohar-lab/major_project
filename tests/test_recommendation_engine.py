"""Unit tests for src/hysteresis_config.py and src/recommendation_engine.py."""

from src.hysteresis_config import HysteresisConfig, HysteresisState, evaluate_hysteresis
from src.recommendation_engine import DecisionType, RecommendationEngine
from src.service_registry import CloudService, ServiceRegistry
from src.sla_config import SLAConfig


def test_hysteresis_rules_and_emergency_bypass():
    cfg = HysteresisConfig(threshold=0.05, cooldown_cycles=2, enabled=True)
    state = HysteresisState()

    # Small improvement < 0.05 -> retain
    d1 = evaluate_hysteresis(
        current_score=0.810,
        alternative_score=0.835,
        config=cfg,
        state=state,
        current_cycle=5,
    )
    assert d1.should_switch is False
    assert d1.threshold_satisfied is False

    # Sufficient improvement >= 0.05 & no cooldown -> switch
    d2 = evaluate_hysteresis(
        current_score=0.800,
        alternative_score=0.860,
        config=cfg,
        state=state,
        current_cycle=5,
    )
    assert d2.should_switch is True
    state.record_switch(5)

    # Cooldown blocks immediate re-switch even if improvement >= 0.05
    d3 = evaluate_hysteresis(
        current_score=0.700,
        alternative_score=0.900,
        config=cfg,
        state=state,
        current_cycle=6,
    )
    assert d3.should_switch is False
    assert d3.remaining_cooldown == 1
    assert d3.cooldown_satisfied is False

    # Emergency bypasses both threshold and cooldown
    d4 = evaluate_hysteresis(
        current_score=0.810,
        alternative_score=0.815,
        config=cfg,
        state=state,
        current_cycle=6,
        is_emergency=True,
        emergency_reason="Active service DOWN",
    )
    assert d4.should_switch is True
    assert d4.bypassed is True


def test_equal_scores_no_switch_and_deterministic_tie_break():
    s1 = CloudService("CMP-01", "Compute-A", "Compute", 50.0, 0.15, 99.5, 99.5, True)
    s2 = CloudService("CMP-02", "Compute-B", "Compute", 50.0, 0.15, 99.5, 99.5, True)
    reg = ServiceRegistry([s2, s1])  # reversed input order
    engine = RecommendationEngine()

    r1 = engine.recommend(registry=reg, category="Compute", cycle=1)
    assert r1.decision_type == DecisionType.INITIAL_SELECTION
    assert r1.selected_service.service_id == "CMP-01"

    r2 = engine.recommend(
        registry=reg,
        category="Compute",
        hysteresis_config=HysteresisConfig(enabled=False),
        cycle=2,
    )
    assert r2.decision_type == DecisionType.RETAIN_CURRENT
    assert r2.selected_service.service_id == "CMP-01"


def test_no_eligible_service_and_single_eligible():
    reg = ServiceRegistry()
    engine = RecommendationEngine()
    sla = SLAConfig(max_latency=100.0)

    # Leave only SVC-C05 eligible
    reg.set_operational_status("SVC-C01", False)
    reg.set_operational_status("SVC-C02", False)
    reg.update_service_metrics("SVC-C03", latency=150.0)
    reg.set_operational_status("SVC-C04", False)
    r1 = engine.recommend(registry=reg, category="Compute", sla_config=sla, cycle=1)
    assert r1.selected_service.service_id == "SVC-C05"

    # Make SVC-C05 ineligible too -> NO_ELIGIBLE_SERVICE
    reg.update_service_metrics("SVC-C05", availability=95.0)
    r2 = engine.recommend(registry=reg, category="Compute", sla_config=sla, cycle=2)
    assert r2.decision_type == DecisionType.NO_ELIGIBLE_SERVICE
    assert r2.selected_service is None


def test_storage_category_isolation():
    reg = ServiceRegistry()
    engine = RecommendationEngine()
    rc = engine.recommend(registry=reg, category="Compute", cycle=1)
    rs = engine.recommend(registry=reg, category="Storage", cycle=1)
    assert rc.selected_service.category == "Compute"
    assert rs.selected_service.category == "Storage"

    # Outage in Compute must not affect Storage selection
    reg.set_operational_status(rc.selected_service.service_id, False)
    rs2 = engine.recommend(registry=reg, category="Storage", cycle=2)
    assert rs2.decision_type == DecisionType.RETAIN_CURRENT
    assert rs2.selected_service.service_id == rs.selected_service.service_id
