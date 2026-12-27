"""Unit tests for src/explainability.py."""

from src.recommendation_engine import RecommendationEngine
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig


def test_explanation_generated_dynamically_for_emergency():
    reg = ServiceRegistry()
    engine = RecommendationEngine()
    sla = SLAConfig(max_latency=100.0)

    init_res = engine.recommend(registry=reg, category="Compute", sla_config=sla, cycle=1)
    assert init_res.explanation is not None
    active_svc = init_res.selected_service
    assert active_svc is not None
    assert active_svc.name in init_res.explanation.summary
    assert "QoS Score =" in init_res.explanation.mathematical_breakdown

    # Trigger latency violation emergency reselection on the active service
    reg.update_service_metrics(active_svc.service_id, latency=180.0)
    emerg_res = engine.recommend(registry=reg, category="Compute", sla_config=sla, cycle=2)
    exp = emerg_res.explanation
    assert exp is not None
    assert exp.is_emergency is True
    assert exp.decision_type == "EMERGENCY_RESELECTION"
    assert active_svc.name in exp.plain_text
    assert emerg_res.selected_service.service_id != active_svc.service_id
    assert "180.00 ms" in exp.plain_text
    assert "BYPASSED" in exp.hysteresis_summary
    assert "BYPASSED" in exp.cooldown_summary
    assert len(exp.rejected_summary) >= 1
