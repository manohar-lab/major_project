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
    assert "Compute-Alpha" in init_res.explanation.summary
    assert "QoS Score =" in init_res.explanation.mathematical_breakdown

    # Trigger latency violation emergency reselection
    reg.update_service_metrics("CMP-01", latency=180.0)
    emerg_res = engine.recommend(registry=reg, category="Compute", sla_config=sla, cycle=2)
    exp = emerg_res.explanation
    assert exp is not None
    assert exp.is_emergency is True
    assert exp.decision_type == "EMERGENCY_RESELECTION"
    assert "Compute-Alpha" in exp.plain_text
    assert "Compute-Beta" in exp.plain_text
    assert "180.00 ms" in exp.plain_text
    assert "BYPASSED" in exp.hysteresis_summary
    assert "BYPASSED" in exp.cooldown_summary
    assert len(exp.rejected_summary) == 1
