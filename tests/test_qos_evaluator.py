"""Unit tests for src/qos_evaluator.py."""

import math
import pytest

from src.qos_evaluator import QoSEvaluator, QoSWeights, normalize_metric_value
from src.service_registry import CloudService, ServiceRegistry


def test_metric_directions_lower_and_higher_is_better():
    lat_fast, _ = normalize_metric_value("latency", 40.0, 40.0, 85.0)
    lat_slow, _ = normalize_metric_value("latency", 85.0, 40.0, 85.0)
    assert math.isclose(lat_fast, 1.0)
    assert math.isclose(lat_slow, 0.0)

    cost_cheap, _ = normalize_metric_value("cost", 0.09, 0.09, 0.18)
    cost_exp, _ = normalize_metric_value("cost", 0.18, 0.09, 0.18)
    assert math.isclose(cost_cheap, 1.0)
    assert math.isclose(cost_exp, 0.0)

    av_high, _ = normalize_metric_value("availability", 99.8, 99.2, 99.8)
    av_low, _ = normalize_metric_value("availability", 99.2, 99.2, 99.8)
    assert math.isclose(av_high, 1.0)
    assert math.isclose(av_low, 0.0)

    rel_high, _ = normalize_metric_value("reliability", 99.5, 99.0, 99.5)
    rel_low, _ = normalize_metric_value("reliability", 99.0, 99.0, 99.5)
    assert math.isclose(rel_high, 1.0)
    assert math.isclose(rel_low, 0.0)


def test_weight_normalization_and_all_zero_fallback():
    w = QoSWeights(latency=3.0, cost=1.5, availability=3.0, reliability=2.5)
    norm, fallback = w.normalized()
    assert fallback is False
    assert math.isclose(sum(norm.values()), 1.0)
    assert math.isclose(norm["latency"], 0.30)

    w_zero = QoSWeights(latency=0.0, cost=0.0, availability=0.0, reliability=0.0)
    norm_z, fallback_z = w_zero.normalized()
    assert fallback_z is True
    assert all(math.isclose(v, 0.25) for v in norm_z.values())


def test_zero_width_baseline_bounds_handled_safely():
    # Equal baseline bounds -> 1.0 if meeting/beating baseline, 0.0 if strictly worse
    n_eq, zw = normalize_metric_value("latency", 50.0, 50.0, 50.0)
    assert zw is True
    assert n_eq == 1.0
    n_worse, _ = normalize_metric_value("latency", 60.0, 50.0, 50.0)
    assert n_worse == 0.0
    n_av_worse, _ = normalize_metric_value("availability", 98.0, 99.5, 99.5)
    assert n_av_worse == 0.0


def test_clamping_and_invalid_inputs():
    over_lat, _ = normalize_metric_value("latency", 300.0, 40.0, 85.0)
    assert over_lat == 0.0
    better_lat, _ = normalize_metric_value("latency", 10.0, 40.0, 85.0)
    assert better_lat == 1.0

    with pytest.raises(ValueError):
        QoSWeights(latency=-0.1)
    with pytest.raises(ValueError):
        QoSWeights(cost=float("inf"))
    with pytest.raises(ValueError):
        normalize_metric_value("latency", float("nan"), 40.0, 85.0)


def test_deterministic_scoring_and_formula():
    reg = ServiceRegistry()
    ev = QoSEvaluator()
    svc = reg.get_service("CMP-01")
    bounds = reg.get_baseline_bounds("Compute")

    r1 = ev.evaluate_service(svc, bounds)
    r2 = ev.evaluate_service(svc, bounds)
    assert r1.score == r2.score
    assert math.isclose(r1.score, 0.85, abs_tol=1e-6)
    assert "QoS Score =" in r1.formula_display
