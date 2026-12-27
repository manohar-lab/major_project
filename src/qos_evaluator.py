"""QoS evaluation module using immutable baseline min-max normalization.

Preferred directions:
- Latency: lower is better  -> (baseline_max - current) / (baseline_max - baseline_min)
- Cost:    lower is better  -> (baseline_max - current) / (baseline_max - baseline_min)
- Availability: higher is better -> (current - baseline_min) / (baseline_max - baseline_min)
- Reliability:  higher is better -> (current - baseline_min) / (baseline_max - baseline_min)

Normalized values are clamped to [0.0, 1.0] so extreme fault values do not distort
utility bounds. Zero-width baseline ranges return 1.0 when current meets or beats
the baseline in the preferred direction, and 0.0 when strictly worse.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional

from src.service_registry import BaselineBounds, CloudService, QOS_METRICS


METRIC_DIRECTIONS: dict[str, str] = {
    "latency": "lower_is_better",
    "cost": "lower_is_better",
    "availability": "higher_is_better",
    "reliability": "higher_is_better",
}


def _check_finite_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (not NaN or infinity).")
    if num < 0.0:
        raise ValueError(f"{name} cannot be negative, got {num}.")
    return num


@dataclass(frozen=True)
class QoSWeights:
    """Configurable weights for the four QoS parameters (defaults match Figure 5.3)."""

    latency: float = 0.35
    cost: float = 0.20
    availability: float = 0.30
    reliability: float = 0.15

    def __post_init__(self) -> None:
        object.__setattr__(self, "latency", _check_finite_non_negative(self.latency, "latency weight"))
        object.__setattr__(self, "cost", _check_finite_non_negative(self.cost, "cost weight"))
        object.__setattr__(
            self, "availability", _check_finite_non_negative(self.availability, "availability weight")
        )
        object.__setattr__(
            self, "reliability", _check_finite_non_negative(self.reliability, "reliability weight")
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "latency": self.latency,
            "cost": self.cost,
            "availability": self.availability,
            "reliability": self.reliability,
        }

    def normalized(self) -> tuple[dict[str, float], bool]:
        """Return normalized weights summing to 1.0 and equal-weight fallback flag."""
        total = self.latency + self.cost + self.availability + self.reliability
        if math.isclose(total, 0.0, abs_tol=1e-12):
            equal = 1.0 / len(QOS_METRICS)
            return {metric: equal for metric in QOS_METRICS}, True
        return {metric: getattr(self, metric) / total for metric in QOS_METRICS}, False


@dataclass(frozen=True)
class MetricEvaluation:
    """Detailed evaluation result for a single QoS metric."""

    metric: str
    direction: str
    raw_value: float
    baseline_min: float
    baseline_max: float
    normalized_value: float
    weight: float
    weighted_contribution: float
    zero_width_range: bool


@dataclass(frozen=True)
class QoSEvaluationResult:
    """Structured QoS utility evaluation for one cloud service."""

    service_id: str
    service_name: str
    category: str
    score: float
    raw_weights: dict[str, float]
    normalized_weights: dict[str, float]
    used_equal_weight_fallback: bool
    metrics: dict[str, MetricEvaluation]
    formula_display: str

    def to_dict(self) -> dict:
        row = {
            "service_id": self.service_id,
            "service_name": self.service_name,
            "category": self.category,
            "qos_score": round(self.score, 6),
            "formula_display": self.formula_display,
        }
        for metric in QOS_METRICS:
            me = self.metrics[metric]
            row[f"raw_{metric}"] = me.raw_value
            row[f"norm_{metric}"] = round(me.normalized_value, 6)
            row[f"weight_{metric}"] = round(me.weight, 6)
            row[f"contrib_{metric}"] = round(me.weighted_contribution, 6)
        return row


def normalize_metric_value(
    metric: str,
    current_value: float,
    baseline_min: float,
    baseline_max: float,
) -> tuple[float, bool]:
    """Normalize a single metric value using immutable baseline bounds.

    Returns (clamped_normalized_value, zero_width_range_flag).
    """
    if metric not in METRIC_DIRECTIONS:
        raise ValueError(f"Unsupported QoS metric: '{metric}'.")
    current = _check_finite_non_negative(current_value, metric)
    b_min = _check_finite_non_negative(baseline_min, f"{metric} baseline_min")
    b_max = _check_finite_non_negative(baseline_max, f"{metric} baseline_max")
    if b_max < b_min:
        raise ValueError(
            f"Invalid baseline bounds for {metric}: max ({b_max}) < min ({b_min})."
        )

    direction = METRIC_DIRECTIONS[metric]
    width = b_max - b_min
    if math.isclose(width, 0.0, rel_tol=0.0, abs_tol=1e-12):
        # Zero-width range: award 1.0 if meeting/beating baseline, else 0.0.
        if direction == "lower_is_better":
            norm = 1.0 if current <= b_min + 1e-12 else 0.0
        else:
            norm = 1.0 if current >= b_max - 1e-12 else 0.0
        return norm, True

    if direction == "lower_is_better":
        raw_norm = (b_max - current) / width
    else:
        raw_norm = (current - b_min) / width

    clamped = max(0.0, min(1.0, raw_norm))
    return clamped, False


class QoSEvaluator:
    """Evaluates cloud services using weighted normalized QoS utility scoring."""

    def __init__(self, default_weights: Optional[QoSWeights] = None) -> None:
        self.default_weights = default_weights if default_weights is not None else QoSWeights()

    def evaluate_service(
        self,
        service: CloudService,
        baseline_bounds: dict[str, BaselineBounds],
        weights: Optional[QoSWeights] = None,
    ) -> QoSEvaluationResult:
        """Calculate the weighted QoS score and detailed breakdown for one service."""
        active_weights = weights if weights is not None else self.default_weights
        norm_weights, used_fallback = active_weights.normalized()

        metrics_eval: dict[str, MetricEvaluation] = {}
        total_score = 0.0

        for metric in QOS_METRICS:
            if metric not in baseline_bounds:
                raise ValueError(
                    f"Missing baseline bounds for metric '{metric}' in category '{service.category}'."
                )
            bounds = baseline_bounds[metric]
            raw_val = _check_finite_non_negative(getattr(service, metric), f"{service.service_id}.{metric}")
            norm_val, zero_width = normalize_metric_value(
                metric=metric,
                current_value=raw_val,
                baseline_min=bounds.min_value,
                baseline_max=bounds.max_value,
            )
            w = norm_weights[metric]
            contrib = w * norm_val
            total_score += contrib
            metrics_eval[metric] = MetricEvaluation(
                metric=metric,
                direction=METRIC_DIRECTIONS[metric],
                raw_value=raw_val,
                baseline_min=bounds.min_value,
                baseline_max=bounds.max_value,
                normalized_value=norm_val,
                weight=w,
                weighted_contribution=contrib,
                zero_width_range=zero_width,
            )

        # Clamp tiny floating-point overshoot strictly into [0, 1]
        total_score = max(0.0, min(1.0, total_score))

        formula_display = self.format_formula_display(metrics_eval, total_score)

        return QoSEvaluationResult(
            service_id=service.service_id,
            service_name=service.name,
            category=service.category,
            score=total_score,
            raw_weights=active_weights.as_dict(),
            normalized_weights=norm_weights,
            used_equal_weight_fallback=used_fallback,
            metrics=metrics_eval,
            formula_display=formula_display,
        )

    def evaluate_services(
        self,
        services: Iterable[CloudService],
        baseline_bounds: dict[str, BaselineBounds],
        weights: Optional[QoSWeights] = None,
    ) -> list[QoSEvaluationResult]:
        """Evaluate a collection of services in deterministic service_id order."""
        sorted_services = sorted(services, key=lambda s: s.service_id)
        return [self.evaluate_service(svc, baseline_bounds, weights) for svc in sorted_services]

    @staticmethod
    def format_formula_display(metrics_eval: dict[str, MetricEvaluation], total_score: float) -> str:
        """Build a readable mathematical QoS calculation formula string."""
        lat = metrics_eval["latency"]
        cost = metrics_eval["cost"]
        avail = metrics_eval["availability"]
        rel = metrics_eval["reliability"]
        return (
            f"QoS Score = "
            f"{lat.weight:.2f}({lat.normalized_value:.3f}) + "
            f"{cost.weight:.2f}({cost.normalized_value:.3f}) + "
            f"{avail.weight:.2f}({avail.normalized_value:.3f}) + "
            f"{rel.weight:.2f}({rel.normalized_value:.3f}) = "
            f"{total_score:.3f}"
        )
