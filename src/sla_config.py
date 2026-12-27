"""Constraint-first SLA configuration and hard eligibility verification.

Hard SLA constraints:
1. Requested category match (when specified)
2. Operational service status == True
3. Latency <= maximum acceptable latency (equality allowed)
4. Availability >= minimum acceptable availability (equality allowed)
5. Reliability >= minimum acceptable reliability (equality allowed)

Cost participates in QoS utility scoring and is intentionally NOT a hard SLA
constraint. A high QoS score never overrides a hard SLA violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional

from src.service_registry import CloudService, SUPPORTED_CATEGORIES


def _validate_threshold(value: float, name: str, min_value: float = 0.0, max_value: Optional[float] = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (not NaN or infinity).")
    if num < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {num}.")
    if max_value is not None and num > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {num}.")
    return num


@dataclass(frozen=True)
class SLAConfig:
    """Configurable hard SLA eligibility thresholds."""

    max_latency: float = 100.0
    min_availability: float = 99.0
    min_reliability: float = 99.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_latency", _validate_threshold(self.max_latency, "max_latency", min_value=0.0)
        )
        object.__setattr__(
            self,
            "min_availability",
            _validate_threshold(self.min_availability, "min_availability", min_value=0.0, max_value=100.0),
        )
        object.__setattr__(
            self,
            "min_reliability",
            _validate_threshold(self.min_reliability, "min_reliability", min_value=0.0, max_value=100.0),
        )


@dataclass(frozen=True)
class SLAEvaluation:
    """Structured result of checking a single service against hard SLA rules."""

    service_id: str
    service_name: str
    category: str
    eligible: bool
    operational_status: bool
    reasons: list[str] = field(default_factory=list)
    violated_constraints: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def format_rejection_summary(self) -> str:
        """Human-readable summary for dashboards and audit logs."""
        if self.eligible:
            return f"Service: {self.service_name} | Status: Eligible (All SLA constraints satisfied)"
        bullet_lines = "\n".join(f"- {r}" for r in self.reasons)
        return f"Service: {self.service_name} | Status: Rejected\nReasons:\n{bullet_lines}"


def evaluate_sla(
    service: CloudService,
    sla_config: SLAConfig,
    expected_category: Optional[str] = None,
) -> SLAEvaluation:
    """Evaluate all mandatory SLA constraints for a cloud service.

    Does not short-circuit on the first violation so that multiple simultaneous
    violations are always reported completely.
    """
    reasons: list[str] = []
    violated_constraints: list[str] = []
    checks: list[dict[str, Any]] = []

    if expected_category is not None:
        if expected_category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported expected_category '{expected_category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        cat_ok = service.category == expected_category
        msg = (
            f"Category '{service.category}' matches requested '{expected_category}'."
            if cat_ok
            else f"Category '{service.category}' does not match requested category '{expected_category}'."
        )
        checks.append(
            {
                "constraint": "category",
                "actual": service.category,
                "operator": "==",
                "threshold": expected_category,
                "passed": cat_ok,
                "message": msg,
            }
        )
        if not cat_ok:
            reasons.append(msg)
            violated_constraints.append("category")

    # 1. Operational status
    op_ok = bool(service.operational_status)
    op_msg = (
        "Service is operationally available."
        if op_ok
        else "Service is operationally unavailable (DOWN)."
    )
    checks.append(
        {
            "constraint": "operational_status",
            "actual": op_ok,
            "operator": "==",
            "threshold": True,
            "passed": op_ok,
            "message": op_msg,
        }
    )
    if not op_ok:
        reasons.append(op_msg)
        violated_constraints.append("operational_status")

    # 2. Maximum latency (equality allowed)
    lat_ok = service.latency <= sla_config.max_latency + 1e-12
    lat_msg = (
        f"Latency {service.latency:.2f} ms is within maximum {sla_config.max_latency:.2f} ms."
        if lat_ok
        else f"Latency {service.latency:.2f} ms exceeds maximum {sla_config.max_latency:.2f} ms."
    )
    checks.append(
        {
            "constraint": "latency",
            "actual": f"{service.latency:.2f} ms",
            "operator": "<=",
            "threshold": f"{sla_config.max_latency:.2f} ms",
            "passed": lat_ok,
            "message": lat_msg,
        }
    )
    if not lat_ok:
        reasons.append(lat_msg)
        violated_constraints.append("latency")

    # 3. Minimum availability (equality allowed)
    avail_ok = service.availability >= sla_config.min_availability - 1e-12
    avail_msg = (
        f"Availability {service.availability:.2f}% meets minimum {sla_config.min_availability:.2f}%."
        if avail_ok
        else f"Availability {service.availability:.2f}% is below minimum {sla_config.min_availability:.2f}%."
    )
    checks.append(
        {
            "constraint": "availability",
            "actual": f"{service.availability:.2f}%",
            "operator": ">=",
            "threshold": f"{sla_config.min_availability:.2f}%",
            "passed": avail_ok,
            "message": avail_msg,
        }
    )
    if not avail_ok:
        reasons.append(avail_msg)
        violated_constraints.append("availability")

    # 4. Minimum reliability (equality allowed)
    rel_ok = service.reliability >= sla_config.min_reliability - 1e-12
    rel_msg = (
        f"Reliability {service.reliability:.2f}% meets minimum {sla_config.min_reliability:.2f}%."
        if rel_ok
        else f"Reliability {service.reliability:.2f}% is below minimum {sla_config.min_reliability:.2f}%."
    )
    checks.append(
        {
            "constraint": "reliability",
            "actual": f"{service.reliability:.2f}%",
            "operator": ">=",
            "threshold": f"{sla_config.min_reliability:.2f}%",
            "passed": rel_ok,
            "message": rel_msg,
        }
    )
    if not rel_ok:
        reasons.append(rel_msg)
        violated_constraints.append("reliability")

    return SLAEvaluation(
        service_id=service.service_id,
        service_name=service.name,
        category=service.category,
        eligible=len(violated_constraints) == 0,
        operational_status=op_ok,
        reasons=reasons,
        violated_constraints=violated_constraints,
        checks=checks,
    )
