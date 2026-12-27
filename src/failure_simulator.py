"""Controlled synthetic fault injection engine for live failure demonstrations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Optional

from src.service_registry import ServiceRegistry


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _validate_fault_value(value: float, name: str, min_value: float = 0.0, max_value: Optional[float] = None) -> float:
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
class FaultRecord:
    """Captures a before/after snapshot of a single synthetic fault operation."""

    timestamp: str
    cycle: int
    service_id: str
    service_name: str
    category: str
    fault_type: str
    before: dict
    after: dict
    description: str


class FailureSimulator:
    """Injects deterministic synthetic faults into the local ServiceRegistry.

    Never interacts with real cloud APIs or external infrastructure.
    """

    def __init__(self) -> None:
        self._history: list[FaultRecord] = []

    def get_history(self) -> list[FaultRecord]:
        return list(self._history)

    def get_last_fault(self) -> Optional[FaultRecord]:
        return self._history[-1] if self._history else None

    def inject_latency_spike(
        self,
        registry: ServiceRegistry,
        service_id: str,
        new_latency: float,
        cycle: int = 0,
    ) -> FaultRecord:
        """Inject a latency spike into the specified service."""
        latency_val = _validate_fault_value(new_latency, "Injected latency", min_value=0.0)
        before = registry.get_service(service_id)
        after = registry.update_service_metrics(service_id, latency=latency_val)
        record = FaultRecord(
            timestamp=_utc_timestamp(),
            cycle=cycle,
            service_id=after.service_id,
            service_name=after.name,
            category=after.category,
            fault_type="LATENCY_SPIKE",
            before=before.to_dict(),
            after=after.to_dict(),
            description=(
                f"Latency changed from {before.latency:.2f} ms to {after.latency:.2f} ms."
            ),
        )
        self._history.append(record)
        return record

    def reduce_availability(
        self,
        registry: ServiceRegistry,
        service_id: str,
        new_availability: float,
        cycle: int = 0,
    ) -> FaultRecord:
        """Reduce availability percentage for the specified service."""
        avail_val = _validate_fault_value(
            new_availability, "Injected availability", min_value=0.0, max_value=100.0
        )
        before = registry.get_service(service_id)
        after = registry.update_service_metrics(service_id, availability=avail_val)
        record = FaultRecord(
            timestamp=_utc_timestamp(),
            cycle=cycle,
            service_id=after.service_id,
            service_name=after.name,
            category=after.category,
            fault_type="AVAILABILITY_REDUCTION",
            before=before.to_dict(),
            after=after.to_dict(),
            description=(
                f"Availability changed from {before.availability:.2f}% to {after.availability:.2f}%."
            ),
        )
        self._history.append(record)
        return record

    def reduce_reliability(
        self,
        registry: ServiceRegistry,
        service_id: str,
        new_reliability: float,
        cycle: int = 0,
    ) -> FaultRecord:
        """Optional extension: reduce reliability percentage for the specified service."""
        rel_val = _validate_fault_value(
            new_reliability, "Injected reliability", min_value=0.0, max_value=100.0
        )
        before = registry.get_service(service_id)
        after = registry.update_service_metrics(service_id, reliability=rel_val)
        record = FaultRecord(
            timestamp=_utc_timestamp(),
            cycle=cycle,
            service_id=after.service_id,
            service_name=after.name,
            category=after.category,
            fault_type="RELIABILITY_REDUCTION",
            before=before.to_dict(),
            after=after.to_dict(),
            description=(
                f"Reliability changed from {before.reliability:.2f}% to {after.reliability:.2f}%."
            ),
        )
        self._history.append(record)
        return record

    def inject_outage(
        self,
        registry: ServiceRegistry,
        service_id: str,
        cycle: int = 0,
    ) -> FaultRecord:
        """Simulate a complete service outage (operational_status = False)."""
        before = registry.get_service(service_id)
        after = registry.set_operational_status(service_id, False)
        record = FaultRecord(
            timestamp=_utc_timestamp(),
            cycle=cycle,
            service_id=after.service_id,
            service_name=after.name,
            category=after.category,
            fault_type="COMPLETE_OUTAGE",
            before=before.to_dict(),
            after=after.to_dict(),
            description=(
                f"Complete outage injected: {after.name} ({after.service_id}) is now operationally DOWN."
            ),
        )
        self._history.append(record)
        return record

    def restore_service(
        self,
        registry: ServiceRegistry,
        service_id: str,
        cycle: int = 0,
    ) -> FaultRecord:
        """Restore a single service's operational status and baseline QoS metrics."""
        before = registry.get_service(service_id)
        after = registry.restore_service(service_id)
        record = FaultRecord(
            timestamp=_utc_timestamp(),
            cycle=cycle,
            service_id=after.service_id,
            service_name=after.name,
            category=after.category,
            fault_type="SERVICE_RESTORATION",
            before=before.to_dict(),
            after=after.to_dict(),
            description=(
                f"Service {after.name} ({after.service_id}) restored to baseline metrics "
                f"(latency {after.latency:.2f} ms, availability {after.availability:.2f}%, operational UP)."
            ),
        )
        self._history.append(record)
        return record

    def reset_all(
        self,
        registry: ServiceRegistry,
        monitoring_engine=None,
        recommendation_engine=None,
        override_manager=None,
        analytics=None,
    ) -> None:
        """Globally reset runtime metrics, history, monitoring, overrides, and audit logs."""
        registry.reset_all()
        self._history.clear()
        if monitoring_engine is not None:
            monitoring_engine.reset()
        if recommendation_engine is not None:
            recommendation_engine.reset()
        if override_manager is not None:
            override_manager.reset()
        if analytics is not None:
            analytics.reset()
