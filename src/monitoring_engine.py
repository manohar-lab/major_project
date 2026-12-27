"""Periodic health monitoring engine with four-state classification and history tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Optional

import pandas as pd

from src.monitoring_config import HealthState, HEALTH_STATE_ORDER, MonitoringConfig
from src.service_registry import CloudService, ServiceRegistry
from src.sla_config import SLAConfig, evaluate_sla


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True)
class HealthStatus:
    """Health assessment snapshot for one cloud service in a monitoring cycle."""

    service_id: str
    service_name: str
    category: str
    state: HealthState
    operational_status: bool
    warnings: list[str]
    sla_violations: list[str]
    reason: str
    timestamp: str
    cycle: int
    latency: float
    availability: float
    reliability: float
    cost: float


@dataclass(frozen=True)
class HealthTransitionEvent:
    """Recorded only when a service's health state changes from its previous state."""

    timestamp: str
    cycle: int
    service_id: str
    service_name: str
    category: str
    previous_state: str
    current_state: str
    reason: str
    latency: float
    availability: float
    reliability: float

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "cycle": self.cycle,
            "service_id": self.service_id,
            "service_name": self.service_name,
            "category": self.category,
            "previous_state": self.previous_state,
            "current_state": self.current_state,
            "reason": self.reason,
            "latency": self.latency,
            "availability": self.availability,
            "reliability": self.reliability,
        }


@dataclass(frozen=True)
class MonitoringCycleResult:
    """Complete outcome of one monitoring cycle across all services."""

    cycle: int
    timestamp: str
    statuses: dict[str, HealthStatus]
    counts: dict[str, int]
    transitions: list[HealthTransitionEvent]
    duration_ms: float


def classify_service_health(
    service: CloudService,
    baseline: CloudService,
    sla_config: SLAConfig,
    monitoring_config: MonitoringConfig,
) -> tuple[HealthState, list[str], list[str], str]:
    """Classify a service strictly according to priority:

    1. IF unavailable -> DOWN
    2. ELIF hard SLA violation -> CRITICAL
    3. ELIF health warning (e.g., latency > 1.2x baseline) -> DEGRADED
    4. ELSE -> HEALTHY
    """
    if not service.operational_status:
        return (
            HealthState.DOWN,
            [],
            ["Service is operationally unavailable (DOWN)."],
            "Service is operationally unavailable (DOWN).",
        )

    sla_eval = evaluate_sla(service, sla_config)
    if not sla_eval.eligible:
        reason = "; ".join(sla_eval.reasons)
        return HealthState.CRITICAL, [], list(sla_eval.reasons), reason

    warnings: list[str] = []
    lat_warning_limit = baseline.latency * monitoring_config.degraded_latency_multiplier
    if service.latency > lat_warning_limit + 1e-12:
        warnings.append(
            f"Latency {service.latency:.2f} ms exceeds warning threshold "
            f"{lat_warning_limit:.2f} ms ({monitoring_config.degraded_latency_multiplier:.1f}x baseline "
            f"{baseline.latency:.2f} ms)."
        )

    avail_warning_floor = max(0.0, baseline.availability - monitoring_config.degraded_availability_margin)
    if service.availability < avail_warning_floor - 1e-12:
        warnings.append(
            f"Availability {service.availability:.2f}% dropped below baseline warning floor "
            f"{avail_warning_floor:.2f}%."
        )

    rel_warning_floor = max(0.0, baseline.reliability - monitoring_config.degraded_reliability_margin)
    if service.reliability < rel_warning_floor - 1e-12:
        warnings.append(
            f"Reliability {service.reliability:.2f}% dropped below baseline warning floor "
            f"{rel_warning_floor:.2f}%."
        )

    if warnings:
        return HealthState.DEGRADED, warnings, [], "; ".join(warnings)

    return (
        HealthState.HEALTHY,
        [],
        [],
        "Service is operational, SLA-compliant, and within baseline health tolerance.",
    )


class MonitoringEngine:
    """Thread-safe periodic health monitoring engine with transition deduplication."""

    def __init__(self, config: Optional[MonitoringConfig] = None) -> None:
        self.config = config if config is not None else MonitoringConfig()
        self._lock = threading.RLock()
        self._cycle_count: int = 0
        self._last_cycle_timestamp: Optional[str] = None
        self._last_cycle_duration_ms: float = 0.0
        self._previous_states: dict[str, HealthState] = {}
        self._current_statuses: dict[str, HealthStatus] = {}
        self._transitions: deque[HealthTransitionEvent] = deque(maxlen=self.config.history_retention)
        self._metrics_history: deque[dict] = deque(maxlen=self.config.history_retention * 16)

    def update_config(self, config: MonitoringConfig) -> None:
        """Update monitoring configuration while retaining history up to retention limit."""
        with self._lock:
            old_retention = self.config.history_retention
            self.config = config
            if config.history_retention != old_retention:
                self._transitions = deque(self._transitions, maxlen=config.history_retention)
                self._metrics_history = deque(self._metrics_history, maxlen=config.history_retention * 16)

    @property
    def cycle_count(self) -> int:
        with self._lock:
            return self._cycle_count

    @property
    def last_cycle_timestamp(self) -> Optional[str]:
        with self._lock:
            return self._last_cycle_timestamp

    @property
    def last_cycle_duration_ms(self) -> float:
        with self._lock:
            return self._last_cycle_duration_ms

    def run_cycle(
        self,
        registry: ServiceRegistry,
        sla_config: SLAConfig,
        config: Optional[MonitoringConfig] = None,
    ) -> MonitoringCycleResult:
        """Execute a single monitoring cycle over every service in the registry."""
        t0 = time.perf_counter()
        with self._lock:
            active_cfg = config if config is not None else self.config
            if config is not None:
                self.update_config(config)

            self._cycle_count += 1
            cycle = self._cycle_count
            ts = _utc_timestamp()
            self._last_cycle_timestamp = ts

            statuses: dict[str, HealthStatus] = {}
            counts: dict[str, int] = {state: 0 for state in HEALTH_STATE_ORDER}
            transitions: list[HealthTransitionEvent] = []

            services = registry.get_all_services()
            for svc in services:
                baseline = registry.get_baseline_service(svc.service_id)
                state, warnings, violations, reason = classify_service_health(
                    service=svc,
                    baseline=baseline,
                    sla_config=sla_config,
                    monitoring_config=active_cfg,
                )
                status = HealthStatus(
                    service_id=svc.service_id,
                    service_name=svc.name,
                    category=svc.category,
                    state=state,
                    operational_status=svc.operational_status,
                    warnings=warnings,
                    sla_violations=violations,
                    reason=reason,
                    timestamp=ts,
                    cycle=cycle,
                    latency=svc.latency,
                    availability=svc.availability,
                    reliability=svc.reliability,
                    cost=svc.cost,
                )
                statuses[svc.service_id] = status
                counts[state.value] += 1

                # Record transition ONLY if state changed (deduplicate unchanged states).
                prev_state = self._previous_states.get(svc.service_id)
                if prev_state is not None and prev_state != state:
                    event = HealthTransitionEvent(
                        timestamp=ts,
                        cycle=cycle,
                        service_id=svc.service_id,
                        service_name=svc.name,
                        category=svc.category,
                        previous_state=prev_state.value,
                        current_state=state.value,
                        reason=reason,
                        latency=svc.latency,
                        availability=svc.availability,
                        reliability=svc.reliability,
                    )
                    transitions.append(event)
                    self._transitions.append(event)

                self._previous_states[svc.service_id] = state

                self._metrics_history.append(
                    {
                        "timestamp": ts,
                        "cycle": cycle,
                        "service_id": svc.service_id,
                        "service_name": svc.name,
                        "category": svc.category,
                        "health_state": state.value,
                        "latency": svc.latency,
                        "availability": svc.availability,
                        "reliability": svc.reliability,
                        "cost": svc.cost,
                        "operational_status": svc.operational_status,
                    }
                )

            self._current_statuses = statuses
            duration_ms = (time.perf_counter() - t0) * 1000.0
            self._last_cycle_duration_ms = duration_ms

            return MonitoringCycleResult(
                cycle=cycle,
                timestamp=ts,
                statuses=dict(statuses),
                counts=counts,
                transitions=transitions,
                duration_ms=duration_ms,
            )

    def get_current_statuses(self, category: Optional[str] = None) -> dict[str, HealthStatus]:
        with self._lock:
            if category is None:
                return dict(self._current_statuses)
            return {
                sid: st for sid, st in self._current_statuses.items() if st.category == category
            }

    def get_health_counts(self, category: Optional[str] = None) -> dict[str, int]:
        with self._lock:
            counts = {state: 0 for state in HEALTH_STATE_ORDER}
            for st in self._current_statuses.values():
                if category is None or st.category == category:
                    counts[st.state.value] += 1
            return counts

    def get_transitions(self, category: Optional[str] = None) -> list[HealthTransitionEvent]:
        with self._lock:
            if category is None:
                return list(self._transitions)
            return [ev for ev in self._transitions if ev.category == category]

    def get_transitions_dataframe(self, category: Optional[str] = None) -> pd.DataFrame:
        events = [ev.to_dict() for ev in self.get_transitions(category=category)]
        return pd.DataFrame(
            events,
            columns=[
                "timestamp",
                "cycle",
                "service_id",
                "service_name",
                "category",
                "previous_state",
                "current_state",
                "reason",
                "latency",
                "availability",
                "reliability",
            ],
        )

    def get_metrics_history_dataframe(self, category: Optional[str] = None) -> pd.DataFrame:
        with self._lock:
            rows = list(self._metrics_history)
        if category is not None:
            rows = [r for r in rows if r["category"] == category]
        return pd.DataFrame(
            rows,
            columns=[
                "timestamp",
                "cycle",
                "service_id",
                "service_name",
                "category",
                "health_state",
                "latency",
                "availability",
                "reliability",
                "cost",
                "operational_status",
            ],
        )

    def reset(self) -> None:
        with self._lock:
            self._cycle_count = 0
            self._last_cycle_timestamp = None
            self._last_cycle_duration_ms = 0.0
            self._previous_states.clear()
            self._current_statuses.clear()
            self._transitions.clear()
            self._metrics_history.clear()
