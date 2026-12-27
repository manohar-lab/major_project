"""Analytics, audit trail, deduplication, and CSV export helpers."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Iterable, Optional

import pandas as pd

from src.failure_simulator import FaultRecord
from src.monitoring_config import HEALTH_STATE_ORDER
from src.monitoring_engine import HealthStatus, HealthTransitionEvent
from src.recommendation_engine import RecommendationResult


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True)
class AuditEvent:
    """Single immutable audit trail record."""

    timestamp: str
    cycle: int
    service_id: str
    event_type: str
    previous_health_state: str
    new_health_state: str
    injected_fault: str
    previous_active_service: str
    new_active_service: str
    decision_type: str
    sla_violation_reasons: str
    score_difference: str
    switch_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


class AnalyticsManager:
    """Maintains structured audit logs, deduplicated health transitions, and exports."""

    def __init__(self, max_events: int = 1000) -> None:
        self._max_events = max(50, int(max_events))
        self._events: list[AuditEvent] = []
        self._last_health_state_by_service: dict[str, str] = {}

    def _append(self, event: AuditEvent) -> None:
        self._events.append(event)
        if len(self._events) > self._max_events:
            self._events = self._events[-self._max_events :]

    def record_event(
        self,
        *,
        cycle: int,
        service_id: str,
        event_type: str,
        previous_health_state: str = "",
        new_health_state: str = "",
        injected_fault: str = "",
        previous_active_service: str = "",
        new_active_service: str = "",
        decision_type: str = "",
        sla_violation_reasons: str = "",
        score_difference: Optional[float] = None,
        switch_reason: str = "",
        timestamp: Optional[str] = None,
    ) -> AuditEvent:
        ev = AuditEvent(
            timestamp=timestamp or _utc_timestamp(),
            cycle=int(cycle),
            service_id=service_id,
            event_type=event_type,
            previous_health_state=previous_health_state,
            new_health_state=new_health_state,
            injected_fault=injected_fault,
            previous_active_service=previous_active_service,
            new_active_service=new_active_service,
            decision_type=decision_type,
            sla_violation_reasons=sla_violation_reasons,
            score_difference=(f"{score_difference:+.4f}" if score_difference is not None else ""),
            switch_reason=switch_reason,
        )
        self._append(ev)
        return ev

    def record_monitoring_transitions(self, transitions: Iterable[HealthTransitionEvent]) -> int:
        """Record only genuine health state transitions (suppressing identical duplicates)."""
        added = 0
        for tr in transitions:
            last_seen = self._last_health_state_by_service.get(tr.service_id)
            if tr.previous_state == tr.current_state:
                continue
            if last_seen == tr.current_state and self._events and self._events[-1].service_id == tr.service_id and self._events[-1].event_type == "HEALTH_TRANSITION":
                continue
            self._last_health_state_by_service[tr.service_id] = tr.current_state
            self.record_event(
                timestamp=tr.timestamp,
                cycle=tr.cycle,
                service_id=tr.service_id,
                event_type="HEALTH_TRANSITION",
                previous_health_state=tr.previous_state,
                new_health_state=tr.current_state,
                switch_reason=tr.reason,
            )
            added += 1
        return added

    def record_fault(self, fault: FaultRecord) -> AuditEvent:
        return self.record_event(
            timestamp=fault.timestamp,
            cycle=fault.cycle,
            service_id=fault.service_id,
            event_type="FAULT_INJECTION" if fault.fault_type != "SERVICE_RESTORATION" else "SERVICE_RESTORATION",
            injected_fault=fault.fault_type,
            switch_reason=fault.description,
        )

    def record_recommendation(self, result: RecommendationResult, only_if_significant: bool = False) -> Optional[AuditEvent]:
        if only_if_significant and result.decision_type == "RETAIN_CURRENT":
            return None
        prev_name = result.previous_service.name if result.previous_service else "None"
        new_name = result.selected_service.name if result.selected_service else "NONE"
        reasons = "; ".join(result.emergency_reasons) if result.emergency_reasons else ""
        if not reasons and result.rejected_candidates:
            reasons = "; ".join(
                f"{r.service.name}: {', '.join(r.sla_evaluation.violated_constraints)}"
                for r in result.rejected_candidates
            )
        switch_reason = result.explanation.summary if result.explanation else result.decision_type
        return self.record_event(
            timestamp=result.timestamp,
            cycle=result.cycle,
            service_id=(result.selected_service.service_id if result.selected_service else "NONE"),
            event_type="RECOMMENDATION",
            previous_active_service=prev_name,
            new_active_service=new_name,
            decision_type=result.decision_type,
            sla_violation_reasons=reasons,
            score_difference=result.score_difference,
            switch_reason=switch_reason,
        )

    def get_events(self) -> list[AuditEvent]:
        return list(self._events)

    def get_audit_dataframe(self) -> pd.DataFrame:
        columns = [
            "timestamp",
            "cycle",
            "service_id",
            "event_type",
            "previous_health_state",
            "new_health_state",
            "injected_fault",
            "previous_active_service",
            "new_active_service",
            "decision_type",
            "sla_violation_reasons",
            "score_difference",
            "switch_reason",
        ]
        rows = [ev.to_dict() for ev in reversed(self._events)]
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def get_candidate_ranking_dataframe(result: Optional[RecommendationResult]) -> pd.DataFrame:
        columns = [
            "Rank",
            "Service ID",
            "Name",
            "Category",
            "Active",
            "Operational",
            "Latency (ms)",
            "Cost",
            "Availability (%)",
            "Reliability (%)",
            "QoS Score",
            "SLA Eligible",
            "Rejection Reasons",
        ]
        if result is None:
            return pd.DataFrame(columns=columns)
        rows = []
        for rec in result.all_candidates:
            svc = rec.service
            rows.append(
                {
                    "Rank": rec.rank if rec.rank is not None else "-",
                    "Service ID": svc.service_id,
                    "Name": svc.name,
                    "Category": svc.category,
                    "Active": "YES" if rec.is_active else "No",
                    "Operational": "UP" if svc.operational_status else "DOWN",
                    "Latency (ms)": round(svc.latency, 2),
                    "Cost": round(svc.cost, 4),
                    "Availability (%)": round(svc.availability, 2),
                    "Reliability (%)": round(svc.reliability, 2),
                    "QoS Score": round(rec.qos_evaluation.score, 4),
                    "SLA Eligible": "YES" if rec.sla_evaluation.eligible else "NO",
                    "Rejection Reasons": "; ".join(rec.sla_evaluation.reasons) if rec.sla_evaluation.reasons else "",
                }
            )
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def get_health_distribution(statuses: dict[str, HealthStatus]) -> dict[str, int]:
        counts = {state: 0 for state in HEALTH_STATE_ORDER}
        for st in statuses.values():
            counts[st.state.value] += 1
        return counts

    def export_audit_csv(self) -> bytes:
        return self.get_audit_dataframe().to_csv(index=False).encode("utf-8")

    @staticmethod
    def export_ranking_csv(result: Optional[RecommendationResult]) -> bytes:
        return AnalyticsManager.get_candidate_ranking_dataframe(result).to_csv(index=False).encode("utf-8")

    def reset(self) -> None:
        self._events.clear()
        self._last_health_state_by_service.clear()
