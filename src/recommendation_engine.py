"""Main recommendation and QoS-aware dynamic service reselection engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Optional

from src.explainability import DecisionExplanation, build_explanation
from src.hysteresis_config import (
    HysteresisConfig,
    HysteresisDecision,
    HysteresisState,
    evaluate_hysteresis,
)
from src.override_manager import OperatingMode, OverrideManager, OverrideValidationResult
from src.qos_evaluator import QoSEvaluationResult, QoSEvaluator, QoSWeights
from src.service_registry import CloudService, ServiceRegistry, SUPPORTED_CATEGORIES
from src.sla_config import SLAConfig, SLAEvaluation, evaluate_sla


class DecisionType:
    """Structured decision types produced by the recommendation engine."""

    INITIAL_SELECTION = "INITIAL_SELECTION"
    RETAIN_CURRENT = "RETAIN_CURRENT"
    NORMAL_RESELECTION = "NORMAL_RESELECTION"
    EMERGENCY_RESELECTION = "EMERGENCY_RESELECTION"
    MANUAL_SELECTION = "MANUAL_SELECTION"
    MANUAL_OVERRIDE_REJECTED = "MANUAL_OVERRIDE_REJECTED"
    MANUAL_OVERRIDE_REVOKED = "MANUAL_OVERRIDE_REVOKED"
    NO_ELIGIBLE_SERVICE = "NO_ELIGIBLE_SERVICE"


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True)
class CandidateRecord:
    """Combined SLA and QoS evaluation for one candidate service."""

    service: CloudService
    sla_evaluation: SLAEvaluation
    qos_evaluation: QoSEvaluationResult
    rank: Optional[int] = None  # 1-indexed among eligible services; None if rejected
    is_active: bool = False


@dataclass(frozen=True)
class RecommendationResult:
    """Complete structured output from a recommendation cycle."""

    category: str
    cycle: int
    timestamp: str
    operating_mode: str
    decision_type: str
    selected_service: Optional[CloudService]
    previous_service: Optional[CloudService]
    best_alternative: Optional[CloudService]
    current_score: Optional[float]
    best_alternative_score: Optional[float]
    score_difference: Optional[float]
    hysteresis_decision: Optional[HysteresisDecision]
    is_emergency: bool
    emergency_reasons: list[str]
    override_revoked: bool
    override_revocation_reason: Optional[str]
    eligible_candidates: list[CandidateRecord]
    rejected_candidates: list[CandidateRecord]
    all_candidates: list[CandidateRecord]
    sla_config: SLAConfig
    qos_weights: QoSWeights
    hysteresis_config: HysteresisConfig
    duration_ms: float
    explanation: Optional[DecisionExplanation] = field(default=None)


class RecommendationEngine:
    """Constraint-first, QoS-aware, hysteresis-stabilized recommendation engine.

    Maintains separate active selections, cooldown states, and switch counts
    for Compute and Storage categories.
    """

    def __init__(self, override_manager: Optional[OverrideManager] = None) -> None:
        self.qos_evaluator = QoSEvaluator()
        self.override_manager = override_manager if override_manager is not None else OverrideManager()
        self._active_service_ids: dict[str, Optional[str]] = {
            cat: None for cat in SUPPORTED_CATEGORIES
        }
        self._hysteresis_states: dict[str, HysteresisState] = {
            cat: HysteresisState() for cat in SUPPORTED_CATEGORIES
        }
        self._switch_counts: dict[str, int] = {cat: 0 for cat in SUPPORTED_CATEGORIES}
        self._total_switches: int = 0
        self._last_results: dict[str, Optional[RecommendationResult]] = {
            cat: None for cat in SUPPORTED_CATEGORIES
        }

    def get_active_service_id(self, category: str) -> Optional[str]:
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(f"Unsupported category '{category}'.")
        return self._active_service_ids[category]

    def get_hysteresis_state(self, category: str) -> HysteresisState:
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(f"Unsupported category '{category}'.")
        return self._hysteresis_states[category]

    def get_switch_count(self, category: Optional[str] = None) -> int:
        if category is None:
            return self._total_switches
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(f"Unsupported category '{category}'.")
        return self._switch_counts[category]

    def get_last_result(self, category: str) -> Optional[RecommendationResult]:
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(f"Unsupported category '{category}'.")
        return self._last_results[category]

    def _finalize(self, result: RecommendationResult) -> RecommendationResult:
        explanation = build_explanation(result)
        final_result = RecommendationResult(
            category=result.category,
            cycle=result.cycle,
            timestamp=result.timestamp,
            operating_mode=result.operating_mode,
            decision_type=result.decision_type,
            selected_service=result.selected_service,
            previous_service=result.previous_service,
            best_alternative=result.best_alternative,
            current_score=result.current_score,
            best_alternative_score=result.best_alternative_score,
            score_difference=result.score_difference,
            hysteresis_decision=result.hysteresis_decision,
            is_emergency=result.is_emergency,
            emergency_reasons=result.emergency_reasons,
            override_revoked=result.override_revoked,
            override_revocation_reason=result.override_revocation_reason,
            eligible_candidates=result.eligible_candidates,
            rejected_candidates=result.rejected_candidates,
            all_candidates=result.all_candidates,
            sla_config=result.sla_config,
            qos_weights=result.qos_weights,
            hysteresis_config=result.hysteresis_config,
            duration_ms=result.duration_ms,
            explanation=explanation,
        )
        self._last_results[result.category] = final_result
        return final_result

    def recommend(
        self,
        *,
        registry: ServiceRegistry,
        category: str,
        sla_config: Optional[SLAConfig] = None,
        qos_weights: Optional[QoSWeights] = None,
        hysteresis_config: Optional[HysteresisConfig] = None,
        cycle: int = 0,
    ) -> RecommendationResult:
        """Execute the full 14-step recommendation and reselection pipeline."""
        t0 = time.perf_counter()
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )

        sla = sla_config if sla_config is not None else SLAConfig()
        weights = qos_weights if qos_weights is not None else QoSWeights()
        hyst_cfg = hysteresis_config if hysteresis_config is not None else HysteresisConfig()
        ts = _utc_timestamp()

        # Steps 1-3: Retrieve services filtered by category
        services = registry.get_services_by_category(category)
        bounds = registry.get_baseline_bounds(category)

        prev_id = self._active_service_ids[category]
        prev_service = registry.get_service(prev_id) if (prev_id and registry.has_service(prev_id)) else None

        # Check manual override safety & revoke immediately if compromised
        revocation = self.override_manager.check_and_revoke_if_unsafe(registry, category, sla)
        override_revoked = revocation is not None
        override_revocation_reason = revocation.reason if revocation is not None else None
        operating_mode = self.override_manager.get_mode(category)

        # Steps 4-6: Evaluate SLA eligibility and QoS scores for every candidate
        eligible_raw: list[tuple[CloudService, SLAEvaluation, QoSEvaluationResult]] = []
        rejected_raw: list[tuple[CloudService, SLAEvaluation, QoSEvaluationResult]] = []
        eval_by_id: dict[str, tuple[CloudService, SLAEvaluation, QoSEvaluationResult]] = {}

        for svc in services:
            sla_eval = evaluate_sla(svc, sla, expected_category=category)
            qos_eval = self.qos_evaluator.evaluate_service(svc, bounds, weights)
            eval_by_id[svc.service_id] = (svc, sla_eval, qos_eval)
            if sla_eval.eligible:
                eligible_raw.append((svc, sla_eval, qos_eval))
            else:
                rejected_raw.append((svc, sla_eval, qos_eval))

        # Step 7: Deterministic ranking: highest QoS score first, then service_id ascending
        eligible_raw.sort(key=lambda item: (-round(item[2].score, 12), item[0].service_id))
        rejected_raw.sort(key=lambda item: (-round(item[2].score, 12), item[0].service_id))

        # Identify emergency conditions on the previous active service
        is_emergency = False
        emergency_reasons: list[str] = []
        if override_revoked and override_revocation_reason:
            is_emergency = True
            emergency_reasons.append(override_revocation_reason)
        if prev_id is not None:
            if prev_id not in eval_by_id:
                is_emergency = True
                emergency_reasons.append(f"Previously active service '{prev_id}' is missing from {category}.")
            else:
                p_svc, p_sla, _ = eval_by_id[prev_id]
                if not p_sla.eligible:
                    is_emergency = True
                    for r in p_sla.reasons:
                        msg = f"{p_svc.name}: {r}"
                        if msg not in emergency_reasons:
                            emergency_reasons.append(msg)

        # Handle NO_ELIGIBLE_SERVICE explicitly
        if not eligible_raw:
            self._active_service_ids[category] = None
            duration_ms = (time.perf_counter() - t0) * 1000.0
            rejected_records = [
                CandidateRecord(svc, sla_e, qos_e, rank=None, is_active=False)
                for svc, sla_e, qos_e in rejected_raw
            ]
            return self._finalize(
                RecommendationResult(
                    category=category,
                    cycle=cycle,
                    timestamp=ts,
                    operating_mode=operating_mode,
                    decision_type=DecisionType.NO_ELIGIBLE_SERVICE,
                    selected_service=None,
                    previous_service=prev_service,
                    best_alternative=None,
                    current_score=(eval_by_id[prev_id][2].score if prev_id in eval_by_id else None),
                    best_alternative_score=None,
                    score_difference=None,
                    hysteresis_decision=None,
                    is_emergency=True if prev_id is not None else False,
                    emergency_reasons=emergency_reasons or ["No eligible services satisfy mandatory SLA constraints."],
                    override_revoked=override_revoked,
                    override_revocation_reason=override_revocation_reason,
                    eligible_candidates=[],
                    rejected_candidates=rejected_records,
                    all_candidates=rejected_records,
                    sla_config=sla,
                    qos_weights=weights,
                    hysteresis_config=hyst_cfg,
                    duration_ms=duration_ms,
                )
            )

        best_svc, best_sla, best_qos = eligible_raw[0]
        hyst_state = self._hysteresis_states[category]
        hyst_decision: Optional[HysteresisDecision] = None
        selected_svc: CloudService
        current_score: Optional[float]
        best_alt_svc: Optional[CloudService] = None
        best_alt_score: Optional[float] = None
        score_diff: Optional[float] = None
        decision_type: str

        # Case A: Valid active MANUAL_OVERRIDE stays active unless revoked (already handled above)
        manual_id = self.override_manager.get_manual_service_id(category)
        if operating_mode == OperatingMode.MANUAL_OVERRIDE and manual_id in eval_by_id:
            m_svc, m_sla, m_qos = eval_by_id[manual_id]
            selected_svc = m_svc
            self._active_service_ids[category] = m_svc.service_id
            current_score = m_qos.score
            alt_candidates = [item for item in eligible_raw if item[0].service_id != m_svc.service_id]
            if alt_candidates:
                best_alt_svc = alt_candidates[0][0]
                best_alt_score = alt_candidates[0][2].score
                score_diff = best_alt_score - current_score
            decision_type = DecisionType.MANUAL_SELECTION if prev_id != m_svc.service_id else DecisionType.RETAIN_CURRENT
            is_emergency = False

        # Case B: No active service yet -> INITIAL_SELECTION
        elif prev_id is None:
            selected_svc = best_svc
            self._active_service_ids[category] = best_svc.service_id
            current_score = best_qos.score
            best_alt_svc = eligible_raw[1][0] if len(eligible_raw) > 1 else None
            best_alt_score = eligible_raw[1][2].score if len(eligible_raw) > 1 else None
            score_diff = (best_alt_score - current_score) if best_alt_score is not None else None
            decision_type = DecisionType.INITIAL_SELECTION
            is_emergency = False

        # Case C: Emergency failover (previous active is missing, DOWN, or violates hard SLA)
        elif is_emergency:
            selected_svc = best_svc
            prev_score = eval_by_id[prev_id][2].score if prev_id in eval_by_id else None
            best_alt_svc = best_svc
            best_alt_score = best_qos.score
            score_diff = (best_qos.score - prev_score) if prev_score is not None else None
            hyst_decision = evaluate_hysteresis(
                current_score=prev_score,
                alternative_score=best_qos.score,
                config=hyst_cfg,
                state=hyst_state,
                current_cycle=cycle,
                is_emergency=True,
                emergency_reason="; ".join(emergency_reasons),
            )
            self._active_service_ids[category] = best_svc.service_id
            hyst_state.record_switch(cycle)
            self._switch_counts[category] += 1
            self._total_switches += 1
            current_score = best_qos.score
            decision_type = DecisionType.EMERGENCY_RESELECTION

        # Case D: Normal operation — compare active eligible service against best alternative
        else:
            curr_svc, curr_sla, curr_qos = eval_by_id[prev_id]
            current_score = curr_qos.score

            # If active service is already rank #1, retain without switching (including ties!)
            if best_svc.service_id == curr_svc.service_id:
                other_eligible = [item for item in eligible_raw if item[0].service_id != curr_svc.service_id]
                if other_eligible:
                    best_alt_svc = other_eligible[0][0]
                    best_alt_score = other_eligible[0][2].score
                    score_diff = best_alt_score - current_score
                hyst_decision = evaluate_hysteresis(
                    current_score=current_score,
                    alternative_score=best_alt_score,
                    config=hyst_cfg,
                    state=hyst_state,
                    current_cycle=cycle,
                    is_emergency=False,
                )
                selected_svc = curr_svc
                decision_type = DecisionType.RETAIN_CURRENT
            else:
                best_alt_svc = best_svc
                best_alt_score = best_qos.score
                score_diff = best_alt_score - current_score
                hyst_decision = evaluate_hysteresis(
                    current_score=current_score,
                    alternative_score=best_alt_score,
                    config=hyst_cfg,
                    state=hyst_state,
                    current_cycle=cycle,
                    is_emergency=False,
                )
                if hyst_decision.should_switch:
                    selected_svc = best_svc
                    self._active_service_ids[category] = best_svc.service_id
                    hyst_state.record_switch(cycle)
                    self._switch_counts[category] += 1
                    self._total_switches += 1
                    decision_type = DecisionType.NORMAL_RESELECTION
                else:
                    selected_svc = curr_svc
                    decision_type = DecisionType.RETAIN_CURRENT

        # Construct candidate records with final active flag and ranks
        active_final_id = self._active_service_ids[category]
        eligible_records = [
            CandidateRecord(
                service=svc,
                sla_evaluation=sla_e,
                qos_evaluation=qos_e,
                rank=idx + 1,
                is_active=(svc.service_id == active_final_id),
            )
            for idx, (svc, sla_e, qos_e) in enumerate(eligible_raw)
        ]
        rejected_records = [
            CandidateRecord(
                service=svc,
                sla_evaluation=sla_e,
                qos_evaluation=qos_e,
                rank=None,
                is_active=False,
            )
            for svc, sla_e, qos_e in rejected_raw
        ]
        all_records = eligible_records + rejected_records
        duration_ms = (time.perf_counter() - t0) * 1000.0

        return self._finalize(
            RecommendationResult(
                category=category,
                cycle=cycle,
                timestamp=ts,
                operating_mode=operating_mode,
                decision_type=decision_type,
                selected_service=selected_svc,
                previous_service=prev_service,
                best_alternative=best_alt_svc,
                current_score=current_score,
                best_alternative_score=best_alt_score,
                score_difference=score_diff,
                hysteresis_decision=hyst_decision,
                is_emergency=is_emergency,
                emergency_reasons=emergency_reasons,
                override_revoked=override_revoked,
                override_revocation_reason=override_revocation_reason,
                eligible_candidates=eligible_records,
                rejected_candidates=rejected_records,
                all_candidates=all_records,
                sla_config=sla,
                qos_weights=weights,
                hysteresis_config=hyst_cfg,
                duration_ms=duration_ms,
            )
        )

    def apply_manual_override(
        self,
        *,
        registry: ServiceRegistry,
        service_id: str,
        category: str,
        sla_config: Optional[SLAConfig] = None,
        qos_weights: Optional[QoSWeights] = None,
        hysteresis_config: Optional[HysteresisConfig] = None,
        cycle: int = 0,
    ) -> tuple[OverrideValidationResult, RecommendationResult]:
        """Validate and attempt manual service selection, returning both validation and recommendation."""
        t0 = time.perf_counter()
        sla = sla_config if sla_config is not None else SLAConfig()
        weights = qos_weights if qos_weights is not None else QoSWeights()
        hyst_cfg = hysteresis_config if hysteresis_config is not None else HysteresisConfig()

        prev_id = self._active_service_ids[category]
        prev_service = registry.get_service(prev_id) if (prev_id and registry.has_service(prev_id)) else None

        validation = self.override_manager.validate_and_apply(registry, service_id, category, sla)
        if validation.accepted:
            self._active_service_ids[category] = service_id
            if prev_id is not None and prev_id != service_id:
                self._hysteresis_states[category].record_switch(cycle)
                self._switch_counts[category] += 1
                self._total_switches += 1
            rec = self.recommend(
                registry=registry,
                category=category,
                sla_config=sla,
                qos_weights=weights,
                hysteresis_config=hyst_cfg,
                cycle=cycle,
            )
            # Ensure decision_type reflects MANUAL_SELECTION clearly
            if rec.decision_type != DecisionType.MANUAL_SELECTION:
                rec = self._finalize(
                    RecommendationResult(
                        category=rec.category,
                        cycle=rec.cycle,
                        timestamp=rec.timestamp,
                        operating_mode=OperatingMode.MANUAL_OVERRIDE,
                        decision_type=DecisionType.MANUAL_SELECTION,
                        selected_service=rec.selected_service,
                        previous_service=prev_service,
                        best_alternative=rec.best_alternative,
                        current_score=rec.current_score,
                        best_alternative_score=rec.best_alternative_score,
                        score_difference=rec.score_difference,
                        hysteresis_decision=None,
                        is_emergency=False,
                        emergency_reasons=[],
                        override_revoked=False,
                        override_revocation_reason=None,
                        eligible_candidates=rec.eligible_candidates,
                        rejected_candidates=rec.rejected_candidates,
                        all_candidates=rec.all_candidates,
                        sla_config=sla,
                        qos_weights=weights,
                        hysteresis_config=hyst_cfg,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
            return validation, rec

        # Rejected manual override: keep current state and surface rejection reason.
        base_rec = self.recommend(
            registry=registry,
            category=category,
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst_cfg,
            cycle=cycle,
        )
        rejected_rec = self._finalize(
            RecommendationResult(
                category=base_rec.category,
                cycle=base_rec.cycle,
                timestamp=base_rec.timestamp,
                operating_mode=self.override_manager.get_mode(category),
                decision_type=DecisionType.MANUAL_OVERRIDE_REJECTED,
                selected_service=base_rec.selected_service,
                previous_service=prev_service,
                best_alternative=base_rec.best_alternative,
                current_score=base_rec.current_score,
                best_alternative_score=base_rec.best_alternative_score,
                score_difference=base_rec.score_difference,
                hysteresis_decision=base_rec.hysteresis_decision,
                is_emergency=False,
                emergency_reasons=[validation.reason],
                override_revoked=False,
                override_revocation_reason=None,
                eligible_candidates=base_rec.eligible_candidates,
                rejected_candidates=base_rec.rejected_candidates,
                all_candidates=base_rec.all_candidates,
                sla_config=sla,
                qos_weights=weights,
                hysteresis_config=hyst_cfg,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        )
        return validation, rejected_rec

    def return_to_automatic(self, category: str) -> None:
        self.override_manager.return_to_automatic(category)

    def reset(self) -> None:
        self.override_manager.reset()
        self._active_service_ids = {cat: None for cat in SUPPORTED_CATEGORIES}
        self._hysteresis_states = {cat: HysteresisState() for cat in SUPPORTED_CATEGORIES}
        self._switch_counts = {cat: 0 for cat in SUPPORTED_CATEGORIES}
        self._total_switches = 0
        self._last_results = {cat: None for cat in SUPPORTED_CATEGORIES}
