"""Manual override manager supporting validated selection and emergency revocation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from src.service_registry import ServiceRegistry, SUPPORTED_CATEGORIES
from src.sla_config import SLAConfig, SLAEvaluation, evaluate_sla


class OperatingMode:
    """Supported operating modes for service selection."""

    AUTOMATIC = "AUTOMATIC"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True)
class OverrideState:
    """Per-category operating mode and manual override state."""

    category: str
    mode: str = OperatingMode.AUTOMATIC
    service_id: Optional[str] = None
    activated_at: Optional[str] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class OverrideValidationResult:
    """Outcome of validating, applying, or revoking a manual service override."""

    accepted: bool
    service_id: str
    service_name: Optional[str]
    category: str
    mode: str
    decision_type: str
    reason: str
    sla_evaluation: Optional[SLAEvaluation] = None
    revoked: bool = False


class OverrideManager:
    """Manages manual overrides independently for Compute and Storage categories."""

    def __init__(self) -> None:
        self._states: dict[str, OverrideState] = {
            cat: OverrideState(category=cat) for cat in SUPPORTED_CATEGORIES
        }

    def get_state(self, category: str) -> OverrideState:
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        return self._states[category]

    def get_mode(self, category: str) -> str:
        return self.get_state(category).mode

    def get_manual_service_id(self, category: str) -> Optional[str]:
        state = self.get_state(category)
        if state.mode == OperatingMode.MANUAL_OVERRIDE:
            return state.service_id
        return None

    def validate_candidate(
        self,
        registry: ServiceRegistry,
        service_id: str,
        category: str,
        sla_config: SLAConfig,
    ) -> OverrideValidationResult:
        """Validate a candidate for manual override without modifying state."""
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        if not registry.has_service(service_id):
            return OverrideValidationResult(
                accepted=False,
                service_id=service_id,
                service_name=None,
                category=category,
                mode=self.get_mode(category),
                decision_type="MANUAL_OVERRIDE_REJECTED",
                reason=f"Service '{service_id}' does not exist in the registry.",
                sla_evaluation=None,
            )

        svc = registry.get_service(service_id)
        sla_eval = evaluate_sla(svc, sla_config, expected_category=category)
        if not sla_eval.eligible:
            reason_text = "; ".join(sla_eval.reasons)
            return OverrideValidationResult(
                accepted=False,
                service_id=svc.service_id,
                service_name=svc.name,
                category=category,
                mode=self.get_mode(category),
                decision_type="MANUAL_OVERRIDE_REJECTED",
                reason=f"Manual selection of {svc.name} ({svc.service_id}) rejected: {reason_text}",
                sla_evaluation=sla_eval,
            )

        return OverrideValidationResult(
            accepted=True,
            service_id=svc.service_id,
            service_name=svc.name,
            category=category,
            mode=OperatingMode.MANUAL_OVERRIDE,
            decision_type="MANUAL_SELECTION",
            reason=(
                f"Manual override accepted: {svc.name} ({svc.service_id}) belongs to "
                f"{category}, is operational, and satisfies all mandatory SLA constraints."
            ),
            sla_evaluation=sla_eval,
        )

    def validate_and_apply(
        self,
        registry: ServiceRegistry,
        service_id: str,
        category: str,
        sla_config: SLAConfig,
    ) -> OverrideValidationResult:
        """Validate and, if safe, enter MANUAL_OVERRIDE mode for the category."""
        result = self.validate_candidate(registry, service_id, category, sla_config)
        if result.accepted:
            self._states[category] = OverrideState(
                category=category,
                mode=OperatingMode.MANUAL_OVERRIDE,
                service_id=result.service_id,
                activated_at=_utc_timestamp(),
                reason=result.reason,
            )
        return result

    def check_and_revoke_if_unsafe(
        self,
        registry: ServiceRegistry,
        category: str,
        sla_config: SLAConfig,
    ) -> Optional[OverrideValidationResult]:
        """Automatically revoke manual override if the selected service becomes unsafe."""
        state = self.get_state(category)
        if state.mode != OperatingMode.MANUAL_OVERRIDE or state.service_id is None:
            return None

        check = self.validate_candidate(registry, state.service_id, category, sla_config)
        if check.accepted:
            return None

        # Revoke immediately and return to AUTOMATIC mode.
        revocation_reason = (
            f"Manual override on {check.service_name or state.service_id} ({state.service_id}) "
            f"was automatically revoked because it is no longer safe: "
            + ("; ".join(check.sla_evaluation.reasons) if check.sla_evaluation else check.reason)
        )
        self._states[category] = OverrideState(
            category=category,
            mode=OperatingMode.AUTOMATIC,
            service_id=None,
            activated_at=None,
            reason=revocation_reason,
        )
        return OverrideValidationResult(
            accepted=False,
            service_id=state.service_id,
            service_name=check.service_name,
            category=category,
            mode=OperatingMode.AUTOMATIC,
            decision_type="MANUAL_OVERRIDE_REVOKED",
            reason=revocation_reason,
            sla_evaluation=check.sla_evaluation,
            revoked=True,
        )

    def return_to_automatic(self, category: str) -> OverrideState:
        """Exit manual override mode for the specified category."""
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        self._states[category] = OverrideState(
            category=category,
            mode=OperatingMode.AUTOMATIC,
            service_id=None,
            activated_at=None,
            reason="Returned to AUTOMATIC mode by operator.",
        )
        return self._states[category]

    def reset(self) -> None:
        """Reset override state for all categories to AUTOMATIC."""
        self._states = {
            cat: OverrideState(category=cat) for cat in SUPPORTED_CATEGORIES
        }
