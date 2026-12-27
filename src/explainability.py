"""Explainability module generating dynamic human-readable and mathematical explanations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.recommendation_engine import RecommendationResult


@dataclass(frozen=True)
class DecisionExplanation:
    """Structured explanation generated strictly from a runtime recommendation result."""

    headline: str
    decision_type: str
    summary: str
    previous_service_name: str
    previous_service_id: str
    selected_service_name: str
    selected_service_id: str
    is_emergency: bool
    reasons: list[str]
    rejected_summary: list[str]
    mathematical_breakdown: str
    hysteresis_summary: str
    cooldown_summary: str
    plain_text: str


def build_explanation(result: RecommendationResult) -> DecisionExplanation:
    """Generate a transparent, viva-ready explanation from an actual recommendation result."""
    prev_name = result.previous_service.name if result.previous_service else "None"
    prev_id = result.previous_service.service_id if result.previous_service else "N/A"
    sel_name = result.selected_service.name if result.selected_service else "NONE"
    sel_id = result.selected_service.service_id if result.selected_service else "N/A"

    headline = result.decision_type.replace("_", " ")
    reasons: list[str] = []

    if result.override_revoked and result.override_revocation_reason:
        reasons.append(result.override_revocation_reason)

    if result.decision_type == "INITIAL_SELECTION":
        summary = (
            f"Initial selection chose {sel_name} ({sel_id}) as the highest-ranked "
            f"SLA-compliant candidate in the {result.category} category "
            f"(QoS Score: {result.current_score:.3f})."
            if result.current_score is not None
            else f"Initial selection chose {sel_name} ({sel_id})."
        )
        reasons.append(
            f"{sel_name} satisfied all mandatory SLA constraints and achieved the highest QoS utility score."
        )
    elif result.decision_type == "RETAIN_CURRENT":
        summary = (
            f"Retained active service {sel_name} ({sel_id})."
        )
        if result.hysteresis_decision is not None:
            reasons.append(result.hysteresis_decision.reason)
        else:
            reasons.append(f"{sel_name} remains the highest-ranked eligible candidate.")
    elif result.decision_type == "NORMAL_RESELECTION":
        summary = (
            f"Switched from {prev_name} ({prev_id}) to {sel_name} ({sel_id}) under normal QoS optimization."
        )
        if result.hysteresis_decision is not None:
            reasons.append(result.hysteresis_decision.reason)
    elif result.decision_type == "EMERGENCY_RESELECTION":
        summary = (
            f"Emergency failover switched active service from {prev_name} ({prev_id}) to {sel_name} ({sel_id})."
        )
        if result.emergency_reasons:
            reasons.extend(result.emergency_reasons)
        reasons.append(
            f"{sel_name} satisfied all mandatory SLA constraints and received the highest QoS score "
            f"among the remaining eligible candidates."
        )
        reasons.append(
            "Hysteresis and cooldown were bypassed because the active service became unsafe."
        )
    elif result.decision_type == "MANUAL_SELECTION":
        summary = (
            f"Manual override activated for {sel_name} ({sel_id}) in {result.category}."
        )
        reasons.append(
            f"{sel_name} passed category, operational status, and hard SLA validation."
        )
    elif result.decision_type == "MANUAL_OVERRIDE_REJECTED":
        summary = (
            f"Manual override request was rejected. Retained {sel_name} ({sel_id})."
        )
        if result.emergency_reasons:
            reasons.extend(result.emergency_reasons)
    elif result.decision_type == "MANUAL_OVERRIDE_REVOKED":
        summary = (
            f"Manual override on {prev_name} ({prev_id}) was revoked; switched to {sel_name} ({sel_id})."
        )
        if result.emergency_reasons:
            reasons.extend(result.emergency_reasons)
    elif result.decision_type == "NO_ELIGIBLE_SERVICE":
        summary = (
            f"NO ELIGIBLE SERVICE AVAILABLE in the {result.category} category. "
            "No unsafe service was selected."
        )
        reasons.append("Every candidate service is either operationally DOWN or violates at least one hard SLA constraint.")
    else:
        summary = f"Decision {result.decision_type} completed for {result.category}."

    # Rejected candidate summary
    rejected_summary: list[str] = []
    for rec in result.rejected_candidates:
        reason_str = "; ".join(rec.sla_evaluation.reasons) if rec.sla_evaluation.reasons else "Ineligible."
        rejected_summary.append(f"{rec.service.name} ({rec.service.service_id}): {reason_str}")

    # Hysteresis and cooldown summary
    if result.hysteresis_decision is not None:
        hd = result.hysteresis_decision
        if hd.bypassed:
            hysteresis_summary = f"BYPASSED (required threshold {hd.required_threshold:.3f} ignored due to emergency)."
            cooldown_summary = "BYPASSED (cooldown ignored due to emergency)."
        else:
            diff_str = f"{hd.score_improvement:+.3f}" if hd.score_improvement is not None else "N/A"
            thresh_status = "SATISFIED" if hd.threshold_satisfied else "NOT SATISFIED"
            hysteresis_summary = (
                f"Score improvement: {diff_str} | Required: {hd.required_threshold:.3f} | Status: {thresh_status}"
            )
            cd_status = "ELAPSED" if hd.cooldown_satisfied else f"ACTIVE ({hd.remaining_cooldown} cycle(s) remaining)"
            cooldown_summary = f"Cooldown: {cd_status}"
    else:
        hysteresis_summary = "Not applicable for this decision."
        cooldown_summary = "Not applicable for this decision."

    # Mathematical QoS breakdown for selected (or top-evaluated) service
    math_lines: list[str] = []
    target_record = None
    if result.selected_service is not None:
        for rec in result.all_candidates:
            if rec.service.service_id == result.selected_service.service_id:
                target_record = rec
                break
    elif result.all_candidates:
        target_record = result.all_candidates[0]

    if target_record is not None:
        q = target_record.qos_evaluation
        math_lines.append(f"Candidate: {q.service_name} ({q.service_id})")
        if q.used_equal_weight_fallback:
            math_lines.append("Note: All supplied weights were zero; equal weights (0.25 each) were applied.")
        for metric_name in ("latency", "cost", "availability", "reliability"):
            m = q.metrics[metric_name]
            unit = " ms" if metric_name == "latency" else ("%" if metric_name in ("availability", "reliability") else "")
            dir_label = "lower is better" if m.direction == "lower_is_better" else "higher is better"
            math_lines.append(
                f"  - {metric_name.capitalize():<12}: raw={m.raw_value:.3f}{unit}, "
                f"baseline=[{m.baseline_min:.3f}, {m.baseline_max:.3f}] ({dir_label}), "
                f"norm={m.normalized_value:.3f}, weight={m.weight:.3f}, "
                f"contribution={m.weighted_contribution:.3f}"
            )
        math_lines.append(f"  => {q.formula_display}")
    else:
        math_lines.append("No candidates available for mathematical breakdown.")

    mathematical_breakdown = "\n".join(math_lines)

    plain_lines = [
        headline,
        "",
        f"Previous service: {prev_name} ({prev_id})",
        f"New active service: {sel_name} ({sel_id})",
        "",
        "Reason:",
    ]
    for r in reasons:
        plain_lines.append(f"- {r}")
    plain_lines.append("")
    plain_lines.append(f"Hysteresis: {hysteresis_summary}")
    plain_lines.append(f"Cooldown: {cooldown_summary}")
    if rejected_summary:
        plain_lines.append("")
        plain_lines.append("Rejected candidates:")
        for rj in rejected_summary:
            plain_lines.append(f"- {rj}")

    return DecisionExplanation(
        headline=headline,
        decision_type=result.decision_type,
        summary=summary,
        previous_service_name=prev_name,
        previous_service_id=prev_id,
        selected_service_name=sel_name,
        selected_service_id=sel_id,
        is_emergency=result.is_emergency,
        reasons=reasons,
        rejected_summary=rejected_summary,
        mathematical_breakdown=mathematical_breakdown,
        hysteresis_summary=hysteresis_summary,
        cooldown_summary=cooldown_summary,
        plain_text="\n".join(plain_lines),
    )
