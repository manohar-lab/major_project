"""Hysteresis and cooldown stability mechanism to prevent service flapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class HysteresisConfig:
    """Configuration for normal switching stability."""

    threshold: float = 0.05
    cooldown_cycles: int = 2
    enabled: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.threshold, bool) or not math.isfinite(float(self.threshold)):
            raise ValueError("Hysteresis threshold must be a finite number.")
        th = float(self.threshold)
        if th < 0.0 or th > 1.0:
            raise ValueError(f"Hysteresis threshold must be in [0.0, 1.0], got {th}.")
        if isinstance(self.cooldown_cycles, bool) or int(self.cooldown_cycles) != self.cooldown_cycles:
            raise ValueError("cooldown_cycles must be an integer.")
        cd = int(self.cooldown_cycles)
        if cd < 0:
            raise ValueError(f"cooldown_cycles must be >= 0, got {cd}.")
        object.__setattr__(self, "threshold", th)
        object.__setattr__(self, "cooldown_cycles", cd)
        object.__setattr__(self, "enabled", bool(self.enabled))


@dataclass
class HysteresisState:
    """Tracks cooldown state after switching events for a service category."""

    last_switch_cycle: Optional[int] = None

    def remaining_cooldown(self, current_cycle: int, cooldown_cycles: int) -> int:
        if self.last_switch_cycle is None or cooldown_cycles <= 0:
            return 0
        elapsed = max(0, int(current_cycle) - self.last_switch_cycle)
        return max(0, int(cooldown_cycles) - elapsed)

    def record_switch(self, current_cycle: int) -> None:
        self.last_switch_cycle = int(current_cycle)

    def reset(self) -> None:
        self.last_switch_cycle = None


@dataclass(frozen=True)
class HysteresisDecision:
    """Result of evaluating switching stability between active and candidate services."""

    should_switch: bool
    bypassed: bool
    bypass_reason: Optional[str]
    current_score: Optional[float]
    alternative_score: Optional[float]
    score_improvement: Optional[float]
    required_threshold: float
    threshold_satisfied: bool
    remaining_cooldown: int
    cooldown_satisfied: bool
    reason: str


def evaluate_hysteresis(
    *,
    current_score: Optional[float],
    alternative_score: Optional[float],
    config: HysteresisConfig,
    state: HysteresisState,
    current_cycle: int,
    is_emergency: bool = False,
    emergency_reason: Optional[str] = None,
) -> HysteresisDecision:
    """Determine whether switching to the best alternative should proceed.

    Emergency condition:
      Bypass both hysteresis threshold and cooldown immediately.
    Normal condition (active service operational and SLA-compliant):
      Switch only if score_improvement >= threshold AND remaining cooldown == 0.
      Equal scores never trigger automatic switching.
    """
    remaining = state.remaining_cooldown(current_cycle, config.cooldown_cycles)
    cooldown_ok = remaining == 0

    improvement: Optional[float] = None
    if current_score is not None and alternative_score is not None:
        improvement = float(alternative_score) - float(current_score)

    if is_emergency:
        bypass_msg = emergency_reason or "Active service became unavailable or violated a hard SLA."
        return HysteresisDecision(
            should_switch=True,
            bypassed=True,
            bypass_reason=bypass_msg,
            current_score=current_score,
            alternative_score=alternative_score,
            score_improvement=improvement,
            required_threshold=config.threshold if config.enabled else 0.0,
            threshold_satisfied=True,
            remaining_cooldown=remaining,
            cooldown_satisfied=True,
            reason=f"Hysteresis and cooldown BYPASSED due to emergency condition: {bypass_msg}",
        )

    if current_score is None or alternative_score is None or improvement is None:
        return HysteresisDecision(
            should_switch=False,
            bypassed=False,
            bypass_reason=None,
            current_score=current_score,
            alternative_score=alternative_score,
            score_improvement=improvement,
            required_threshold=config.threshold if config.enabled else 0.0,
            threshold_satisfied=False,
            remaining_cooldown=remaining,
            cooldown_satisfied=cooldown_ok,
            reason="Insufficient score information to justify switching.",
        )

    # Never switch when alternative is not strictly better
    if improvement <= 1e-12:
        return HysteresisDecision(
            should_switch=False,
            bypassed=False,
            bypass_reason=None,
            current_score=current_score,
            alternative_score=alternative_score,
            score_improvement=improvement,
            required_threshold=config.threshold if config.enabled else 0.0,
            threshold_satisfied=False,
            remaining_cooldown=remaining,
            cooldown_satisfied=cooldown_ok,
            reason=(
                "The current service remains optimal or equal in QoS score "
                f"(score improvement {improvement:+.3f}); retaining current service."
            ),
        )

    if not config.enabled:
        return HysteresisDecision(
            should_switch=True,
            bypassed=False,
            bypass_reason=None,
            current_score=current_score,
            alternative_score=alternative_score,
            score_improvement=improvement,
            required_threshold=0.0,
            threshold_satisfied=True,
            remaining_cooldown=0,
            cooldown_satisfied=True,
            reason=(
                f"Switching stability disabled; alternative offers +{improvement:.3f} QoS improvement."
            ),
        )

    threshold_ok = improvement >= config.threshold - 1e-12

    if threshold_ok and cooldown_ok:
        return HysteresisDecision(
            should_switch=True,
            bypassed=False,
            bypass_reason=None,
            current_score=current_score,
            alternative_score=alternative_score,
            score_improvement=improvement,
            required_threshold=config.threshold,
            threshold_satisfied=True,
            remaining_cooldown=0,
            cooldown_satisfied=True,
            reason=(
                f"Score improvement ({improvement:.3f}) meets or exceeds hysteresis threshold "
                f"({config.threshold:.3f}) and cooldown has elapsed."
            ),
        )

    reasons: list[str] = []
    if not threshold_ok:
        reasons.append(
            f"score improvement ({improvement:.3f}) is below required hysteresis threshold "
            f"({config.threshold:.3f})"
        )
    if not cooldown_ok:
        reasons.append(
            f"cooldown period still has {remaining} cycle(s) remaining"
        )

    return HysteresisDecision(
        should_switch=False,
        bypassed=False,
        bypass_reason=None,
        current_score=current_score,
        alternative_score=alternative_score,
        score_improvement=improvement,
        required_threshold=config.threshold,
        threshold_satisfied=threshold_ok,
        remaining_cooldown=remaining,
        cooldown_satisfied=cooldown_ok,
        reason=(
            "The alternative does not justify switching because "
            + " and ".join(reasons)
            + "."
        ),
    )
