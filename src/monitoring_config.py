"""Configuration and health-state constants for periodic service monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class HealthState(str, Enum):
    """Four health classification states defined in the system design."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    DOWN = "DOWN"


HEALTH_STATE_ORDER: tuple[str, ...] = (
    HealthState.HEALTHY.value,
    HealthState.DEGRADED.value,
    HealthState.CRITICAL.value,
    HealthState.DOWN.value,
)


@dataclass(frozen=True)
class MonitoringConfig:
    """Configurable monitoring parameters and degradation warning tolerances."""

    enabled: bool = True
    interval_seconds: float = 3.0
    degraded_latency_multiplier: float = 1.2
    degraded_availability_margin: float = 0.2
    degraded_reliability_margin: float = 0.2
    history_retention: int = 200

    def __post_init__(self) -> None:
        if isinstance(self.interval_seconds, bool) or not math.isfinite(float(self.interval_seconds)):
            raise ValueError("interval_seconds must be a finite number.")
        interval = float(self.interval_seconds)
        if interval <= 0.0:
            raise ValueError(f"interval_seconds must be > 0, got {interval}.")

        if not math.isfinite(float(self.degraded_latency_multiplier)) or float(self.degraded_latency_multiplier) <= 1.0:
            raise ValueError("degraded_latency_multiplier must be finite and > 1.0.")

        avail_margin = float(self.degraded_availability_margin)
        rel_margin = float(self.degraded_reliability_margin)
        if not math.isfinite(avail_margin) or avail_margin < 0.0:
            raise ValueError("degraded_availability_margin must be finite and >= 0.0.")
        if not math.isfinite(rel_margin) or rel_margin < 0.0:
            raise ValueError("degraded_reliability_margin must be finite and >= 0.0.")

        if isinstance(self.history_retention, bool) or int(self.history_retention) < 1:
            raise ValueError("history_retention must be an integer >= 1.")

        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "interval_seconds", interval)
        object.__setattr__(self, "degraded_latency_multiplier", float(self.degraded_latency_multiplier))
        object.__setattr__(self, "degraded_availability_margin", avail_margin)
        object.__setattr__(self, "degraded_reliability_margin", rel_margin)
        object.__setattr__(self, "history_retention", int(self.history_retention))
