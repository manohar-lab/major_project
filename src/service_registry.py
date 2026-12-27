"""Service registry maintaining synthetic cloud services and immutable baselines.

All service entries are deterministic, illustrative synthetic data for local
simulation only. No live cloud provider telemetry is used.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, asdict
import math
from typing import Iterable, Optional

import pandas as pd


SUPPORTED_CATEGORIES: tuple[str, ...] = ("Compute", "Storage")
QOS_METRICS: tuple[str, ...] = ("latency", "cost", "availability", "reliability")


def _validate_finite_number(value: float, name: str, min_value: float = 0.0, max_value: Optional[float] = None) -> float:
    """Validate that a numeric value is finite and within expected bounds."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric value, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric value.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (not NaN or infinity).")
    if num < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {num}.")
    if max_value is not None and num > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {num}.")
    return num


@dataclass
class CloudService:
    """Represents a single synthetic cloud service candidate."""

    service_id: str
    name: str
    category: str
    latency: float
    cost: float
    availability: float
    reliability: float
    operational_status: bool = True

    def __post_init__(self) -> None:
        if not self.service_id or not str(self.service_id).strip():
            raise ValueError("service_id must be a non-empty string.")
        if not self.name or not str(self.name).strip():
            raise ValueError("name must be a non-empty string.")
        if self.category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{self.category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        self.service_id = str(self.service_id).strip()
        self.name = str(self.name).strip()
        self.latency = _validate_finite_number(self.latency, "latency", min_value=0.0)
        self.cost = _validate_finite_number(self.cost, "cost", min_value=0.0)
        self.availability = _validate_finite_number(self.availability, "availability", min_value=0.0, max_value=100.0)
        self.reliability = _validate_finite_number(self.reliability, "reliability", min_value=0.0, max_value=100.0)
        self.operational_status = bool(self.operational_status)

    def copy(self) -> CloudService:
        """Return an independent copy of this service without deepcopy overhead."""
        return CloudService(
            service_id=self.service_id,
            name=self.name,
            category=self.category,
            latency=self.latency,
            cost=self.cost,
            availability=self.availability,
            reliability=self.reliability,
            operational_status=self.operational_status,
        )

    def to_dict(self) -> dict:
        """Serialize service attributes to a dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BaselineBounds:
    """Immutable min/max baseline normalization bounds for a category and metric."""

    category: str
    metric: str
    min_value: float
    max_value: float

    @property
    def width(self) -> float:
        return self.max_value - self.min_value

    @property
    def is_zero_width(self) -> bool:
        return math.isclose(self.max_value, self.min_value, rel_tol=0.0, abs_tol=1e-12)


def build_default_services() -> list[CloudService]:
    """Create the deterministic synthetic cloud service catalog from the report.

    Compute services match Figures 5.1-5.6 & Section VIII of the attached report
    (SVC-C01 through SVC-C05). Storage services follow the same synthetic pattern.
    """
    return [
        # Compute category (latency in ms, cost in $/call, availability & reliability in %)
        CloudService(
            service_id="SVC-C01",
            name="NovaCompute Standard",
            category="Compute",
            latency=45.0,
            cost=0.040,
            availability=99.90,
            reliability=99.50,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-C02",
            name="AetherCompute HighPerf",
            category="Compute",
            latency=25.0,
            cost=0.085,
            availability=99.95,
            reliability=99.80,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-C03",
            name="EcoCompute Budget",
            category="Compute",
            latency=95.0,
            cost=0.018,
            availability=98.60,
            reliability=98.00,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-C04",
            name="TitanCompute Enterprise",
            category="Compute",
            latency=55.0,
            cost=0.055,
            availability=99.75,
            reliability=99.30,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-C05",
            name="ZenithCompute Flex",
            category="Compute",
            latency=70.0,
            cost=0.032,
            availability=99.40,
            reliability=99.00,
            operational_status=True,
        ),
        # Storage category (latency in ms, cost in $/GB-mo, availability & reliability in %)
        CloudService(
            service_id="SVC-S01",
            name="NovaStore Standard",
            category="Storage",
            latency=28.0,
            cost=0.035,
            availability=99.92,
            reliability=99.65,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-S02",
            name="AetherStore NVMe",
            category="Storage",
            latency=16.0,
            cost=0.072,
            availability=99.97,
            reliability=99.85,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-S03",
            name="EcoStore Archive",
            category="Storage",
            latency=82.0,
            cost=0.015,
            availability=98.80,
            reliability=98.40,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-S04",
            name="TitanStore Enterprise",
            category="Storage",
            latency=40.0,
            cost=0.048,
            availability=99.80,
            reliability=99.45,
            operational_status=True,
        ),
        CloudService(
            service_id="SVC-S05",
            name="ZenithStore Object",
            category="Storage",
            latency=58.0,
            cost=0.026,
            availability=99.50,
            reliability=99.15,
            operational_status=True,
        ),
    ]


class ServiceRegistry:
    """Manages synthetic cloud services with immutable baseline snapshots and bounds.

    Baseline normalization bounds are computed once at initialization separately
    for each category and each QoS metric, and are NEVER recalculated when faults
    are injected or runtime metrics change.
    """

    def __init__(self, services: Optional[Iterable[CloudService]] = None) -> None:
        initial_list = list(services) if services is not None else build_default_services()

        self._baseline_services: dict[str, CloudService] = {}
        self._services: dict[str, CloudService] = {}

        # Preserve deterministic ordering by service_id
        for svc in sorted(initial_list, key=lambda s: s.service_id):
            if svc.service_id in self._baseline_services:
                raise ValueError(f"Duplicate service_id detected: '{svc.service_id}'.")
            self._baseline_services[svc.service_id] = svc.copy()
            self._services[svc.service_id] = svc.copy()

        self._baseline_bounds: dict[str, dict[str, BaselineBounds]] = self._compute_baseline_bounds()

    def _compute_baseline_bounds(self) -> dict[str, dict[str, BaselineBounds]]:
        """Compute immutable min/max bounds per category and per QoS metric."""
        bounds: dict[str, dict[str, BaselineBounds]] = {}
        for category in SUPPORTED_CATEGORIES:
            cat_services = [
                svc for svc in self._baseline_services.values() if svc.category == category
            ]
            if not cat_services:
                continue
            bounds[category] = {}
            for metric in QOS_METRICS:
                values = [float(getattr(svc, metric)) for svc in cat_services]
                bounds[category][metric] = BaselineBounds(
                    category=category,
                    metric=metric,
                    min_value=min(values),
                    max_value=max(values),
                )
        return bounds

    def get_categories(self) -> list[str]:
        """Return categories present in the registry in deterministic order."""
        present = {svc.category for svc in self._services.values()}
        return [cat for cat in SUPPORTED_CATEGORIES if cat in present]

    def get_all_services(self) -> list[CloudService]:
        """Return independent copies of all runtime services ordered by service_id."""
        return [self._services[sid].copy() for sid in sorted(self._services.keys())]

    def get_service(self, service_id: str) -> CloudService:
        """Retrieve a runtime copy of a service by ID."""
        if service_id not in self._services:
            raise KeyError(f"Unknown service_id: '{service_id}'.")
        return self._services[service_id].copy()

    def has_service(self, service_id: str) -> bool:
        """Check whether a service ID exists in the registry."""
        return service_id in self._services

    def get_baseline_service(self, service_id: str) -> CloudService:
        """Retrieve an immutable baseline copy of a service by ID."""
        if service_id not in self._baseline_services:
            raise KeyError(f"Unknown service_id: '{service_id}'.")
        return self._baseline_services[service_id].copy()

    def get_baseline_services(self, category: Optional[str] = None) -> list[CloudService]:
        """Return immutable baseline copies, optionally filtered by category."""
        services = [
            self._baseline_services[sid].copy()
            for sid in sorted(self._baseline_services.keys())
        ]
        if category is not None:
            if category not in SUPPORTED_CATEGORIES:
                raise ValueError(
                    f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
                )
            services = [svc for svc in services if svc.category == category]
        return services

    def get_services_by_category(self, category: str) -> list[CloudService]:
        """Filter runtime services by category in deterministic service_id order."""
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        return [
            self._services[sid].copy()
            for sid in sorted(self._services.keys())
            if self._services[sid].category == category
        ]

    def get_baseline_bounds(self, category: str) -> dict[str, BaselineBounds]:
        """Return immutable baseline bounds dictionary for a category."""
        if category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        if category not in self._baseline_bounds:
            return {}
        return dict(self._baseline_bounds[category])

    def update_service_metrics(
        self,
        service_id: str,
        *,
        latency: Optional[float] = None,
        cost: Optional[float] = None,
        availability: Optional[float] = None,
        reliability: Optional[float] = None,
        operational_status: Optional[bool] = None,
    ) -> CloudService:
        """Modify runtime QoS attributes for a service without altering its baseline."""
        if service_id not in self._services:
            raise KeyError(f"Unknown service_id: '{service_id}'.")
        svc = self._services[service_id]
        if latency is not None:
            svc.latency = _validate_finite_number(latency, "latency", min_value=0.0)
        if cost is not None:
            svc.cost = _validate_finite_number(cost, "cost", min_value=0.0)
        if availability is not None:
            svc.availability = _validate_finite_number(availability, "availability", min_value=0.0, max_value=100.0)
        if reliability is not None:
            svc.reliability = _validate_finite_number(reliability, "reliability", min_value=0.0, max_value=100.0)
        if operational_status is not None:
            svc.operational_status = bool(operational_status)
        return svc.copy()

    def set_operational_status(self, service_id: str, operational: bool) -> CloudService:
        """Set operational status (UP=True / DOWN=False) for a service."""
        return self.update_service_metrics(service_id, operational_status=bool(operational))

    def restore_service(self, service_id: str) -> CloudService:
        """Restore a single service's runtime metrics and status to its baseline snapshot."""
        if service_id not in self._baseline_services:
            raise KeyError(f"Unknown service_id: '{service_id}'.")
        self._services[service_id] = self._baseline_services[service_id].copy()
        return self._services[service_id].copy()

    def reset_all(self) -> None:
        """Reset all services in the registry back to their immutable baseline snapshots."""
        self._services = {
            sid: svc.copy() for sid, svc in self._baseline_services.items()
        }

    def to_dataframe(self, category: Optional[str] = None, use_baseline: bool = False) -> pd.DataFrame:
        """Return registry records as a Pandas DataFrame."""
        if use_baseline:
            rows = [svc.to_dict() for svc in self.get_baseline_services(category=category)]
        elif category is not None:
            rows = [svc.to_dict() for svc in self.get_services_by_category(category)]
        else:
            rows = [svc.to_dict() for svc in self.get_all_services()]
        return pd.DataFrame(
            rows,
            columns=[
                "service_id",
                "name",
                "category",
                "latency",
                "cost",
                "availability",
                "reliability",
                "operational_status",
            ],
        )
