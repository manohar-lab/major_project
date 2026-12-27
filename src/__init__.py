"""Core package for Dynamic Cloud Failure Detection and QoS-Aware Service Reselection.

NOTE: This package implements a deterministic, local, synthetic cloud simulation
prototype. It does not connect to or manage real cloud provider infrastructure.
"""

from src.service_registry import CloudService, BaselineBounds, ServiceRegistry
from src.qos_evaluator import QoSWeights, MetricEvaluation, QoSEvaluationResult, QoSEvaluator
from src.sla_config import SLAConfig, SLAEvaluation, evaluate_sla
from src.hysteresis_config import HysteresisConfig, HysteresisState, HysteresisDecision, evaluate_hysteresis
from src.monitoring_config import HealthState, MonitoringConfig
from src.monitoring_engine import HealthStatus, HealthTransitionEvent, MonitoringCycleResult, MonitoringEngine
from src.override_manager import OperatingMode, OverrideState, OverrideValidationResult, OverrideManager
from src.failure_simulator import FaultRecord, FailureSimulator
from src.explainability import DecisionExplanation, build_explanation
from src.recommendation_engine import DecisionType, CandidateRecord, RecommendationResult, RecommendationEngine
from src.analytics import AuditEvent, AnalyticsManager

__all__ = [
    "CloudService",
    "BaselineBounds",
    "ServiceRegistry",
    "QoSWeights",
    "MetricEvaluation",
    "QoSEvaluationResult",
    "QoSEvaluator",
    "SLAConfig",
    "SLAEvaluation",
    "evaluate_sla",
    "HysteresisConfig",
    "HysteresisState",
    "HysteresisDecision",
    "evaluate_hysteresis",
    "HealthState",
    "MonitoringConfig",
    "HealthStatus",
    "HealthTransitionEvent",
    "MonitoringCycleResult",
    "MonitoringEngine",
    "OperatingMode",
    "OverrideState",
    "OverrideValidationResult",
    "OverrideManager",
    "FaultRecord",
    "FailureSimulator",
    "DecisionExplanation",
    "build_explanation",
    "DecisionType",
    "CandidateRecord",
    "RecommendationResult",
    "RecommendationEngine",
    "AuditEvent",
    "AnalyticsManager",
]
