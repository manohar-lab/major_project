"""Streamlit Cloud Operations Dashboard:
Dynamic Cloud Failure Detection and QoS-Aware Service Reselection.

NOTE: Local deterministic synthetic simulation prototype only.
Does NOT connect to real AWS, Azure, Google Cloud, or live provider APIs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_research_experiments import (
    EXPERIMENTS_DIR,
    REPORT_REFERENCE_BASELINE,
    REPORT_REFERENCE_NOTES,
    run_baseline_comparison,
    run_hysteresis_flapping_experiment,
    run_latency_degradation_experiment,
    run_scalability_experiment,
    run_all_experiments,
)
from src.analytics import AnalyticsManager
from src.failure_simulator import FailureSimulator, FaultRecord
from src.hysteresis_config import HysteresisConfig
from src.monitoring_config import HealthState, HEALTH_STATE_ORDER, MonitoringConfig
from src.monitoring_engine import MonitoringEngine
from src.override_manager import OperatingMode, OverrideManager, OverrideValidationResult
from src.qos_evaluator import QoSWeights
from src.recommendation_engine import DecisionType, RecommendationEngine, RecommendationResult
from src.service_registry import ServiceRegistry, SUPPORTED_CATEGORIES
from src.sla_config import SLAConfig, evaluate_sla


# ---------------------------------------------------------------------------
# Page Config & Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Dynamic Cloud Failure Detection & QoS Reselection",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

HEALTH_COLORS = {
    "HEALTHY": "#22C55E",
    "DEGRADED": "#F59E0B",
    "CRITICAL": "#EF4444",
    "DOWN": "#DC2626",
}

STRATEGY_COLORS = {
    "Static Selection": "#94A3B8",
    "QoS-Only Selection": "#F59E0B",
    "SLA-Aware without Hysteresis": "#60A5FA",
    "Proposed Unified Approach": "#22C55E",
}

CUSTOM_CSS = """
<style>
    /* Base dark navy cloud control center palette */
    .stApp {
        background-color: #0B1220;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E2A45;
    }
    h1, h2, h3, h4 {
        color: #F8FAFC !important;
        letter-spacing: -0.01em;
    }
    .sim-banner {
        background: linear-gradient(135deg, #111A2E 0%, #16233D 100%);
        border: 1px solid #263656;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .sim-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.25;
    }
    .sim-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin: 0.35rem 0 0.7rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-right: 0.4rem;
    }
    .badge-sim { background: rgba(59, 130, 246, 0.18); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.45); }
    .badge-healthy { background: rgba(34, 197, 94, 0.18); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.45); }
    .badge-degraded { background: rgba(245, 158, 11, 0.18); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.45); }
    .badge-critical { background: rgba(239, 68, 68, 0.20); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.55); }
    .badge-down { background: rgba(185, 28, 28, 0.28); color: #FECACA; border: 1px solid rgba(239, 68, 68, 0.70); }
    .badge-active { background: rgba(59, 130, 246, 0.24); color: #BFDBFE; border: 1px solid #3B82F6; }
    .badge-standby { background: rgba(148, 163, 184, 0.14); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.35); }
    .badge-manual { background: rgba(245, 158, 11, 0.22); color: #FDE68A; border: 1px solid #F59E0B; }

    .kpi-card {
        background: #111A2E;
        border: 1px solid #1E2A45;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }
    .service-card {
        background: #111A2E;
        border: 1px solid #1E2A45;
        border-radius: 10px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.8rem;
    }
    .service-card-active {
        border: 1.5px solid #3B82F6;
        background: linear-gradient(180deg, #13203B 0%, #111A2E 100%);
    }
    .service-card-down {
        border: 1.5px solid #EF4444;
        background: linear-gradient(180deg, #27131A 0%, #111A2E 100%);
    }
    .service-card-degraded {
        border: 1.5px solid #F59E0B;
    }
    .decision-box {
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.7rem 0;
        border: 1px solid #1E2A45;
        background: #111A2E;
    }
    .decision-emergency {
        border: 1.5px solid #EF4444;
        background: rgba(127, 29, 29, 0.25);
    }
    .decision-normal {
        border: 1.5px solid #3B82F6;
        background: rgba(30, 58, 138, 0.25);
    }
    .decision-retain {
        border: 1.5px solid #22C55E;
        background: rgba(20, 83, 45, 0.22);
    }
    .decision-warn {
        border: 1.5px solid #F59E0B;
        background: rgba(120, 53, 15, 0.24);
    }
    .pipeline-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.4rem;
        margin: 0.6rem 0 0.9rem 0;
    }
    .pipe-step {
        background: #111A2E;
        border: 1px solid #263656;
        border-radius: 8px;
        padding: 0.45rem 0.75rem;
        font-size: 0.80rem;
        font-weight: 600;
        color: #CBD5E1;
    }
    .pipe-step-active {
        background: rgba(59, 130, 246, 0.22);
        border-color: #3B82F6;
        color: #FFFFFF;
    }
    .pipe-step-alert {
        background: rgba(239, 68, 68, 0.25);
        border-color: #EF4444;
        color: #FECACA;
    }
    .pipe-arrow {
        color: #64748B;
        font-size: 0.95rem;
        font-weight: 700;
    }
    .timeline-item {
        border-left: 3px solid #3B82F6;
        padding: 0.35rem 0.85rem;
        margin-bottom: 0.5rem;
        background: #111A2E;
        border-radius: 0 8px 8px 0;
        font-size: 0.86rem;
    }
    .timeline-item-alert {
        border-left-color: #EF4444;
    }
    .timeline-item-ok {
        border-left-color: #22C55E;
    }
    .timeline-item-warn {
        border-left-color: #F59E0B;
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly Layout Helper
# ---------------------------------------------------------------------------
def _style_plotly(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F8FAFC")),
        height=height,
        paper_bgcolor="#111A2E",
        plot_bgcolor="#0E1626",
        font=dict(color="#CBD5E1", size=12),
        margin=dict(l=40, r=24, t=44 if title else 24, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1")),
    )
    fig.update_xaxes(gridcolor="#1E2A45", zerolinecolor="#1E2A45")
    fig.update_yaxes(gridcolor="#1E2A45", zerolinecolor="#1E2A45")
    return fig


def _health_badge(state: str) -> str:
    cls_map = {
        "HEALTHY": "badge-healthy",
        "DEGRADED": "badge-degraded",
        "CRITICAL": "badge-critical",
        "DOWN": "badge-down",
    }
    return f'<span class="badge {cls_map.get(state, "badge-standby")}">{state}</span>'


def _kpi_card(label: str, value: str, sub: str = "", value_color: str = "#F8FAFC") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{value_color};">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Session State & Core Pipeline Helpers
# ---------------------------------------------------------------------------
def _default_config_values() -> dict:
    return {
        "category": "Compute",
        "max_latency": 100.0,
        "min_availability": 99.0,
        "min_reliability": 99.0,
        "w_latency": 0.35,
        "w_cost": 0.20,
        "w_availability": 0.30,
        "w_reliability": 0.15,
        "hyst_enabled": True,
        "hyst_threshold": 0.05,
        "cooldown_cycles": 2,
        "monitor_enabled": True,
        "monitor_interval": 3.0,
        "history_retention": 200,
    }


def _init_session_state() -> None:
    if "initialized" in st.session_state:
        return

    st.session_state.registry = ServiceRegistry()
    st.session_state.override_manager = OverrideManager()
    st.session_state.recommendation_engine = RecommendationEngine(st.session_state.override_manager)
    st.session_state.monitoring_engine = MonitoringEngine(MonitoringConfig())
    st.session_state.failure_simulator = FailureSimulator()
    st.session_state.analytics = AnalyticsManager()

    defaults = _default_config_values()
    for key, val in defaults.items():
        st.session_state[key] = val

    st.session_state.monitoring_running = False
    st.session_state.last_fault_record = None
    st.session_state.last_override_result = None
    st.session_state.last_demo_banner = None
    st.session_state.experiment_results = {}
    st.session_state.initialized = True

    # Run initial baseline monitoring and selection for BOTH categories so both are ready immediately.
    _bootstrap_simulation()


def _get_sla_config() -> SLAConfig:
    return SLAConfig(
        max_latency=float(st.session_state.max_latency),
        min_availability=float(st.session_state.min_availability),
        min_reliability=float(st.session_state.min_reliability),
    )


def _get_qos_weights() -> QoSWeights:
    return QoSWeights(
        latency=float(st.session_state.w_latency),
        cost=float(st.session_state.w_cost),
        availability=float(st.session_state.w_availability),
        reliability=float(st.session_state.w_reliability),
    )


def _get_hysteresis_config() -> HysteresisConfig:
    return HysteresisConfig(
        threshold=float(st.session_state.hyst_threshold),
        cooldown_cycles=int(st.session_state.cooldown_cycles),
        enabled=bool(st.session_state.hyst_enabled),
    )


def _get_monitoring_config() -> MonitoringConfig:
    return MonitoringConfig(
        enabled=bool(st.session_state.monitor_enabled),
        interval_seconds=float(st.session_state.monitor_interval),
        history_retention=int(st.session_state.history_retention),
    )


def _bootstrap_simulation() -> None:
    sla = _get_sla_config()
    weights = _get_qos_weights()
    hyst = _get_hysteresis_config()
    mon_cfg = _get_monitoring_config()

    mon_res = st.session_state.monitoring_engine.run_cycle(st.session_state.registry, sla, mon_cfg)
    for cat in SUPPORTED_CATEGORIES:
        rec = st.session_state.recommendation_engine.recommend(
            registry=st.session_state.registry,
            category=cat,
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst,
            cycle=mon_res.cycle,
        )
        st.session_state.analytics.record_recommendation(rec)


def _run_monitoring_and_recommend(
    category: Optional[str] = None,
    record_all_recs: bool = False,
    recommend_all_categories: bool = True,
) -> tuple[object, dict[str, RecommendationResult]]:
    """Run one monitoring cycle and re-run recommendation pipeline."""
    sla = _get_sla_config()
    weights = _get_qos_weights()
    hyst = _get_hysteresis_config()
    mon_cfg = _get_monitoring_config()

    mon_res = st.session_state.monitoring_engine.run_cycle(st.session_state.registry, sla, mon_cfg)
    st.session_state.analytics.record_monitoring_transitions(mon_res.transitions)

    cats = SUPPORTED_CATEGORIES if recommend_all_categories else (category or st.session_state.category,)
    recs: dict[str, RecommendationResult] = {}
    for cat in cats:
        rec = st.session_state.recommendation_engine.recommend(
            registry=st.session_state.registry,
            category=cat,
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst,
            cycle=mon_res.cycle,
        )
        recs[cat] = rec
        st.session_state.analytics.record_recommendation(
            rec,
            only_if_significant=(not record_all_recs),
        )
    return mon_res, recs


def _global_reset(reset_configs: bool = False) -> None:
    """Cleanly reset every simulation component without leaving stale state."""
    st.session_state.failure_simulator.reset_all(
        registry=st.session_state.registry,
        monitoring_engine=st.session_state.monitoring_engine,
        recommendation_engine=st.session_state.recommendation_engine,
        override_manager=st.session_state.override_manager,
        analytics=st.session_state.analytics,
    )
    st.session_state.monitoring_running = False
    st.session_state.last_fault_record = None
    st.session_state.last_override_result = None
    st.session_state.last_demo_banner = None
    if reset_configs:
        for k, v in _default_config_values().items():
            st.session_state[k] = v
    _bootstrap_simulation()


def _reset_and_bootstrap_callback() -> None:
    _global_reset(reset_configs=True)


def _execute_demo_scenario(demo_id: int) -> None:
    """Execute one of the 6 real, reproducible live demonstration presets."""
    _global_reset(reset_configs=True)
    cat = "Compute"
    st.session_state.category = cat
    reg: ServiceRegistry = st.session_state.registry
    sim: FailureSimulator = st.session_state.failure_simulator
    analytics: AnalyticsManager = st.session_state.analytics
    rec_engine: RecommendationEngine = st.session_state.recommendation_engine

    if demo_id == 1:
        st.session_state.last_demo_banner = (
            "Demo 1 — Normal Operation: Clean baseline loaded. NovaCompute Standard (SVC-C01) selected as highest-ranked SLA-compliant service."
        )
    elif demo_id == 2:
        active_id = rec_engine.get_active_service_id(cat) or "SVC-C01"
        fault = sim.inject_latency_spike(reg, active_id, 145.0, cycle=st.session_state.monitoring_engine.cycle_count + 1)
        analytics.record_fault(fault)
        st.session_state.last_fault_record = fault
        _, recs = _run_monitoring_and_recommend(category=cat, record_all_recs=True)
        sel = recs[cat].selected_service.name if recs[cat].selected_service else "NONE"
        st.session_state.last_demo_banner = (
            f"Demo 2 — Latency Degradation: Injected 145 ms latency into {fault.service_name}. "
            f"Decision: {recs[cat].decision_type} -> Active: {sel}."
        )
    elif demo_id == 3:
        active_id = rec_engine.get_active_service_id(cat) or "SVC-C01"
        fault = sim.inject_outage(reg, active_id, cycle=st.session_state.monitoring_engine.cycle_count + 1)
        analytics.record_fault(fault)
        st.session_state.last_fault_record = fault
        _, recs = _run_monitoring_and_recommend(category=cat, record_all_recs=True)
        sel = recs[cat].selected_service.name if recs[cat].selected_service else "NONE"
        st.session_state.last_demo_banner = (
            f"Demo 3 — Complete Cloud Failure: Outage injected on {fault.service_name} (DOWN). "
            f"Emergency failover bypassed hysteresis & cooldown -> Active: {sel}."
        )
    elif demo_id == 4:
        # Adjust SVC-C02 slightly so its QoS score beats SVC-C01 by < 0.05 threshold
        reg.update_service_metrics("SVC-C01", latency=49.0, availability=99.85, reliability=99.45)
        reg.update_service_metrics("SVC-C02", latency=25.0, cost=0.070, availability=99.95, reliability=99.80)
        _, recs = _run_monitoring_and_recommend(category=cat, record_all_recs=True)
        r = recs[cat]
        diff_txt = f"{r.score_difference:+.3f}" if r.score_difference is not None else "N/A"
        st.session_state.last_demo_banner = (
            f"Demo 4 — Hysteresis Protection: Best alternative ({r.best_alternative.name if r.best_alternative else 'N/A'}) "
            f"only improves QoS by {diff_txt} (< 0.050 threshold). Decision: {r.decision_type} (retained {r.selected_service.name if r.selected_service else 'NONE'})."
        )
    elif demo_id == 5:
        # Manually select SVC-C02, then inject outage on SVC-C02 to trigger automatic override revocation!
        sla = _get_sla_config()
        weights = _get_qos_weights()
        hyst = _get_hysteresis_config()
        val, manual_rec = rec_engine.apply_manual_override(
            registry=reg,
            service_id="SVC-C02",
            category=cat,
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst,
            cycle=st.session_state.monitoring_engine.cycle_count,
        )
        analytics.record_recommendation(manual_rec)
        fault = sim.inject_outage(reg, "SVC-C02", cycle=st.session_state.monitoring_engine.cycle_count + 1)
        analytics.record_fault(fault)
        st.session_state.last_fault_record = fault
        _, recs = _run_monitoring_and_recommend(category=cat, record_all_recs=True)
        r = recs[cat]
        st.session_state.last_demo_banner = (
            f"Demo 5 — Manual Override Safety: AetherCompute HighPerf (SVC-C02) was manually selected, then hit by an outage. "
            f"Override automatically REVOKED -> Emergency failover selected {r.selected_service.name if r.selected_service else 'NONE'}."
        )
    elif demo_id == 6:
        # Make every Compute service SLA-ineligible / DOWN
        reg.update_service_metrics("SVC-C01", latency=190.0)
        reg.update_service_metrics("SVC-C02", availability=97.0)
        reg.update_service_metrics("SVC-C03", reliability=96.5)
        reg.update_service_metrics("SVC-C04", latency=165.0)
        fault = sim.inject_outage(reg, "SVC-C05", cycle=st.session_state.monitoring_engine.cycle_count + 1)
        analytics.record_fault(fault)
        st.session_state.last_fault_record = fault
        _, recs = _run_monitoring_and_recommend(category=cat, record_all_recs=True)
        st.session_state.last_demo_banner = (
            f"Demo 6 — No Eligible Service: All Compute candidates violate hard SLA constraints or are DOWN. "
            f"Decision: {recs[cat].decision_type} (no unsafe service selected)."
        )


def _get_live_recommendation(category: str) -> RecommendationResult:
    """Return latest recommendation result for category without causing unintended side effects."""
    last = st.session_state.recommendation_engine.get_last_result(category)
    if last is None:
        last = st.session_state.recommendation_engine.recommend(
            registry=st.session_state.registry,
            category=category,
            sla_config=_get_sla_config(),
            qos_weights=_get_qos_weights(),
            hysteresis_config=_get_hysteresis_config(),
            cycle=st.session_state.monitoring_engine.cycle_count,
        )
    return last


def _render_pipeline_diagram(result: RecommendationResult) -> None:
    is_emerg = result.is_emergency or result.decision_type == DecisionType.NO_ELIGIBLE_SERVICE
    steps = [
        ("Service Registry", False),
        ("QoS Evaluation", False),
        ("SLA Eligibility", is_emerg),
        ("Candidate Ranking", False),
        (
            "Emergency Decision" if is_emerg else "Hysteresis Decision",
            is_emerg,
        ),
        (
            f"Active: {result.selected_service.name if result.selected_service else 'NONE'}",
            is_emerg,
        ),
        ("Monitoring & Audit", False),
    ]
    parts = ['<div class="pipeline-wrap">']
    for idx, (label, alert) in enumerate(steps):
        cls = "pipe-step"
        if idx == 5:
            cls += " pipe-step-alert" if alert else " pipe-step-active"
        elif alert and idx in (2, 4):
            cls += " pipe-step-alert"
        parts.append(f'<div class="{cls}">{label}</div>')
        if idx < len(steps) - 1:
            parts.append('<div class="pipe-arrow">→</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _load_experiment_csv(filename: str) -> Optional[pd.DataFrame]:
    path = EXPERIMENTS_DIR / filename
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def _render_fault_banner(rec: RecommendationResult, fault: Optional[FaultRecord]) -> None:
    if rec.decision_type == DecisionType.EMERGENCY_RESELECTION:
        prev_name = rec.previous_service.name if rec.previous_service else "None"
        new_name = rec.selected_service.name if rec.selected_service else "NONE"
        reason_lines = "<br>".join(f"• {r}" for r in rec.emergency_reasons)
        st.markdown(
            f"""
            <div class="decision-box decision-emergency">
                <div style="font-size:1.05rem;font-weight:700;color:#FCA5A5;">⚠️ FAILURE DETECTED — EMERGENCY RESELECTION COMPLETED</div>
                <div style="margin-top:0.5rem;font-size:0.9rem;color:#F8FAFC;">
                    <b>Previous active service:</b> {prev_name} &nbsp;→&nbsp;
                    <b>New active service:</b> <span style="color:#86EFAC;">{new_name}</span>
                </div>
                <div style="margin-top:0.4rem;font-size:0.86rem;color:#E2E8F0;"><b>Reason:</b><br>{reason_lines}</div>
                <div style="margin-top:0.5rem;font-size:0.82rem;color:#FCD34D;">
                    <b>Hysteresis:</b> BYPASSED &nbsp;|&nbsp; <b>Cooldown:</b> BYPASSED
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif rec.decision_type == DecisionType.NO_ELIGIBLE_SERVICE:
        st.markdown(
            """
            <div class="decision-box decision-emergency">
                <div style="font-size:1.05rem;font-weight:700;color:#FCA5A5;">🛑 NO ELIGIBLE SERVICE AVAILABLE</div>
                <div style="margin-top:0.4rem;font-size:0.88rem;color:#F8FAFC;">
                    All candidates in this category are operationally DOWN or violate mandatory SLA constraints.
                    No unsafe service was selected.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif rec.decision_type == DecisionType.NORMAL_RESELECTION:
        prev_name = rec.previous_service.name if rec.previous_service else "None"
        new_name = rec.selected_service.name if rec.selected_service else "NONE"
        st.markdown(
            f"""
            <div class="decision-box decision-normal">
                <div style="font-size:1.02rem;font-weight:700;color:#93C5FD;">🔄 NORMAL SERVICE RESELECTION</div>
                <div style="margin-top:0.4rem;font-size:0.9rem;color:#F8FAFC;">
                    <b>Previous:</b> {prev_name} &nbsp;→&nbsp; <b>New active:</b> {new_name}
                </div>
                <div style="margin-top:0.3rem;font-size:0.85rem;color:#CBD5E1;">{rec.explanation.summary if rec.explanation else ''}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif rec.decision_type == DecisionType.MANUAL_SELECTION:
        new_name = rec.selected_service.name if rec.selected_service else "NONE"
        st.markdown(
            f"""
            <div class="decision-box decision-warn">
                <div style="font-size:1.02rem;font-weight:700;color:#FDE68A;">🎛️ MANUAL OVERRIDE ACTIVE — {new_name}</div>
                <div style="margin-top:0.3rem;font-size:0.86rem;color:#E2E8F0;">
                    {rec.explanation.summary if rec.explanation else ''}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        sel_name = rec.selected_service.name if rec.selected_service else "NONE"
        st.markdown(
            f"""
            <div class="decision-box decision-retain">
                <div style="font-size:1.02rem;font-weight:700;color:#86EFAC;">✅ CURRENT SERVICE RETAINED — {sel_name}</div>
                <div style="margin-top:0.3rem;font-size:0.86rem;color:#E2E8F0;">
                    {rec.explanation.summary if rec.explanation else ''}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_recent_timeline(limit: int = 8) -> None:
    events = list(reversed(st.session_state.analytics.get_events()))[:limit]
    if not events:
        st.info("No activity events recorded yet.")
        return
    for ev in events:
        cls = "timeline-item"
        if ev.decision_type in ("EMERGENCY_RESELECTION", "NO_ELIGIBLE_SERVICE", "MANUAL_OVERRIDE_REVOKED") or ev.new_health_state in ("CRITICAL", "DOWN") or ev.injected_fault in ("COMPLETE_OUTAGE", "LATENCY_SPIKE"):
            cls += " timeline-item-alert"
        elif ev.new_health_state == "DEGRADED" or ev.injected_fault == "AVAILABILITY_REDUCTION":
            cls += " timeline-item-warn"
        elif ev.event_type == "SERVICE_RESTORATION" or ev.new_health_state == "HEALTHY":
            cls += " timeline-item-ok"

        label = ev.decision_type or ev.injected_fault or ev.event_type
        st.markdown(
            f'<div class="{cls}">'
            f'<span style="color:#94A3B8;">[{ev.timestamp} | Cycle {ev.cycle}]</span> '
            f'<b>{label}</b> — <span style="color:#93C5FD;">{ev.service_id}</span>: '
            f'{ev.switch_reason or (ev.previous_health_state + " → " + ev.new_health_state)}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Initialize State
# ---------------------------------------------------------------------------
_init_session_state()


# ---------------------------------------------------------------------------
# Sidebar (Single Source of Truth for Global Settings)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom:0.5rem;">
            <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;">☁️ Cloud Failover Control</div>
            <div style="margin-top:0.3rem;"><span class="badge badge-sim">LOCAL SIMULATION</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    category = st.selectbox(
        "Service Category",
        options=list(SUPPORTED_CATEGORIES),
        key="category",
    )

    active_id = st.session_state.recommendation_engine.get_active_service_id(category)
    active_name = (
        st.session_state.registry.get_service(active_id).name
        if active_id and st.session_state.registry.has_service(active_id)
        else "NONE"
    )
    mode = st.session_state.override_manager.get_mode(category)

    st.markdown(
        f"""
        <div style="background:#111A2E;border:1px solid #1E2A45;border-radius:8px;padding:0.65rem 0.8rem;margin:0.4rem 0 0.9rem 0;font-size:0.82rem;">
            <div><span style="color:#94A3B8;">Mode:</span> <b style="color:{'#FCD34D' if mode == OperatingMode.MANUAL_OVERRIDE else '#86EFAC'};">{mode}</b></div>
            <div style="margin-top:0.2rem;"><span style="color:#94A3B8;">Active ({category}):</span> <b style="color:#93C5FD;">{active_name}</b></div>
            <div style="margin-top:0.2rem;"><span style="color:#94A3B8;">Cycles:</span> <b>{st.session_state.monitoring_engine.cycle_count}</b> &nbsp;|&nbsp; <span style="color:#94A3B8;">Switches:</span> <b>{st.session_state.recommendation_engine.get_switch_count()}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("SLA Thresholds (Hard Constraints)", expanded=True):
        st.number_input("Max Latency (ms)", min_value=1.0, max_value=1000.0, step=5.0, key="max_latency")
        st.slider("Min Availability (%)", min_value=90.0, max_value=100.0, step=0.1, key="min_availability")
        st.slider("Min Reliability (%)", min_value=90.0, max_value=100.0, step=0.1, key="min_reliability")

    with st.expander("QoS Evaluation Weights", expanded=False):
        st.slider("Latency Weight (lower=better)", min_value=0.0, max_value=1.0, step=0.05, key="w_latency")
        st.slider("Cost Weight (lower=better)", min_value=0.0, max_value=1.0, step=0.05, key="w_cost")
        st.slider("Availability Weight (higher=better)", min_value=0.0, max_value=1.0, step=0.05, key="w_availability")
        st.slider("Reliability Weight (higher=better)", min_value=0.0, max_value=1.0, step=0.05, key="w_reliability")
        norm_w, fallback = _get_qos_weights().normalized()
        if fallback:
            st.warning("All weights are zero — equal weights (0.25 each) applied automatically.")
        else:
            st.caption(
                f"Normalized: L={norm_w['latency']:.2f}, C={norm_w['cost']:.2f}, "
                f"A={norm_w['availability']:.2f}, R={norm_w['reliability']:.2f} (sum=1.00)"
            )

    with st.expander("Hysteresis & Cooldown", expanded=False):
        st.toggle("Enable Switching Stability", key="hyst_enabled")
        st.slider("Hysteresis Threshold", min_value=0.0, max_value=0.50, step=0.01, key="hyst_threshold")
        st.number_input("Cooldown Cycles", min_value=0, max_value=20, step=1, key="cooldown_cycles")

    with st.expander("Monitoring Settings", expanded=False):
        st.toggle("Monitoring Enabled", key="monitor_enabled")
        st.slider("Interval (seconds)", min_value=1.0, max_value=15.0, step=0.5, key="monitor_interval")
        st.number_input("History Retention", min_value=20, max_value=1000, step=20, key="history_retention")

    st.divider()
    st.button(
        "🔄 Reset Entire Simulation",
        width="stretch",
        type="secondary",
        on_click=_reset_and_bootstrap_callback,
        key="sidebar_reset_btn",
    )
    st.caption("All metrics are deterministic synthetic data for local demonstration.")


# ---------------------------------------------------------------------------
# Current Snapshot for Active Category
# ---------------------------------------------------------------------------
registry: ServiceRegistry = st.session_state.registry
monitor: MonitoringEngine = st.session_state.monitoring_engine
rec_engine: RecommendationEngine = st.session_state.recommendation_engine
simulator: FailureSimulator = st.session_state.failure_simulator
override_mgr: OverrideManager = st.session_state.override_manager
analytics: AnalyticsManager = st.session_state.analytics

sla_cfg = _get_sla_config()
qos_weights = _get_qos_weights()
hyst_cfg = _get_hysteresis_config()
mon_cfg = _get_monitoring_config()

# Current status map and fresh read-only evaluation of current category if settings changed
current_statuses = monitor.get_current_statuses()
health_counts_all = monitor.get_health_counts()
health_counts_cat = monitor.get_health_counts(category=category)
cat_services = registry.get_services_by_category(category)
cat_bounds = registry.get_baseline_bounds(category)
last_rec = _get_live_recommendation(category)

# Re-compute live QoS & SLA view per service for display accuracy after sidebar slider edits
live_eval_map = {}
for svc in cat_services:
    live_eval_map[svc.service_id] = (
        evaluate_sla(svc, sla_cfg, expected_category=category),
        rec_engine.qos_evaluator.evaluate_service(svc, cat_bounds, qos_weights),
    )


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="sim-banner">
        <div class="sim-title">DYNAMIC CLOUD FAILURE DETECTION AND QoS-AWARE SERVICE RESELECTION</div>
        <div class="sim-subtitle">Interactive Cloud Service Monitoring &amp; Failover Simulator</div>
        <span class="badge badge-sim">LOCAL SIMULATION — SYNTHETIC CLOUD DATA</span>
        <span class="badge badge-healthy">CONSTRAINT-FIRST SLA</span>
        <span class="badge badge-active">HYSTERESIS STABILIZED</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.last_demo_banner:
    st.info(st.session_state.last_demo_banner)

# ---------------------------------------------------------------------------
# Main Navigation Tabs (9 Required Sections)
# ---------------------------------------------------------------------------
tabs = st.tabs(
    [
        "1. Overview",
        "2. Service Registry",
        "3. Periodic Monitoring",
        "4. QoS & SLA",
        "5. Failure Simulation",
        "6. Recommendation",
        "7. Manual Override",
        "8. Explainability & Audit",
        "9. Experimental Results",
    ]
)


# ===========================================================================
# TAB 1 — OVERVIEW
# ===========================================================================
with tabs[0]:
    st.subheader("Live Demonstration Scenarios")
    st.caption("One-click reproducible scenarios for live evaluation and viva walkthroughs.")
    d_cols = st.columns(7)
    demo_buttons = [
        ("Demo 1\nNormal", 1),
        ("Demo 2\nLatency", 2),
        ("Demo 3\nOutage", 3),
        ("Demo 4\nHysteresis", 4),
        ("Demo 5\nOverride", 5),
        ("Demo 6\nNo Eligible", 6),
    ]
    for idx, (label, did) in enumerate(demo_buttons):
        with d_cols[idx]:
            st.button(
                label,
                key=f"demo_btn_{did}",
                width="stretch",
                on_click=_execute_demo_scenario,
                args=(did,),
            )
    with d_cols[6]:
        st.button(
            "Reset\nDemo",
            key="demo_reset_btn",
            width="stretch",
            type="secondary",
            on_click=_reset_and_bootstrap_callback,
        )

    st.divider()

    active_svc_id = rec_engine.get_active_service_id(category)
    active_svc = registry.get_service(active_svc_id) if (active_svc_id and registry.has_service(active_svc_id)) else None
    active_sla_ok = live_eval_map[active_svc_id][0].eligible if active_svc_id in live_eval_map else False
    active_qos_score = live_eval_map[active_svc_id][1].score if active_svc_id in live_eval_map else None
    eligible_count = sum(1 for sid, (se, _) in live_eval_map.items() if se.eligible)

    ov_act1, ov_act2 = st.columns([3, 1.4])
    with ov_act1:
        st.markdown(
            f"**Selected Category:** `{category}` &nbsp;|&nbsp; "
            f"**Active Service:** `{active_svc.name if active_svc else 'NONE'}`",
        )
    with ov_act2:
        if st.button(
            "🚨 Simulate Failure",
            type="primary",
            width="stretch",
            disabled=(active_svc_id is None),
            key="overview_simulate_failure_btn",
        ):
            fault = simulator.inject_outage(registry, active_svc_id, cycle=monitor.cycle_count + 1)
            analytics.record_fault(fault)
            st.session_state.last_fault_record = fault
            _run_monitoring_and_recommend(category=category, record_all_recs=True)
            st.rerun()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown(_kpi_card(f"Active ({category})", active_svc.name if active_svc else "NONE", f"ID: {active_svc.service_id if active_svc else 'N/A'}", "#93C5FD" if active_svc else "#FCA5A5"), unsafe_allow_html=True)
    with k2:
        st.markdown(_kpi_card("Active QoS Score", f"{active_qos_score:.3f}" if active_qos_score is not None else "N/A", "Weighted [0.0 – 1.0]", "#F8FAFC"), unsafe_allow_html=True)
    with k3:
        st.markdown(_kpi_card("SLA Compliance", "COMPLIANT" if active_sla_ok else "VIOLATED / NONE", f"{eligible_count}/{len(cat_services)} eligible in {category}", "#86EFAC" if active_sla_ok else "#FCA5A5"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_card("Operating Mode", "MANUAL" if mode == OperatingMode.MANUAL_OVERRIDE else "AUTOMATIC", mode, "#FCD34D" if mode == OperatingMode.MANUAL_OVERRIDE else "#86EFAC"), unsafe_allow_html=True)
    with k5:
        st.markdown(_kpi_card("Total Switches", str(rec_engine.get_switch_count()), f"{category}: {rec_engine.get_switch_count(category)}", "#F8FAFC"), unsafe_allow_html=True)
    with k6:
        st.markdown(_kpi_card("Monitoring Cycles", str(monitor.cycle_count), monitor.last_cycle_timestamp or "N/A", "#F8FAFC"), unsafe_allow_html=True)

    h1, h2, h3, h4 = st.columns(4)
    with h1:
        st.markdown(_kpi_card("Healthy Services (All)", str(health_counts_all["HEALTHY"]), f"{category}: {health_counts_cat['HEALTHY']}", "#22C55E"), unsafe_allow_html=True)
    with h2:
        st.markdown(_kpi_card("Degraded Services (All)", str(health_counts_all["DEGRADED"]), f"{category}: {health_counts_cat['DEGRADED']}", "#F59E0B"), unsafe_allow_html=True)
    with h3:
        st.markdown(_kpi_card("Critical Services (All)", str(health_counts_all["CRITICAL"]), f"{category}: {health_counts_cat['CRITICAL']}", "#EF4444"), unsafe_allow_html=True)
    with h4:
        st.markdown(_kpi_card("Down Services (All)", str(health_counts_all["DOWN"]), f"{category}: {health_counts_cat['DOWN']}", "#DC2626"), unsafe_allow_html=True)

    st.subheader("System Workflow Pipeline")
    _render_pipeline_diagram(last_rec)

    st.subheader(f"{category} Service Candidates")
    card_cols = st.columns(min(4, max(1, len(cat_services))))
    cost_unit = "$/hr" if category == "Compute" else "$/GB"
    for idx, svc in enumerate(cat_services):
        sla_e, qos_e = live_eval_map[svc.service_id]
        h_status = current_statuses.get(svc.service_id)
        h_state = h_status.state.value if h_status else ("DOWN" if not svc.operational_status else "HEALTHY")
        is_act = svc.service_id == active_svc_id

        extra_cls = ""
        if h_state in ("DOWN", "CRITICAL"):
            extra_cls = "service-card-down"
        elif is_act:
            extra_cls = "service-card-active"
        elif h_state == "DEGRADED":
            extra_cls = "service-card-degraded"

        role_badge = '<span class="badge badge-active">ACTIVE</span>' if is_act else '<span class="badge badge-standby">STANDBY</span>'
        elig_color = "#86EFAC" if sla_e.eligible else "#FCA5A5"
        elig_text = "ELIGIBLE" if sla_e.eligible else "REJECTED"

        with card_cols[idx % len(card_cols)]:
            st.markdown(
                f"""
                <div class="service-card {extra_cls}">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <b style="color:#F8FAFC;font-size:1.0rem;">{svc.name}</b>
                        {role_badge}
                    </div>
                    <div style="font-size:0.78rem;color:#94A3B8;margin:0.15rem 0 0.45rem 0;">{svc.service_id} • {svc.category}</div>
                    <div>{_health_badge(h_state)}</div>
                    <div style="margin-top:0.65rem;font-size:0.84rem;line-height:1.6;color:#CBD5E1;">
                        <div>Operational: <b>{'UP' if svc.operational_status else 'DOWN'}</b></div>
                        <div>Latency: <b>{svc.latency:.1f} ms</b></div>
                        <div>Cost: <b>{svc.cost:.3f} {cost_unit}</b></div>
                        <div>Availability: <b>{svc.availability:.2f}%</b></div>
                        <div>Reliability: <b>{svc.reliability:.2f}%</b></div>
                        <div>QoS Score: <b style="color:#93C5FD;">{qos_e.score:.3f}</b></div>
                        <div>SLA: <b style="color:{elig_color};">{elig_text}</b></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    _render_fault_banner(last_rec, st.session_state.last_fault_record)


# ===========================================================================
# TAB 2 — SERVICE REGISTRY
# ===========================================================================
with tabs[1]:
    st.subheader("Service Registry")
    r1, r2, r3, r4 = st.columns([2, 2, 2, 2])
    with r1:
        reg_cat_filter = st.selectbox("Filter Category", ["All"] + list(SUPPORTED_CATEGORIES), key="reg_cat_filter")
    with r2:
        reg_search = st.text_input("Search Service Name or ID", "", key="reg_search")
    with r3:
        reg_sort_by = st.selectbox("Sort By", ["Service ID", "QoS Score", "Latency (ms)", "Availability (%)", "Cost"], key="reg_sort")
    with r4:
        show_baseline = st.toggle("Show Immutable Baseline Values", value=False, key="reg_show_baseline")

    services_list = (
        registry.get_baseline_services(None if reg_cat_filter == "All" else reg_cat_filter)
        if show_baseline
        else (registry.get_all_services() if reg_cat_filter == "All" else registry.get_services_by_category(reg_cat_filter))
    )

    rows = []
    for svc in services_list:
        if reg_search.strip():
            q = reg_search.strip().lower()
            if q not in svc.name.lower() and q not in svc.service_id.lower():
                continue
        bounds = registry.get_baseline_bounds(svc.category)
        se = evaluate_sla(svc, sla_cfg, expected_category=svc.category)
        qe = rec_engine.qos_evaluator.evaluate_service(svc, bounds, qos_weights)
        h_st = current_statuses.get(svc.service_id)
        h_label = "HEALTHY (baseline)" if show_baseline else (h_st.state.value if h_st else "UNKNOWN")
        is_act = (not show_baseline) and (svc.service_id == rec_engine.get_active_service_id(svc.category))
        rows.append(
            {
                "Service ID": svc.service_id,
                "Name": svc.name,
                "Category": svc.category,
                "Active": "ACTIVE" if is_act else "Standby",
                "Latency (ms)": round(svc.latency, 2),
                "Cost": round(svc.cost, 4),
                "Availability (%)": round(svc.availability, 2),
                "Reliability (%)": round(svc.reliability, 2),
                "Operational": "UP" if svc.operational_status else "DOWN",
                "Health": h_label,
                "QoS Score": round(qe.score, 4),
                "SLA Eligible": "YES" if se.eligible else "NO",
                "Rejection Reasons": "; ".join(se.reasons) if se.reasons else "",
            }
        )

    reg_df = pd.DataFrame(rows)
    if not reg_df.empty:
        asc = reg_sort_by in ("Service ID", "Latency (ms)", "Cost")
        reg_df = reg_df.sort_values(by=reg_sort_by, ascending=asc).reset_index(drop=True)

        def _style_health(val: str) -> str:
            if "HEALTHY" in val:
                return "background-color: rgba(34,197,94,0.20); color: #86EFAC; font-weight: 600;"
            if "DEGRADED" in val:
                return "background-color: rgba(245,158,11,0.22); color: #FCD34D; font-weight: 600;"
            if "CRITICAL" in val or "DOWN" in val:
                return "background-color: rgba(239,68,68,0.24); color: #FCA5A5; font-weight: 600;"
            return ""

        st.dataframe(
            reg_df.style.map(_style_health, subset=["Health"]),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "📥 Export Registry to CSV",
            data=reg_df.to_csv(index=False).encode("utf-8"),
            file_name="service_registry_baseline.csv" if show_baseline else "service_registry_runtime.csv",
            mime="text/csv",
        )
    else:
        st.info("No services match the current filter criteria.")

    with st.expander("Immutable Baseline Reference Bounds (Normalization Anchor)"):
        bound_rows = []
        for cat in SUPPORTED_CATEGORIES:
            for metric, b in registry.get_baseline_bounds(cat).items():
                bound_rows.append(
                    {
                        "Category": cat,
                        "Metric": metric,
                        "Baseline Min": b.min_value,
                        "Baseline Max": b.max_value,
                        "Width": round(b.width, 4),
                    }
                )
        st.dataframe(pd.DataFrame(bound_rows), width="stretch", hide_index=True)


# ===========================================================================
# TAB 3 — PERIODIC MONITORING
# ===========================================================================
with tabs[2]:
    st.subheader("Periodic Health Monitoring")

    mc1, mc2, mc3, mc4 = st.columns([2, 2, 2, 3])
    with mc1:
        if st.button("▶️ Start Auto Monitoring", width="stretch", disabled=(not mon_cfg.enabled or st.session_state.monitoring_running)):
            st.session_state.monitoring_running = True
            st.rerun()
    with mc2:
        if st.button("⏸️ Pause Auto Monitoring", width="stretch", disabled=(not st.session_state.monitoring_running)):
            st.session_state.monitoring_running = False
            st.rerun()
    with mc3:
        if st.button("🔁 Run One Monitoring Cycle", width="stretch"):
            _run_monitoring_and_recommend(category=category, record_all_recs=False)
            st.rerun()
    with mc4:
        status_txt = "🟢 RUNNING" if (st.session_state.monitoring_running and mon_cfg.enabled) else ("⏸️ PAUSED" if mon_cfg.enabled else "⛔ DISABLED")
        st.markdown(
            f'<div style="padding:0.45rem 0.8rem;background:#111A2E;border:1px solid #1E2A45;border-radius:8px;font-size:0.86rem;">'
            f'Status: <b>{status_txt}</b> &nbsp;|&nbsp; Interval: <b>{mon_cfg.interval_seconds:.1f}s</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

    def _render_monitoring_body() -> None:
        m_counts = monitor.get_health_counts()
        last_ts = monitor.last_cycle_timestamp
        next_ts = "Paused"
        if st.session_state.monitoring_running and mon_cfg.enabled:
            next_dt = datetime.now(timezone.utc) + timedelta(seconds=mon_cfg.interval_seconds)
            next_ts = next_dt.strftime("%Y-%m-%d %H:%M:%S UTC")

        ms1, ms2, ms3 = st.columns(3)
        with ms1:
            st.markdown(_kpi_card("Total Monitoring Cycles", str(monitor.cycle_count), f"Last cycle duration: {monitor.last_cycle_duration_ms:.2f} ms"), unsafe_allow_html=True)
        with ms2:
            st.markdown(_kpi_card("Latest Cycle Timestamp", last_ts or "N/A", "UTC"), unsafe_allow_html=True)
        with ms3:
            st.markdown(_kpi_card("Next Scheduled Cycle", next_ts, f"Interval: {mon_cfg.interval_seconds:.1f}s"), unsafe_allow_html=True)

        hc1, hc2, hc3, hc4 = st.columns(4)
        for col, st_name in zip((hc1, hc2, hc3, hc4), HEALTH_STATE_ORDER):
            with col:
                st.markdown(
                    _kpi_card(st_name, str(m_counts[st_name]), "Services across registry", HEALTH_COLORS[st_name]),
                    unsafe_allow_html=True,
                )

        ch1, ch2 = st.columns([1, 2])
        with ch1:
            dist_df = pd.DataFrame(
                [{"Health State": s, "Count": m_counts[s]} for s in HEALTH_STATE_ORDER]
            )
            fig_donut = px.pie(
                dist_df,
                names="Health State",
                values="Count",
                hole=0.55,
                color="Health State",
                color_discrete_map=HEALTH_COLORS,
            )
            _style_plotly(fig_donut, height=300, title="Service Health Distribution")
            st.plotly_chart(fig_donut, width="stretch")

        with ch2:
            hist_df = monitor.get_metrics_history_dataframe(category=category)
            if not hist_df.empty:
                fig_lat = px.line(
                    hist_df,
                    x="cycle",
                    y="latency",
                    color="service_name",
                    markers=True,
                    labels={"cycle": "Monitoring Cycle", "latency": "Latency (ms)", "service_name": "Service"},
                )
                fig_lat.add_hline(
                    y=sla_cfg.max_latency,
                    line_dash="dash",
                    line_color="#EF4444",
                    annotation_text=f"Max SLA {sla_cfg.max_latency:.0f} ms",
                )
                _style_plotly(fig_lat, height=300, title=f"{category} Latency History")
                st.plotly_chart(fig_lat, width="stretch")
            else:
                st.info("Run a monitoring cycle to view latency history.")

        hist_df_avail = monitor.get_metrics_history_dataframe(category=category)
        if not hist_df_avail.empty:
            fig_av = px.line(
                hist_df_avail,
                x="cycle",
                y="availability",
                color="service_name",
                markers=True,
                labels={"cycle": "Monitoring Cycle", "availability": "Availability (%)", "service_name": "Service"},
            )
            fig_av.add_hline(
                y=sla_cfg.min_availability,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"Min SLA {sla_cfg.min_availability:.1f}%",
            )
            _style_plotly(fig_av, height=280, title=f"{category} Availability History")
            st.plotly_chart(fig_av, width="stretch")

        st.markdown("#### Health State Transition Log (Deduplicated)")
        tr_df = monitor.get_transitions_dataframe()
        if not tr_df.empty:
            st.dataframe(tr_df.iloc[::-1].reset_index(drop=True), width="stretch", hide_index=True)
        else:
            st.info("No health-state transitions recorded yet. Inject a fault or run a demo scenario to observe transitions.")

    if st.session_state.monitoring_running and mon_cfg.enabled:
        @st.fragment(run_every=timedelta(seconds=max(1.0, float(mon_cfg.interval_seconds))))
        def _auto_monitor_fragment() -> None:
            _run_monitoring_and_recommend(category=category, record_all_recs=False)
            _render_monitoring_body()

        _auto_monitor_fragment()
    else:
        _render_monitoring_body()


# ===========================================================================
# TAB 4 — QoS EVALUATION & SLA
# ===========================================================================
with tabs[3]:
    st.subheader(f"QoS Evaluation & SLA Compliance ({category})")
    norm_w, eq_fallback = qos_weights.normalized()

    w1, w2, w3, w4, w5 = st.columns(5)
    with w1:
        st.markdown(_kpi_card("Latency Weight", f"{norm_w['latency']:.2f}", "Lower is better"), unsafe_allow_html=True)
    with w2:
        st.markdown(_kpi_card("Cost Weight", f"{norm_w['cost']:.2f}", "Lower is better"), unsafe_allow_html=True)
    with w3:
        st.markdown(_kpi_card("Availability Weight", f"{norm_w['availability']:.2f}", "Higher is better"), unsafe_allow_html=True)
    with w4:
        st.markdown(_kpi_card("Reliability Weight", f"{norm_w['reliability']:.2f}", "Higher is better"), unsafe_allow_html=True)
    with w5:
        st.markdown(_kpi_card("Weight Sum", f"{sum(norm_w.values()):.2f}", "Equal fallback" if eq_fallback else "Normalized"), unsafe_allow_html=True)

    st.caption(
        f"Active hard SLA constraints (configured in sidebar): "
        f"Operational == UP • Latency ≤ **{sla_cfg.max_latency:.1f} ms** • "
        f"Availability ≥ **{sla_cfg.min_availability:.2f}%** • "
        f"Reliability ≥ **{sla_cfg.min_reliability:.2f}%** (Cost is scored only, not a hard SLA)."
    )

    qos_rows = []
    score_chart_rows = []
    contrib_rows = []
    for svc in cat_services:
        se, qe = live_eval_map[svc.service_id]
        qos_rows.append(
            {
                "Service": svc.name,
                "ID": svc.service_id,
                "Lat (raw)": round(svc.latency, 2),
                "Lat (norm)": round(qe.metrics["latency"].normalized_value, 3),
                "Cost (raw)": round(svc.cost, 4),
                "Cost (norm)": round(qe.metrics["cost"].normalized_value, 3),
                "Avail (raw)": round(svc.availability, 2),
                "Avail (norm)": round(qe.metrics["availability"].normalized_value, 3),
                "Rel (raw)": round(svc.reliability, 2),
                "Rel (norm)": round(qe.metrics["reliability"].normalized_value, 3),
                "QoS Score": round(qe.score, 4),
                "SLA Eligible": "YES" if se.eligible else "NO",
            }
        )
        score_chart_rows.append(
            {
                "Service": svc.name,
                "QoS Score": qe.score,
                "SLA Status": "Eligible" if se.eligible else "Rejected",
            }
        )
        for m in ("latency", "cost", "availability", "reliability"):
            contrib_rows.append(
                {
                    "Service": svc.name,
                    "Metric": m.capitalize(),
                    "Weighted Contribution": qe.metrics[m].weighted_contribution,
                }
            )

    st.dataframe(pd.DataFrame(qos_rows), width="stretch", hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        fig_qos = px.bar(
            pd.DataFrame(score_chart_rows),
            x="Service",
            y="QoS Score",
            color="SLA Status",
            color_discrete_map={"Eligible": "#22C55E", "Rejected": "#EF4444"},
            text_auto=".3f",
            range_y=[0, 1.05],
        )
        _style_plotly(fig_qos, height=340, title="QoS Utility Score Comparison")
        st.plotly_chart(fig_qos, width="stretch")

    with g2:
        fig_contrib = px.bar(
            pd.DataFrame(contrib_rows),
            x="Service",
            y="Weighted Contribution",
            color="Metric",
            barmode="stack",
            range_y=[0, 1.05],
            color_discrete_map={
                "Latency": "#3B82F6",
                "Cost": "#F59E0B",
                "Availability": "#22C55E",
                "Reliability": "#A855F7",
            },
        )
        _style_plotly(fig_contrib, height=340, title="Weighted Metric Contributions")
        st.plotly_chart(fig_contrib, width="stretch")

    with st.expander("📐 Expandable Mathematical Calculation Breakdown", expanded=True):
        selected_svc_name = st.selectbox(
            "Inspect Service Formula",
            options=[s.name for s in cat_services],
            key="qos_formula_svc",
        )
        target_svc = next((s for s in cat_services if s.name == selected_svc_name), cat_services[0])
        se, qe = live_eval_map[target_svc.service_id]
        st.code(qe.formula_display, language="text")
        detail_rows = []
        for m in ("latency", "cost", "availability", "reliability"):
            me = qe.metrics[m]
            detail_rows.append(
                {
                    "Metric": m.capitalize(),
                    "Direction": "Lower is better" if me.direction == "lower_is_better" else "Higher is better",
                    "Raw Value": round(me.raw_value, 4),
                    "Baseline Min": round(me.baseline_min, 4),
                    "Baseline Max": round(me.baseline_max, 4),
                    "Normalized": round(me.normalized_value, 4),
                    "Weight": round(me.weight, 4),
                    "Weighted Contribution": round(me.weighted_contribution, 4),
                }
            )
        st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)
        if not se.eligible:
            st.error(se.format_rejection_summary())
        else:
            st.success(f"Service {target_svc.name} satisfies all mandatory hard SLA constraints.")


# ===========================================================================
# TAB 5 — FAILURE SIMULATION
# ===========================================================================
with tabs[4]:
    st.subheader("FAILURE INJECTION CONTROL PANEL")
    st.caption(
        "Live controlled synthetic fault injection. Every action mutates the simulated registry, "
        "runs periodic monitoring, re-evaluates SLA compliance, executes recommendation/emergency "
        "failover, and logs the event."
    )

    # Prominent one-click live demo button
    active_id_sim = rec_engine.get_active_service_id(category)
    active_name_sim = (
        registry.get_service(active_id_sim).name
        if active_id_sim and registry.has_service(active_id_sim)
        else "None"
    )
    if st.button(
        f"🚨 SIMULATE ACTIVE SERVICE FAILURE ({active_name_sim})",
        type="primary",
        width="stretch",
        disabled=(active_id_sim is None),
        key="sim_active_failure_btn",
    ):
        fault = simulator.inject_outage(registry, active_id_sim, cycle=monitor.cycle_count + 1)
        analytics.record_fault(fault)
        st.session_state.last_fault_record = fault
        _run_monitoring_and_recommend(category=category, record_all_recs=True)
        st.rerun()

    st.divider()

    svc_options = {f"{s.name} ({s.service_id})": s.service_id for s in cat_services}
    fs1, fs_ft, fs2, fs3 = st.columns([2, 1.8, 2, 2])
    with fs1:
        target_label = st.selectbox("Target Service", options=list(svc_options.keys()), key="fs_target")
        target_id = svc_options[target_label]
        target_svc_live = registry.get_service(target_id)
    with fs_ft:
        fault_type_sel = st.selectbox(
            "Fault Type",
            options=["Latency Spike", "Availability Reduction", "Complete Outage"],
            key="fs_fault_type",
        )
    with fs2:
        fault_latency = st.slider(
            "Injected Latency (ms)",
            min_value=10.0,
            max_value=300.0,
            value=max(145.0, float(sla_cfg.max_latency) + 45.0),
            step=5.0,
            key="fs_latency",
        )
    with fs3:
        fault_avail = st.slider(
            "Injected Availability (%)",
            min_value=80.0,
            max_value=100.0,
            value=97.5,
            step=0.1,
            key="fs_avail",
        )

    if st.button(f"Apply Selected Fault ({fault_type_sel})", key="fs_apply_selected_btn"):
        try:
            if fault_type_sel == "Latency Spike":
                fault = simulator.inject_latency_spike(registry, target_id, fault_latency, cycle=monitor.cycle_count + 1)
            elif fault_type_sel == "Availability Reduction":
                fault = simulator.reduce_availability(registry, target_id, fault_avail, cycle=monitor.cycle_count + 1)
            else:
                fault = simulator.inject_outage(registry, target_id, cycle=monitor.cycle_count + 1)
            analytics.record_fault(fault)
            st.session_state.last_fault_record = fault
            _run_monitoring_and_recommend(category=category, record_all_recs=True)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    with st.expander("Optional Extension: Reliability Fault Control", expanded=False):
        fault_rel = st.slider(
            "Injected Reliability (%)",
            min_value=80.0,
            max_value=100.0,
            value=97.5,
            step=0.1,
            key="fs_rel",
        )
        if st.button("Reduce Reliability (Optional)", key="fs_btn_rel"):
            try:
                fault = simulator.reduce_reliability(registry, target_id, fault_rel, cycle=monitor.cycle_count + 1)
                analytics.record_fault(fault)
                st.session_state.last_fault_record = fault
                _run_monitoring_and_recommend(category=category, record_all_recs=True)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        if st.button("⚡ Inject Latency Spike", width="stretch", key="fs_btn_lat"):
            try:
                fault = simulator.inject_latency_spike(registry, target_id, fault_latency, cycle=monitor.cycle_count + 1)
                analytics.record_fault(fault)
                st.session_state.last_fault_record = fault
                _run_monitoring_and_recommend(category=category, record_all_recs=True)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with b2:
        if st.button("📉 Reduce Availability", width="stretch", key="fs_btn_avail"):
            try:
                fault = simulator.reduce_availability(registry, target_id, fault_avail, cycle=monitor.cycle_count + 1)
                analytics.record_fault(fault)
                st.session_state.last_fault_record = fault
                _run_monitoring_and_recommend(category=category, record_all_recs=True)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with b3:
        if st.button("💥 Inject Complete Outage", width="stretch", key="fs_btn_outage"):
            fault = simulator.inject_outage(registry, target_id, cycle=monitor.cycle_count + 1)
            analytics.record_fault(fault)
            st.session_state.last_fault_record = fault
            _run_monitoring_and_recommend(category=category, record_all_recs=True)
            st.rerun()
    with b4:
        if st.button("🛠️ Restore Selected Service", width="stretch", key="fs_btn_restore"):
            fault = simulator.restore_service(registry, target_id, cycle=monitor.cycle_count + 1)
            analytics.record_fault(fault)
            st.session_state.last_fault_record = fault
            _run_monitoring_and_recommend(category=category, record_all_recs=True)
            st.rerun()
    with b5:
        if st.button("🔄 Reset Entire Simulation", width="stretch", key="fs_btn_reset"):
            _global_reset(reset_configs=False)
            st.rerun()

    st.divider()

    # Dynamic Failure & Emergency Banner
    _render_fault_banner(last_rec, st.session_state.last_fault_record)

    # Before & After Comparison Table
    last_fault: Optional[FaultRecord] = st.session_state.last_fault_record
    st.markdown("#### Before vs After Comparison")
    if last_fault is not None:
        bf = last_fault.before
        af = last_fault.after
        before_svc_obj = registry.get_service(last_fault.service_id).copy()
        before_svc_obj.latency = bf["latency"]
        before_svc_obj.availability = bf["availability"]
        before_svc_obj.reliability = bf["reliability"]
        before_svc_obj.operational_status = bf["operational_status"]

        after_svc_obj = registry.get_service(last_fault.service_id).copy()
        after_svc_obj.latency = af["latency"]
        after_svc_obj.availability = af["availability"]
        after_svc_obj.reliability = af["reliability"]
        after_svc_obj.operational_status = af["operational_status"]

        from src.monitoring_engine import classify_service_health

        baseline_obj = registry.get_baseline_service(last_fault.service_id)
        b_state, _, _, _ = classify_service_health(before_svc_obj, baseline_obj, sla_cfg, mon_cfg)
        a_state, _, _, _ = classify_service_health(after_svc_obj, baseline_obj, sla_cfg, mon_cfg)
        b_sla = evaluate_sla(before_svc_obj, sla_cfg)
        a_sla = evaluate_sla(after_svc_obj, sla_cfg)

        comp_df = pd.DataFrame(
            [
                {"Metric": "Service", "Before Fault": bf["name"], "After Fault": af["name"]},
                {"Metric": "Latency (ms)", "Before Fault": f"{bf['latency']:.2f}", "After Fault": f"{af['latency']:.2f}"},
                {"Metric": "Availability (%)", "Before Fault": f"{bf['availability']:.2f}%", "After Fault": f"{af['availability']:.2f}%"},
                {"Metric": "Reliability (%)", "Before Fault": f"{bf['reliability']:.2f}%", "After Fault": f"{af['reliability']:.2f}%"},
                {"Metric": "Operational Status", "Before Fault": "UP" if bf["operational_status"] else "DOWN", "After Fault": "UP" if af["operational_status"] else "DOWN"},
                {"Metric": "Health State", "Before Fault": b_state.value, "After Fault": a_state.value},
                {"Metric": "SLA Eligibility", "Before Fault": "ELIGIBLE" if b_sla.eligible else "REJECTED", "After Fault": "ELIGIBLE" if a_sla.eligible else "REJECTED"},
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)
    else:
        st.info("No fault injected yet. Click any fault button above (or 'SIMULATE ACTIVE SERVICE FAILURE') to see the live before/after comparison.")

    st.markdown("#### Live Activity Timeline (Actual Events)")
    _render_recent_timeline(limit=10)


# ===========================================================================
# TAB 6 — RECOMMENDATION & RESELECTION
# ===========================================================================
with tabs[5]:
    st.subheader(f"Recommendation & Reselection Decision ({category})")

    if st.button("🧭 Run Recommendation Now", type="primary", key="rec_run_now_btn"):
        _run_monitoring_and_recommend(category=category, record_all_recs=True)
        st.rerun()

    _render_fault_banner(last_rec, st.session_state.last_fault_record)

    hd = last_rec.hysteresis_decision
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.markdown(_kpi_card("Previous Active", last_rec.previous_service.name if last_rec.previous_service else "None"), unsafe_allow_html=True)
    with rc2:
        st.markdown(_kpi_card("Current Active", last_rec.selected_service.name if last_rec.selected_service else "NONE", last_rec.decision_type, "#93C5FD" if last_rec.selected_service else "#FCA5A5"), unsafe_allow_html=True)
    with rc3:
        st.markdown(_kpi_card("Best Alternative", last_rec.best_alternative.name if last_rec.best_alternative else "None", f"Score: {last_rec.best_alternative_score:.3f}" if last_rec.best_alternative_score is not None else "N/A"), unsafe_allow_html=True)
    with rc4:
        st.markdown(_kpi_card("Emergency Flag", "YES (BYPASS)" if last_rec.is_emergency else "NO", "Normal stability active" if not last_rec.is_emergency else "Hysteresis/Cooldown bypassed", "#FCA5A5" if last_rec.is_emergency else "#86EFAC"), unsafe_allow_html=True)

    hs1, hs2, hs3, hs4 = st.columns(4)
    with hs1:
        st.markdown(_kpi_card("Current Score", f"{last_rec.current_score:.3f}" if last_rec.current_score is not None else "N/A"), unsafe_allow_html=True)
    with hs2:
        st.markdown(_kpi_card("Score Improvement", f"{last_rec.score_difference:+.3f}" if last_rec.score_difference is not None else "N/A"), unsafe_allow_html=True)
    with hs3:
        req_th = hd.required_threshold if hd else (hyst_cfg.threshold if hyst_cfg.enabled else 0.0)
        th_sat = ("BYPASSED" if hd.bypassed else ("SATISFIED" if hd.threshold_satisfied else "NOT SATISFIED")) if hd else "N/A"
        st.markdown(_kpi_card("Hysteresis Threshold", f"{req_th:.3f}", th_sat), unsafe_allow_html=True)
    with hs4:
        cd_text = ("BYPASSED" if hd.bypassed else ("ELAPSED" if hd.cooldown_satisfied else f"{hd.remaining_cooldown} cycle(s)")) if hd else "0 cycles"
        st.markdown(_kpi_card("Cooldown Status", cd_text, f"Configured: {hyst_cfg.cooldown_cycles} cycles"), unsafe_allow_html=True)

    st.markdown("#### Eligible Candidates (Ranked Deterministically)")
    rank_df = analytics.get_candidate_ranking_dataframe(last_rec)
    elig_df = rank_df[rank_df["SLA Eligible"] == "YES"]
    rej_df = rank_df[rank_df["SLA Eligible"] == "NO"]

    if not elig_df.empty:
        st.dataframe(elig_df, width="stretch", hide_index=True)
    else:
        st.error("NO ELIGIBLE SERVICE AVAILABLE in this category.")

    st.markdown("#### Rejected Candidates (Excluded by Hard SLA / Outage)")
    if not rej_df.empty:
        st.dataframe(rej_df, width="stretch", hide_index=True)
    else:
        st.success("All candidates are currently eligible.")

    st.download_button(
        "📥 Export Candidate Ranking CSV",
        data=analytics.export_ranking_csv(last_rec),
        file_name=f"candidate_ranking_{category.lower()}.csv",
        mime="text/csv",
    )


# ===========================================================================
# TAB 7 — MANUAL OVERRIDE
# ===========================================================================
with tabs[6]:
    st.subheader("Manual Override Safety Console")

    cur_mode = override_mgr.get_mode(category)
    ov_state = override_mgr.get_state(category)
    st.markdown(
        f'<div class="kpi-card" style="max-width:460px;">'
        f'<div class="kpi-label">Current Operating Mode ({category})</div>'
        f'<div class="kpi-value" style="color:{"#FCD34D" if cur_mode == OperatingMode.MANUAL_OVERRIDE else "#86EFAC"};">{cur_mode}</div>'
        f'<div class="kpi-sub">{ov_state.reason or "Automatic QoS-aware selection active."}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if last_rec.override_revoked and last_rec.override_revocation_reason:
        st.error(f"🚨 EMERGENCY OVERRIDE REVOKED: {last_rec.override_revocation_reason}")

    # Allow inspecting all services so wrong-category rejection can be demonstrated live too!
    all_svcs = registry.get_all_services()
    ov_options = {f"{s.name} ({s.service_id}) — [{s.category}]": s.service_id for s in all_svcs}
    ov_label = st.selectbox(f"Select Candidate Service for {category}", options=list(ov_options.keys()), key="ov_select")
    ov_service_id = ov_options[ov_label]

    pre_check = override_mgr.validate_candidate(registry, ov_service_id, category, sla_cfg)
    if pre_check.accepted:
        st.success(f"Pre-validation PASSED: {pre_check.reason}")
    else:
        st.warning(f"Pre-validation FAILED: {pre_check.reason}")

    oc1, oc2 = st.columns(2)
    with oc1:
        if st.button("✅ Validate and Select Service", type="primary", width="stretch", key="ov_apply_btn"):
            val_res, ov_rec = rec_engine.apply_manual_override(
                registry=registry,
                service_id=ov_service_id,
                category=category,
                sla_config=sla_cfg,
                qos_weights=qos_weights,
                hysteresis_config=hyst_cfg,
                cycle=monitor.cycle_count,
            )
            st.session_state.last_override_result = val_res
            analytics.record_recommendation(ov_rec)
            st.rerun()
    with oc2:
        if st.button("↩️ Return to Automatic Mode", width="stretch", disabled=(cur_mode == OperatingMode.AUTOMATIC), key="ov_return_btn"):
            rec_engine.return_to_automatic(category)
            _run_monitoring_and_recommend(category=category, record_all_recs=True)
            st.session_state.last_override_result = None
            st.rerun()

    last_ov: Optional[OverrideValidationResult] = st.session_state.last_override_result
    if last_ov is not None:
        if last_ov.accepted:
            st.info(f"Last override action: {last_ov.decision_type} — {last_ov.reason}")
        else:
            st.error(f"Last override action: {last_ov.decision_type} — {last_ov.reason}")


# ===========================================================================
# TAB 8 — EXPLAINABILITY & AUDIT
# ===========================================================================
with tabs[7]:
    st.subheader("Explainability & Audit Trail")

    exp = last_rec.explanation
    if exp is not None:
        st.markdown("#### Natural-Language Decision Explanation")
        st.code(exp.plain_text, language="text")

        with st.expander("📐 Mathematical QoS Calculation Breakdown", expanded=True):
            st.code(exp.mathematical_breakdown, language="text")

        ex1, ex2 = st.columns(2)
        with ex1:
            st.markdown("**Hysteresis Status**")
            st.write(exp.hysteresis_summary)
        with ex2:
            st.markdown("**Cooldown Status**")
            st.write(exp.cooldown_summary)

        if last_rec.all_candidates:
            st.markdown("#### Hard SLA Checks (All Candidates)")
            sla_check_rows = []
            for rec_item in last_rec.all_candidates:
                for chk in rec_item.sla_evaluation.checks:
                    sla_check_rows.append(
                        {
                            "Service": rec_item.service.name,
                            "Constraint": chk["constraint"],
                            "Actual": str(chk["actual"]),
                            "Rule": f"{chk['operator']} {chk['threshold']}",
                            "Passed": "PASS" if chk["passed"] else "FAIL",
                        }
                    )
            st.dataframe(pd.DataFrame(sla_check_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Audit Log History")
    audit_df = analytics.get_audit_dataframe()
    if not audit_df.empty:
        ev_filter = st.multiselect(
            "Filter Event Types",
            options=sorted(audit_df["event_type"].unique().tolist()),
            default=sorted(audit_df["event_type"].unique().tolist()),
            key="audit_ev_filter",
        )
        filtered_audit = audit_df[audit_df["event_type"].isin(ev_filter)] if ev_filter else audit_df
        st.dataframe(filtered_audit, width="stretch", hide_index=True)
        st.download_button(
            "📥 Export Audit Log CSV",
            data=filtered_audit.to_csv(index=False).encode("utf-8"),
            file_name="audit_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No audit records captured yet.")

    st.markdown("#### Recent Activity Timeline")
    _render_recent_timeline(limit=12)


# ===========================================================================
# TAB 9 — EXPERIMENTAL RESULTS
# ===========================================================================
with tabs[8]:
    st.subheader("Experimental Results & Benchmarks (Chapter 7)")
    st.caption(
        "All local runs execute real deterministic synthetic workloads (seed=42) through the "
        "actual simulation modules. Report reference values are displayed separately and NEVER "
        "substituted for measured outputs."
    )

    eb0, eb1, eb2, eb3, eb4 = st.columns([2, 1.5, 1.5, 1.5, 1.5])
    with eb0:
        if st.button("🚀 Run All Experiments", type="primary", width="stretch", key="exp_run_all"):
            with st.status("Running deterministic research experiments...", expanded=True) as status:
                st.write("Experiment 1/4: Baseline strategy comparison (100 cycles)...")
                df1 = run_baseline_comparison(save_csv=True)
                st.write("Experiment 2/4: Hysteresis anti-flapping sweep (60 cycles)...")
                df2 = run_hysteresis_flapping_experiment(save_csv=True)
                st.write("Experiment 3/4: Latency degradation sweep...")
                df3 = run_latency_degradation_experiment(save_csv=True)
                st.write("Experiment 4/4: Scalability profiling (up to 1,000 candidates)...")
                df4 = run_scalability_experiment(save_csv=True)
                st.session_state.experiment_results = {
                    "baseline_comparison": df1,
                    "hysteresis_flapping": df2,
                    "latency_degradation": df3,
                    "scalability": df4,
                }
                status.update(label="All 4 experiments completed and saved to experiments/.", state="complete")
            st.rerun()
    with eb1:
        if st.button("Run Exp 1", width="stretch", key="exp_run_1"):
            with st.spinner("Running baseline comparison..."):
                st.session_state.experiment_results["baseline_comparison"] = run_baseline_comparison(save_csv=True)
            st.rerun()
    with eb2:
        if st.button("Run Exp 2", width="stretch", key="exp_run_2"):
            with st.spinner("Running hysteresis sweep..."):
                st.session_state.experiment_results["hysteresis_flapping"] = run_hysteresis_flapping_experiment(save_csv=True)
            st.rerun()
    with eb3:
        if st.button("Run Exp 3", width="stretch", key="exp_run_3"):
            with st.spinner("Running latency sweep..."):
                st.session_state.experiment_results["latency_degradation"] = run_latency_degradation_experiment(save_csv=True)
            st.rerun()
    with eb4:
        if st.button("Run Exp 4", width="stretch", key="exp_run_4"):
            with st.spinner("Profiling scalability..."):
                st.session_state.experiment_results["scalability"] = run_scalability_experiment(save_csv=True)
            st.rerun()

    exp_base = st.session_state.experiment_results.get("baseline_comparison")
    if exp_base is None:
        exp_base = _load_experiment_csv("baseline_comparison.csv")
    exp_hyst = st.session_state.experiment_results.get("hysteresis_flapping")
    if exp_hyst is None:
        exp_hyst = _load_experiment_csv("hysteresis_flapping_results.csv")
    exp_lat = st.session_state.experiment_results.get("latency_degradation")
    if exp_lat is None:
        exp_lat = _load_experiment_csv("latency_degradation_results.csv")
    exp_scale = st.session_state.experiment_results.get("scalability")
    if exp_scale is None:
        exp_scale = _load_experiment_csv("scalability_results.csv")

    # ---- Experiment 1 ----
    st.markdown("### Experiment 1: Baseline Strategy Comparison (100 Cycles)")
    c_loc, c_ref = st.columns(2)
    with c_loc:
        st.markdown("**Locally Reproduced Results (Calculated)**")
        if exp_base is not None:
            st.dataframe(exp_base, width="stretch", hide_index=True)
            st.download_button(
                "📥 Download baseline_comparison.csv",
                data=exp_base.to_csv(index=False).encode("utf-8"),
                file_name="baseline_comparison.csv",
                mime="text/csv",
            )
        else:
            st.info("CSV not found yet. Click 'Run All Experiments' or 'Run Exp 1'.")
    with c_ref:
        st.markdown("**Report Reference Results (For Comparison Only)**")
        st.dataframe(REPORT_REFERENCE_BASELINE, width="stretch", hide_index=True)
        st.caption(REPORT_REFERENCE_NOTES["baseline_note"])

    if exp_base is not None:
        ec1, ec2 = st.columns(2)
        with ec1:
            fig_sla = px.bar(
                exp_base,
                x="strategy",
                y="sla_compliance_pct",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".1f",
                labels={"strategy": "Strategy", "sla_compliance_pct": "SLA Compliance (%)"},
                range_y=[0, 112],
            )
            _style_plotly(fig_sla, height=320, title="SLA Compliance (%) — Local Run")
            fig_sla.update_layout(showlegend=False)
            st.plotly_chart(fig_sla, width="stretch")
        with ec2:
            fig_out = px.bar(
                exp_base,
                x="strategy",
                y="outage_exposure_pct",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".1f",
                labels={"strategy": "Strategy", "outage_exposure_pct": "Outage Exposure (%)"},
            )
            _style_plotly(fig_out, height=320, title="Outage Exposure (%) — Local Run")
            fig_out.update_layout(showlegend=False)
            st.plotly_chart(fig_out, width="stretch")

        ec3, ec4 = st.columns(2)
        with ec3:
            sw_melt = exp_base.melt(
                id_vars=["strategy"],
                value_vars=["total_switches", "unnecessary_switches"],
                var_name="Switch Type",
                value_name="Count",
            )
            fig_sw = px.bar(
                sw_melt,
                x="strategy",
                y="Count",
                color="Switch Type",
                barmode="group",
                text_auto=True,
                color_discrete_map={"total_switches": "#3B82F6", "unnecessary_switches": "#EF4444"},
            )
            _style_plotly(fig_sw, height=320, title="Total vs Unnecessary Switches — Local Run")
            st.plotly_chart(fig_sw, width="stretch")
        with ec4:
            fig_avg_q = px.bar(
                exp_base,
                x="strategy",
                y="avg_qos_score",
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".4f",
                labels={"strategy": "Strategy", "avg_qos_score": "Average QoS Score"},
                range_y=[0, 1.0],
            )
            _style_plotly(fig_avg_q, height=320, title="Average QoS Score — Local Run")
            fig_avg_q.update_layout(showlegend=False)
            st.plotly_chart(fig_avg_q, width="stretch")

    st.divider()

    # ---- Experiment 2 ----
    st.markdown("### Experiment 2: Hysteresis Threshold & Anti-Flapping")
    st.caption(REPORT_REFERENCE_NOTES["hysteresis_note"])
    if exp_hyst is not None:
        h_left, h_right = st.columns([1.2, 1.5])
        with h_left:
            st.dataframe(exp_hyst, width="stretch", hide_index=True)
            st.download_button(
                "📥 Download hysteresis_flapping_results.csv",
                data=exp_hyst.to_csv(index=False).encode("utf-8"),
                file_name="hysteresis_flapping_results.csv",
                mime="text/csv",
            )
        with h_right:
            fig_hf = px.bar(
                exp_hyst,
                x="hysteresis_threshold",
                y="unnecessary_switches",
                text_auto=True,
                color="flapping_prevented",
                color_discrete_map={True: "#22C55E", False: "#EF4444"},
                labels={
                    "hysteresis_threshold": "Hysteresis Threshold",
                    "unnecessary_switches": "Unnecessary Switches",
                    "flapping_prevented": "Flapping Prevented",
                },
            )
            _style_plotly(fig_hf, height=320, title="Unnecessary Switches vs Hysteresis Threshold")
            st.plotly_chart(fig_hf, width="stretch")
    else:
        st.info("CSV not found yet. Click 'Run All Experiments' or 'Run Exp 2'.")

    st.divider()

    # ---- Experiment 3 ----
    st.markdown("### Experiment 3: Latency Degradation & Emergency Reselection")
    if exp_lat is not None:
        l_left, l_right = st.columns([1.2, 1.5])
        with l_left:
            st.dataframe(exp_lat, width="stretch", hide_index=True)
            st.download_button(
                "📥 Download latency_degradation_results.csv",
                data=exp_lat.to_csv(index=False).encode("utf-8"),
                file_name="latency_degradation_results.csv",
                mime="text/csv",
            )
        with l_right:
            fig_ld = go.Figure()
            fig_ld.add_trace(
                go.Scatter(
                    x=exp_lat["injected_latency_ms"],
                    y=exp_lat["alpha_qos_score"],
                    mode="lines+markers",
                    name="Compute-Alpha QoS Score",
                    line=dict(color="#EF4444", width=2.5),
                )
            )
            fig_ld.add_trace(
                go.Scatter(
                    x=exp_lat["injected_latency_ms"],
                    y=exp_lat["beta_qos_score"],
                    mode="lines+markers",
                    name="Compute-Beta QoS Score",
                    line=dict(color="#22C55E", width=2.5),
                )
            )
            fig_ld.add_vline(
                x=100.0,
                line_dash="dash",
                line_color="#F59E0B",
                annotation_text="Max SLA Latency (100 ms)",
            )
            fig_ld.update_xaxes(title_text="Injected Latency on Compute-Alpha (ms)")
            fig_ld.update_yaxes(title_text="QoS Utility Score", range=[0, 1.0])
            _style_plotly(fig_ld, height=340, title="QoS Score Response to Primary Service Latency")
            st.plotly_chart(fig_ld, width="stretch")
    else:
        st.info("CSV not found yet. Click 'Run All Experiments' or 'Run Exp 3'.")

    st.divider()

    # ---- Experiment 4 ----
    st.markdown("### Experiment 4: Scalability Profiling")
    st.caption(REPORT_REFERENCE_NOTES["scalability_note"])
    if exp_scale is not None:
        st.dataframe(exp_scale, width="stretch", hide_index=True)
        st.download_button(
            "📥 Download scalability_results.csv",
            data=exp_scale.to_csv(index=False).encode("utf-8"),
            file_name="scalability_results.csv",
            mime="text/csv",
        )
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            fig_rec_t = px.line(
                exp_scale,
                x="candidate_count",
                y="recommendation_latency_ms",
                markers=True,
                labels={"candidate_count": "Candidates", "recommendation_latency_ms": "Latency (ms)"},
            )
            fig_rec_t.update_traces(line_color="#3B82F6")
            _style_plotly(fig_rec_t, height=290, title="Recommendation Latency (ms)")
            st.plotly_chart(fig_rec_t, width="stretch")
        with sc2:
            fig_mon_t = px.line(
                exp_scale,
                x="candidate_count",
                y="monitoring_latency_ms",
                markers=True,
                labels={"candidate_count": "Candidates", "monitoring_latency_ms": "Latency (ms)"},
            )
            fig_mon_t.update_traces(line_color="#22C55E")
            _style_plotly(fig_mon_t, height=290, title="Monitoring Cycle Latency (ms)")
            st.plotly_chart(fig_mon_t, width="stretch")
        with sc3:
            fig_mem = px.line(
                exp_scale,
                x="candidate_count",
                y="peak_traced_memory_kb",
                markers=True,
                labels={"candidate_count": "Candidates", "peak_traced_memory_kb": "Peak Traced Memory (KB)"},
            )
            fig_mem.update_traces(line_color="#F59E0B")
            _style_plotly(fig_mem, height=290, title="Peak Traced Memory (KB)")
            st.plotly_chart(fig_mem, width="stretch")
    else:
        st.info("CSV not found yet. Click 'Run All Experiments' or 'Run Exp 4'.")
