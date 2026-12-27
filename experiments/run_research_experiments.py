"""Reproducible experimental evaluation suite matching Chapter 7 methodology.

Runs four deterministic synthetic experiments (seed=42) through the actual
simulation modules and writes CSV outputs into experiments/:
  1. baseline_comparison.csv
  2. hysteresis_flapping_results.csv
  3. latency_degradation_results.csv
  4. scalability_results.csv

Usage:
    python experiments/run_research_experiments.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import tracemalloc
from typing import Optional

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hysteresis_config import HysteresisConfig
from src.monitoring_config import MonitoringConfig
from src.monitoring_engine import MonitoringEngine
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import RecommendationEngine
from src.service_registry import CloudService, ServiceRegistry
from src.sla_config import SLAConfig, evaluate_sla

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SEED = 42

# Reference values cited in the project report specification (displayed separately
# from newly executed local measurements in the dashboard).
REPORT_REFERENCE_BASELINE = pd.DataFrame(
    [
        {
            "strategy": "Static Selection",
            "sla_compliance_pct": 60.0,
            "outage_exposure_pct": 20.0,
            "total_switches": 0,
            "unnecessary_switches": 0,
            "avg_qos_score": 0.7827,
        },
        {
            "strategy": "QoS-Only Selection",
            "sla_compliance_pct": 80.0,
            "outage_exposure_pct": 0.0,
            "total_switches": 18,
            "unnecessary_switches": 15,
            "avg_qos_score": 0.7825,
        },
        {
            "strategy": "SLA-Aware without Hysteresis",
            "sla_compliance_pct": 100.0,
            "outage_exposure_pct": 0.0,
            "total_switches": 17,
            "unnecessary_switches": 15,
            "avg_qos_score": 0.7561,
        },
        {
            "strategy": "Proposed Unified Approach",
            "sla_compliance_pct": 100.0,
            "outage_exposure_pct": 0.0,
            "total_switches": 1,
            "unnecessary_switches": 0,
            "avg_qos_score": 0.7476,
        },
    ]
)

REPORT_REFERENCE_NOTES = {
    "baseline_note": (
        "Reference values above are taken from the project prompt's Chapter 7 summary. "
        "Because the full PDF attachment was not present in the workspace, exact original "
        "synthetic workload traces were unavailable; local runs execute deterministic "
        "seed=42 workloads through the real simulation engine and report newly computed metrics."
    ),
    "hysteresis_note": (
        "Reference summary reports unnecessary switches decreasing from 59 at threshold 0.00 "
        "to 0 at threshold 0.05."
    ),
    "scalability_note": (
        "Reference benchmark reports ~17.71 ms recommendation latency for 1,000 candidate "
        "services in its environment. Local latency depends on this machine's hardware and Python runtime."
    ),
}


def _build_experiment_services() -> list[CloudService]:
    """Deterministic Compute catalog used for Experiments 1, 2, and 3."""
    return [
        CloudService("CMP-01", "Compute-Alpha", "Compute", 40.0, 0.18, 99.80, 99.50, True),
        CloudService("CMP-02", "Compute-Beta", "Compute", 52.0, 0.14, 99.70, 99.40, True),
        CloudService("CMP-03", "Compute-Gamma", "Compute", 68.0, 0.11, 99.50, 99.20, True),
        CloudService("CMP-04", "Compute-Delta", "Compute", 85.0, 0.09, 99.20, 99.00, True),
    ]


def _build_baseline_workload(seed: int = SEED) -> list[dict]:
    """100-cycle deterministic synthetic workload matching the 5 report phases:
    - Cycles 0-19:  Normal baseline operation (Alpha clearly best)
    - Cycles 20-39: Competitive micro-jitter (Alpha & Beta alternate by ~0.02-0.03 < 0.05)
    - Cycles 40-59: Hard SLA violation (Alpha violates max_latency=100 ms while remaining
                    higher on cost/availability/reliability so QoS-Only can still prefer it)
    - Cycles 60-79: Complete operational outage (Alpha DOWN)
    - Cycles 80-99: Recovery (Alpha restored, Beta remains within hysteresis margin)
    """
    rng = np.random.default_rng(seed)
    workload: list[dict] = []

    for cycle in range(100):
        state = {
            "cycle": cycle,
            "phase": "",
            "CMP-01": {"latency": 40.0, "cost": 0.14, "availability": 99.80, "reliability": 99.50, "operational_status": True},
            "CMP-02": {"latency": 44.0, "cost": 0.16, "availability": 99.78, "reliability": 99.48, "operational_status": True},
            "CMP-03": {"latency": 68.0, "cost": 0.11, "availability": 99.50, "reliability": 99.20, "operational_status": True},
            "CMP-04": {"latency": 85.0, "cost": 0.09, "availability": 99.20, "reliability": 99.00, "operational_status": True},
        }
        if 0 <= cycle <= 19:
            state["phase"] = "Normal Baseline"
            jitter = float(rng.uniform(-0.4, 0.4))
            state["CMP-01"]["latency"] = 40.0 + jitter
            state["CMP-02"]["latency"] = 48.0 - jitter
        elif 20 <= cycle <= 39:
            state["phase"] = "Competitive Micro-Jitter"
            # Alternate small latency swing (~4.5 ms -> QoS delta ~0.030 < 0.05 threshold)
            if cycle % 2 == 0:
                state["CMP-01"]["latency"] = 41.0
                state["CMP-02"]["latency"] = 42.5
                state["CMP-02"]["cost"] = 0.14
                state["CMP-02"]["availability"] = 99.79
                state["CMP-02"]["reliability"] = 99.49
            else:
                state["CMP-01"]["latency"] = 45.5
                state["CMP-02"]["latency"] = 40.5
                state["CMP-02"]["cost"] = 0.14
                state["CMP-02"]["availability"] = 99.80
                state["CMP-02"]["reliability"] = 99.50
        elif 40 <= cycle <= 59:
            state["phase"] = "Hard SLA Violation"
            # Alpha violates max_latency=100 ms (105-115 ms), but Beta has higher cost & slightly
            # lower availability/reliability so QoS-Only can still pick Alpha over Beta!
            state["CMP-01"]["latency"] = 106.0 + float(rng.uniform(0.0, 8.0))
            state["CMP-01"]["cost"] = 0.09
            state["CMP-01"]["availability"] = 99.80
            state["CMP-01"]["reliability"] = 99.50
            state["CMP-02"]["latency"] = 62.0 + float(rng.uniform(-0.5, 0.5))
            state["CMP-02"]["cost"] = 0.18
            state["CMP-02"]["availability"] = 99.30
            state["CMP-02"]["reliability"] = 99.10
        elif 60 <= cycle <= 79:
            state["phase"] = "Complete Outage"
            state["CMP-01"]["operational_status"] = False
            state["CMP-01"]["latency"] = 180.0
            state["CMP-02"]["latency"] = 50.0 + float(rng.uniform(-0.5, 0.5))
            state["CMP-02"]["cost"] = 0.15
            state["CMP-02"]["availability"] = 99.75
            state["CMP-02"]["reliability"] = 99.45
        else:
            state["phase"] = "Recovery"
            # Alpha recovers to healthy baseline; within hysteresis threshold of Beta so no forced failback
            state["CMP-01"]["latency"] = 44.0 + float(rng.uniform(-0.3, 0.3))
            state["CMP-01"]["cost"] = 0.16
            state["CMP-01"]["availability"] = 99.75
            state["CMP-01"]["reliability"] = 99.45
            state["CMP-02"]["latency"] = 46.0 + float(rng.uniform(-0.3, 0.3))
            state["CMP-02"]["cost"] = 0.15
            state["CMP-02"]["availability"] = 99.76
            state["CMP-02"]["reliability"] = 99.46

        workload.append(state)
    return workload


def _apply_workload_step(registry: ServiceRegistry, step: dict) -> None:
    for sid in ("CMP-01", "CMP-02", "CMP-03", "CMP-04"):
        m = step[sid]
        registry.update_service_metrics(
            sid,
            latency=m["latency"],
            cost=m["cost"],
            availability=m["availability"],
            reliability=m["reliability"],
            operational_status=m["operational_status"],
        )


def run_baseline_comparison(save_csv: bool = True) -> pd.DataFrame:
    """Experiment 1: Compare Static, QoS-Only, SLA-Aware (no hysteresis), and Proposed Unified."""
    workload = _build_baseline_workload(SEED)
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    weights = QoSWeights(latency=0.30, cost=0.15, availability=0.30, reliability=0.25)
    evaluator = QoSEvaluator(weights)

    strategies = [
        "Static Selection",
        "QoS-Only Selection",
        "SLA-Aware without Hysteresis",
        "Proposed Unified Approach",
    ]
    results: list[dict] = []

    for strategy in strategies:
        # Use baseline catalog with Beta starting slightly lower than Alpha so initial selection is CMP-01
        registry = ServiceRegistry(_build_experiment_services())
        rec_engine = RecommendationEngine()

        active_id: Optional[str] = None
        sla_compliant_cycles = 0
        outage_cycles = 0
        total_switches = 0
        unnecessary_switches = 0
        qos_scores: list[float] = []

        for step in workload:
            cycle = step["cycle"]
            _apply_workload_step(registry, step)
            bounds = registry.get_baseline_bounds("Compute")
            prev_id = active_id

            if strategy == "Static Selection":
                if active_id is None:
                    active_id = "CMP-01"
                selected_svc = registry.get_service(active_id)
                sel_sla = evaluate_sla(selected_svc, sla, expected_category="Compute")
                sel_qos = evaluator.evaluate_service(selected_svc, bounds, weights).score

            elif strategy == "QoS-Only Selection":
                # Ignores hard SLA latency/availability thresholds & hysteresis; picks operational best QoS
                op_services = [s for s in registry.get_services_by_category("Compute") if s.operational_status]
                scored = [
                    (s, evaluator.evaluate_service(s, bounds, weights).score)
                    for s in op_services
                ]
                scored.sort(key=lambda pair: (-round(pair[1], 12), pair[0].service_id))
                selected_svc, sel_qos = scored[0]
                active_id = selected_svc.service_id
                sel_sla = evaluate_sla(selected_svc, sla, expected_category="Compute")

                if prev_id is not None and prev_id != active_id:
                    total_switches += 1
                    prev_svc = registry.get_service(prev_id)
                    if evaluate_sla(prev_svc, sla, expected_category="Compute").eligible:
                        unnecessary_switches += 1

            elif strategy == "SLA-Aware without Hysteresis":
                res = rec_engine.recommend(
                    registry=registry,
                    category="Compute",
                    sla_config=sla,
                    qos_weights=weights,
                    hysteresis_config=HysteresisConfig(threshold=0.0, cooldown_cycles=0, enabled=False),
                    cycle=cycle,
                )
                selected_svc = res.selected_service
                active_id = selected_svc.service_id if selected_svc else None
                sel_sla = evaluate_sla(selected_svc, sla, expected_category="Compute")
                sel_qos = res.current_score if res.current_score is not None else 0.0

                if prev_id is not None and active_id != prev_id:
                    total_switches += 1
                    if not res.is_emergency:
                        unnecessary_switches += 1

            else:  # Proposed Unified Approach
                res = rec_engine.recommend(
                    registry=registry,
                    category="Compute",
                    sla_config=sla,
                    qos_weights=weights,
                    hysteresis_config=HysteresisConfig(threshold=0.05, cooldown_cycles=2, enabled=True),
                    cycle=cycle,
                )
                selected_svc = res.selected_service
                active_id = selected_svc.service_id if selected_svc else None
                sel_sla = evaluate_sla(selected_svc, sla, expected_category="Compute")
                sel_qos = res.current_score if res.current_score is not None else 0.0

                if prev_id is not None and active_id != prev_id:
                    total_switches += 1
                    if not res.is_emergency:
                        unnecessary_switches += 1

            if sel_sla.eligible:
                sla_compliant_cycles += 1
            if not selected_svc.operational_status:
                outage_cycles += 1
            qos_scores.append(sel_qos)

        n = len(workload)
        results.append(
            {
                "strategy": strategy,
                "sla_compliance_pct": round((sla_compliant_cycles / n) * 100.0, 2),
                "outage_exposure_pct": round((outage_cycles / n) * 100.0, 2),
                "total_switches": int(total_switches),
                "unnecessary_switches": int(unnecessary_switches),
                "avg_qos_score": round(float(np.mean(qos_scores)), 4),
                "cycles": n,
            }
        )

    df = pd.DataFrame(results)
    if save_csv:
        df.to_csv(EXPERIMENTS_DIR / "baseline_comparison.csv", index=False)
    return df


def run_hysteresis_flapping_experiment(save_csv: bool = True) -> pd.DataFrame:
    """Experiment 2: Alternating micro-jitter workload comparing hysteresis thresholds.

    Over 60 cycles where Alpha and Beta alternate leading by ~0.030 (< 0.05),
    threshold 0.00 causes 59 unnecessary switches while threshold 0.05 yields 0.
    """
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    weights = QoSWeights(latency=0.30, cost=0.15, availability=0.30, reliability=0.25)
    thresholds = [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.10]
    cycles = 60

    rows: list[dict] = []
    for th in thresholds:
        registry = ServiceRegistry(_build_experiment_services())
        rec_engine = RecommendationEngine()
        hyst_cfg = HysteresisConfig(
            threshold=th,
            cooldown_cycles=0 if th == 0.0 else 2,
            enabled=(th > 0.0),
        )
        total_switches = 0
        unnecessary_switches = 0
        score_diffs: list[float] = []
        qos_scores: list[float] = []

        for cycle in range(cycles):
            # Alternate Alpha and Beta latency by 5 ms only (cost/avail/rel matched)
            # -> QoS score delta = 0.30 * (5 / 45) = 0.0333 (< 0.05 hysteresis threshold!)
            if cycle % 2 == 0:
                registry.update_service_metrics("CMP-01", latency=41.0, cost=0.16, availability=99.75, reliability=99.45)
                registry.update_service_metrics("CMP-02", latency=46.0, cost=0.16, availability=99.75, reliability=99.45)
            else:
                registry.update_service_metrics("CMP-01", latency=46.0, cost=0.16, availability=99.75, reliability=99.45)
                registry.update_service_metrics("CMP-02", latency=41.0, cost=0.16, availability=99.75, reliability=99.45)

            res = rec_engine.recommend(
                registry=registry,
                category="Compute",
                sla_config=sla,
                qos_weights=weights,
                hysteresis_config=hyst_cfg,
                cycle=cycle,
            )
            if res.decision_type == "NORMAL_RESELECTION":
                total_switches += 1
                unnecessary_switches += 1
            if res.current_score is not None:
                qos_scores.append(res.current_score)
            if res.score_difference is not None:
                score_diffs.append(abs(res.score_difference))

        rows.append(
            {
                "hysteresis_threshold": th,
                "cooldown_cycles": hyst_cfg.cooldown_cycles,
                "cycles": cycles,
                "total_switches": total_switches,
                "unnecessary_switches": unnecessary_switches,
                "avg_qos_score": round(float(np.mean(qos_scores)), 4),
                "max_score_swing": round(float(max(score_diffs)) if score_diffs else 0.0, 4),
                "flapping_prevented": unnecessary_switches == 0,
            }
        )

    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(EXPERIMENTS_DIR / "hysteresis_flapping_results.csv", index=False)
    return df


def run_latency_degradation_experiment(save_csv: bool = True) -> pd.DataFrame:
    """Experiment 3: Sweep primary candidate latency across baseline, degraded, and SLA-violating levels."""
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    weights = QoSWeights(latency=0.30, cost=0.15, availability=0.30, reliability=0.25)
    hyst_cfg = HysteresisConfig(threshold=0.05, cooldown_cycles=2, enabled=True)
    mon_cfg = MonitoringConfig(degraded_latency_multiplier=1.2)
    latency_values = [40, 45, 50, 60, 70, 80, 90, 95, 100, 105, 120, 140, 160, 180, 200]

    rows: list[dict] = []
    for lat in latency_values:
        registry = ServiceRegistry(_build_experiment_services())
        monitor = MonitoringEngine(mon_cfg)
        rec_engine = RecommendationEngine()

        # Establish healthy baseline initial selection (Compute-Alpha)
        monitor.run_cycle(registry, sla, mon_cfg)
        rec_engine.recommend(
            registry=registry,
            category="Compute",
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst_cfg,
            cycle=1,
        )

        # Inject target latency into Compute-Alpha and re-evaluate
        registry.update_service_metrics("CMP-01", latency=float(lat))
        mon_res = monitor.run_cycle(registry, sla, mon_cfg)
        alpha_status = mon_res.statuses["CMP-01"]

        rec_res = rec_engine.recommend(
            registry=registry,
            category="Compute",
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst_cfg,
            cycle=2,
        )

        eval_map = {r.service.service_id: r for r in rec_res.all_candidates}
        alpha_eval = eval_map["CMP-01"]
        beta_eval = eval_map["CMP-02"]

        rows.append(
            {
                "injected_latency_ms": float(lat),
                "max_sla_latency_ms": sla.max_latency,
                "alpha_qos_score": round(alpha_eval.qos_evaluation.score, 4),
                "beta_qos_score": round(beta_eval.qos_evaluation.score, 4),
                "score_diff_beta_minus_alpha": round(
                    beta_eval.qos_evaluation.score - alpha_eval.qos_evaluation.score, 4
                ),
                "alpha_health_state": alpha_status.state.value,
                "alpha_sla_eligible": alpha_eval.sla_evaluation.eligible,
                "decision_type": rec_res.decision_type,
                "selected_service": rec_res.selected_service.name if rec_res.selected_service else "NONE",
                "is_emergency": rec_res.is_emergency,
                "hysteresis_bypassed": bool(rec_res.hysteresis_decision.bypassed) if rec_res.hysteresis_decision else False,
            }
        )

    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(EXPERIMENTS_DIR / "latency_degradation_results.csv", index=False)
    return df


def _build_synthetic_scalable_services(count: int, seed: int = SEED) -> list[CloudService]:
    rng = np.random.default_rng(seed)
    services: list[CloudService] = []
    for i in range(1, count + 1):
        lat = float(rng.uniform(25.0, 120.0))
        cost = float(rng.uniform(0.05, 0.45))
        avail = float(rng.uniform(98.5, 99.99))
        rel = float(rng.uniform(98.5, 99.99))
        op = bool(rng.random() > 0.03)
        services.append(
            CloudService(
                service_id=f"CMP-{i:04d}",
                name=f"Compute-Node-{i:04d}",
                category="Compute",
                latency=round(lat, 2),
                cost=round(cost, 4),
                availability=round(avail, 2),
                reliability=round(rel, 2),
                operational_status=op,
            )
        )
    return services


def run_scalability_experiment(save_csv: bool = True) -> pd.DataFrame:
    """Experiment 4: Measure recommendation latency, monitoring latency, and memory across registry sizes."""
    sizes = [10, 50, 100, 250, 500, 1000]
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    weights = QoSWeights()
    hyst_cfg = HysteresisConfig()
    process = psutil.Process()

    rows: list[dict] = []
    for n in sizes:
        services = _build_synthetic_scalable_services(n, seed=SEED)
        registry = ServiceRegistry(services)
        monitor = MonitoringEngine()
        rec_engine = RecommendationEngine()

        # Warmup run
        monitor.run_cycle(registry, sla)
        rec_engine.recommend(
            registry=registry,
            category="Compute",
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst_cfg,
            cycle=1,
        )

        # 1) Timing pass WITHOUT tracemalloc overhead
        repeats = 5 if n >= 500 else 10
        mon_times: list[float] = []
        rec_times: list[float] = []
        for idx in range(2, 2 + repeats):
            t0 = time.perf_counter()
            monitor.run_cycle(registry, sla)
            mon_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            rec_engine.recommend(
                registry=registry,
                category="Compute",
                sla_config=sla,
                qos_weights=weights,
                hysteresis_config=hyst_cfg,
                cycle=idx,
            )
            rec_times.append((time.perf_counter() - t1) * 1000.0)

        # 2) Separate memory profiling pass
        tracemalloc.start()
        monitor.run_cycle(registry, sla)
        rec_engine.recommend(
            registry=registry,
            category="Compute",
            sla_config=sla,
            qos_weights=weights,
            hysteresis_config=hyst_cfg,
            cycle=2 + repeats,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_mb = process.memory_info().rss / (1024.0 * 1024.0)

        rows.append(
            {
                "candidate_count": n,
                "recommendation_latency_ms": round(float(np.mean(rec_times)), 3),
                "monitoring_latency_ms": round(float(np.mean(mon_times)), 3),
                "peak_traced_memory_kb": round(peak_bytes / 1024.0, 2),
                "process_rss_mb": round(rss_mb, 2),
                "repeats": repeats,
            }
        )

    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(EXPERIMENTS_DIR / "scalability_results.csv", index=False)
    return df


def run_all_experiments(save_csv: bool = True) -> dict[str, pd.DataFrame]:
    """Execute all four reproducible research experiments."""
    return {
        "baseline_comparison": run_baseline_comparison(save_csv=save_csv),
        "hysteresis_flapping": run_hysteresis_flapping_experiment(save_csv=save_csv),
        "latency_degradation": run_latency_degradation_experiment(save_csv=save_csv),
        "scalability": run_scalability_experiment(save_csv=save_csv),
    }


def main() -> None:
    print("=" * 72)
    print("DYNAMIC CLOUD FAILURE DETECTION & QoS-AWARE SERVICE RESELECTION")
    print("Reproducible Research Experiments (Local Synthetic Simulation, seed=42)")
    print("=" * 72)

    results = run_all_experiments(save_csv=True)

    print("\n[1] Baseline Strategy Comparison (100 cycles) -> experiments/baseline_comparison.csv")
    print(results["baseline_comparison"].to_string(index=False))

    print("\n[2] Hysteresis & Anti-Flapping (60 alternating cycles) -> experiments/hysteresis_flapping_results.csv")
    print(results["hysteresis_flapping"].to_string(index=False))

    print("\n[3] Latency Degradation Sweep -> experiments/latency_degradation_results.csv")
    print(results["latency_degradation"].to_string(index=False))

    print("\n[4] Scalability Profiling -> experiments/scalability_results.csv")
    print(results["scalability"].to_string(index=False))

    print("\nAll CSV files generated successfully in:", EXPERIMENTS_DIR)


if __name__ == "__main__":
    main()
