"""Unit tests for src/monitoring_engine.py and src/monitoring_config.py."""

from src.monitoring_config import HealthState, MonitoringConfig
from src.monitoring_engine import MonitoringEngine
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig


def test_four_health_states_and_priority():
    reg = ServiceRegistry()
    sla = SLAConfig(max_latency=100.0, min_availability=99.0, min_reliability=99.0)
    cfg = MonitoringConfig(degraded_latency_multiplier=1.2)
    mon = MonitoringEngine(cfg)

    # 1) All healthy
    r1 = mon.run_cycle(reg, sla)
    assert r1.statuses["SVC-C01"].state == HealthState.HEALTHY
    assert r1.transitions == []  # No previous state on initial cycle

    # 2) Degraded: latency > 1.2 * 45 = 54 ms, still <= 100 ms SLA
    reg.update_service_metrics("SVC-C01", latency=65.0)
    r2 = mon.run_cycle(reg, sla)
    assert r2.statuses["SVC-C01"].state == HealthState.DEGRADED
    assert len(r2.transitions) == 1
    assert r2.transitions[0].previous_state == "HEALTHY"
    assert r2.transitions[0].current_state == "DEGRADED"

    # 3) Duplicate event suppression when unchanged
    r3 = mon.run_cycle(reg, sla)
    assert r3.statuses["SVC-C01"].state == HealthState.DEGRADED
    assert r3.transitions == []

    # 4) Critical: operational=True, hard SLA violated
    reg.update_service_metrics("SVC-C01", latency=140.0)
    r4 = mon.run_cycle(reg, sla)
    assert r4.statuses["SVC-C01"].state == HealthState.CRITICAL
    assert len(r4.transitions) == 1

    # 5) Down: operational=False overrides SLA violation priority
    reg.set_operational_status("SVC-C01", False)
    r5 = mon.run_cycle(reg, sla)
    assert r5.statuses["SVC-C01"].state == HealthState.DOWN
    assert len(r5.transitions) == 1

    # 6) Restore -> back to HEALTHY
    reg.restore_service("SVC-C01")
    r6 = mon.run_cycle(reg, sla)
    assert r6.statuses["SVC-C01"].state == HealthState.HEALTHY
    assert len(mon.get_transitions()) == 4
