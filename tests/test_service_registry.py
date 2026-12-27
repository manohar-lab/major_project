"""Unit tests for src/service_registry.py."""

import pytest

from src.service_registry import CloudService, ServiceRegistry


def test_default_registry_categories_and_lookup():
    reg = ServiceRegistry()
    assert reg.get_categories() == ["Compute", "Storage"]
    compute = reg.get_services_by_category("Compute")
    storage = reg.get_services_by_category("Storage")
    assert len(compute) == 5
    assert len(storage) == 5
    assert all(s.category == "Compute" for s in compute)
    assert all(s.category == "Storage" for s in storage)

    alpha = reg.get_service("SVC-C01")
    assert alpha.name == "NovaCompute Standard"
    assert reg.has_service("SVC-C01")
    assert not reg.has_service("MISSING-99")

    with pytest.raises(KeyError):
        reg.get_service("MISSING-99")


def test_baseline_immutability_and_bounds_unchanged_after_fault():
    reg = ServiceRegistry()
    orig_bounds = reg.get_baseline_bounds("Compute")
    orig_alpha = reg.get_baseline_service("SVC-C01")

    reg.update_service_metrics("SVC-C01", latency=250.0, availability=90.0, operational_status=False)
    after_bounds = reg.get_baseline_bounds("Compute")
    after_alpha = reg.get_baseline_service("SVC-C01")

    assert after_bounds["latency"].max_value == orig_bounds["latency"].max_value
    assert after_bounds["latency"].min_value == orig_bounds["latency"].min_value
    assert after_alpha.latency == orig_alpha.latency
    assert after_alpha.operational_status is True

    # Mutating a returned copy must not affect internal state
    mut_copy = reg.get_service("SVC-C02")
    mut_copy.latency = 999.0
    assert reg.get_service("SVC-C02").latency != 999.0


def test_restore_and_reset_all():
    reg = ServiceRegistry()
    orig_lat = reg.get_service("SVC-C01").latency
    reg.update_service_metrics("SVC-C01", latency=180.0, operational_status=False)
    reg.update_service_metrics("SVC-S01", availability=95.0)

    restored = reg.restore_service("SVC-C01")
    assert restored.latency == orig_lat
    assert restored.operational_status is True
    assert reg.get_service("SVC-S01").availability == 95.0

    reg.reset_all()
    assert reg.get_service("SVC-S01").availability == 99.92


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        CloudService("BAD-1", "Bad", "Network", 10.0, 0.1, 99.0, 99.0)
    with pytest.raises(ValueError):
        CloudService("BAD-2", "Bad", "Compute", float("nan"), 0.1, 99.0, 99.0)
    with pytest.raises(ValueError):
        CloudService("BAD-3", "Bad", "Compute", -5.0, 0.1, 99.0, 99.0)
    with pytest.raises(ValueError):
        CloudService("BAD-4", "Bad", "Compute", 10.0, 0.1, 105.0, 99.0)


def test_empty_registry_handled():
    reg = ServiceRegistry([])
    assert reg.get_all_services() == []
    assert reg.get_baseline_bounds("Compute") == {}
