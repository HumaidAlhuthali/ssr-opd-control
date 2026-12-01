import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def usage():
    path = Path(__file__).parents[1] / "scripts/collect_modal_usage.py"
    spec = importlib.util.spec_from_file_location("_usage_receipt_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_subtotal_uses_disjoint_hour_windows_and_never_adds_lifetime_statistics(usage):
    inventory = {"sb-test": {"gpu_type": "B200"}}
    records = {"sb-test": {
        "terminal_status": "GENERIC_STATUS_TERMINATED",
        "non_additive_lifetime_statistics": {"cost": "100.00"},
        "current_partial_hour": {"cost": "2.25"},
    }}
    result = usage.summarize(inventory, {"sb-test"}, records, [{"cost": "5.10"}], True)
    assert result["reported_nonoverlapping_subtotal_usd"] == "7.35"
    assert result["all_task_gpus_confirmed_closed"]
    assert not result["final_invoice_verified"]


@pytest.mark.parametrize("problem", ["missing", "active", "unknown", "inventory_incomplete"])
def test_gpu_closeout_fails_closed_for_incomplete_terminal_evidence(usage, problem):
    inventory = {"sb-test": {"gpu_type": "B200"}}
    expected = {"sb-test"}
    records = {"sb-test": {"terminal_status": "GENERIC_STATUS_TERMINATED"}}
    if problem == "missing":
        expected.add("sb-new-session")
    elif problem == "active":
        records["sb-test"]["terminal_status"] = "GENERIC_STATUS_UNSPECIFIED"
    elif problem == "unknown":
        records["sb-test"] = {"terminal_error": "TimeoutError"}
    result = usage.summarize(
        inventory, expected, records, [], problem != "inventory_incomplete",
    )
    assert not result["all_task_gpus_confirmed_closed"]


def test_missing_cost_remains_absent_not_a_recorded_zero(usage):
    result = usage.summarize(
        {"sb-test": {"gpu_type": "H200"}}, {"sb-test"},
        {"sb-test": {"terminal_status": "GENERIC_STATUS_TERMINATED",
                     "current_partial_hour": {}, "non_additive_lifetime_statistics": {}}},
        [], True,
    )
    assert result["current_partial_hour_sandboxes_with_cost"] == 0
    assert result["completed_hour_rows"] == 0
    assert not result["final_invoice_verified"]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-0.01"])
def test_invalid_provider_cost_cannot_form_a_subtotal(usage, value):
    with pytest.raises(ValueError, match="Invalid provider-reported cost"):
        usage.reported_sum([{"cost": value}])
