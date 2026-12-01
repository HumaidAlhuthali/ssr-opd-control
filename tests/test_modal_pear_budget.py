"""Budget accounting tests use fabricated provider evidence, never cloud calls."""

import copy
import importlib.util
import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def budget_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace())
    path = Path(__file__).parents[1] / "scripts/modal_pear_diagnostic.py"
    spec = importlib.util.spec_from_file_location("_modal_budget_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def evidence(budget_module, tmp_path):
    m = budget_module
    data = {"usage_ceiling_usd": 20, "reservation_ceiling_usd": 19.0, "entries": []}
    for index, amount in enumerate((1.5, .05, 1.5, 1.5)):
        data["entries"].append(dict(kind="cpu_build", reserved_usd=amount, created_unix=index))
    proof = dict(app_id=m.REPAIR_APP_ID, workspace="surajmvr14", queried_unix=time.time(),
                 rates=m.RECONCILIATION_CAPS.copy(), sandboxes={})
    for identifier, plan in m.CLOSED_SESSIONS.items():
        start = plan["created_unix"]
        data["entries"].append(dict(
            kind=plan["gpu"].lower() + "_sandbox_max_1800_seconds_including_overhead",
            reserved_usd=plan["original_reserved_usd"], created_unix=start,
        ))
        end = start + (440 if plan["never_scheduled"] else 724)
        local_path = tmp_path / plan["local_receipt"]
        m.save(local_path, dict(sandbox_id=identifier, terminated_unix=end, exit_code=137))
        task = dict(result=dict(status="GENERIC_STATUS_TERMINATED"))
        if not plan["never_scheduled"]:
            task.update(id="test-task", started_at=start + 16, finished_at=end + 8)
        proof["sandboxes"][identifier] = dict(
            provider=dict(
                id=identifier, app_id=m.REPAIR_APP_ID, created_at=start + .4, task_info=task,
                resource_info=dict(gpu_type=plan["gpu"], milli_cpu=dict(value=4000),
                                   milli_cpu_max=4000, memory_mb=dict(value=65536),
                                   memory_mb_max=65536),
            ),
            terminal_result=dict(result=dict(status="GENERIC_STATUS_TERMINATED"),
                                 metadata=dict(app_id=m.REPAIR_APP_ID)),
            local_receipt=dict(file=local_path.name, sha256=m.file_sha(local_path)),
            usage={} if plan["never_scheduled"] else dict(cost="1.37108866"),
        )
    data["entries"].extend([
        dict(kind="cpu_copy", reserved_usd=.05, created_unix=6),
        dict(kind="active_graph_b200", reserved_usd=5.0, created_unix=7),
    ])
    ledger, path = tmp_path / "budget.json", tmp_path / "provider-evidence.json"
    m.save(ledger, data)
    m.save(path, proof)
    return ledger, path, data, proof


def test_reconciliation_preserves_originals_and_allows_only_remaining_envelope(
    budget_module, evidence,
):
    m = budget_module
    ledger, path, original, _ = evidence
    assert m.encumbered_usd(original, ledger) == Decimal("18.85")
    result = m.reconcile_closed_sessions(path, ledger)
    after = json.loads(ledger.read_text())
    assert after["entries"] == original["entries"]
    assert result["encumbered_usd"] == "13.95"
    assert result["sha256"] == m.file_sha(result["receipt"])
    m.reserve("new_b200", 5.0, ledger)
    assert m.encumbered_usd(json.loads(ledger.read_text()), ledger) == Decimal("18.95")
    with pytest.raises(RuntimeError, match="cannot accommodate"):
        m.reserve("one_more", .1, ledger)
    with pytest.raises(RuntimeError, match="already been reconciled"):
        m.reconcile_closed_sessions(path, ledger)


@pytest.mark.parametrize("fault", [
    "active", "identity", "resources", "finished_late", "scheduled_h200",
    "rate", "reported_cost", "stale", "modified_local_receipt",
])
def test_invalid_or_active_evidence_cannot_release_budget(budget_module, evidence, fault):
    m = budget_module
    ledger, path, _, original = evidence
    before = ledger.read_bytes()
    proof = copy.deepcopy(original)
    h200, eager = list(proof["sandboxes"].values())
    if fault == "active":
        eager["provider"]["task_info"]["result"]["status"] = "GENERIC_STATUS_UNSPECIFIED"
    elif fault == "identity":
        eager["terminal_result"]["metadata"]["app_id"] = "another-app"
    elif fault == "resources":
        eager["provider"]["resource_info"]["milli_cpu_max"] = 8000
    elif fault == "finished_late":
        eager["provider"]["task_info"]["finished_at"] += 600
    elif fault == "scheduled_h200":
        h200["provider"]["task_info"]["id"] = "unexpected-task"
    elif fault == "rate":
        proof["rates"]["gpu_hour_cost_b200"] = "7.0"
    elif fault == "reported_cost":
        eager["usage"]["cost"] = "3.0"
    elif fault == "stale":
        proof["queried_unix"] -= 600
    else:
        (ledger.parent / eager["local_receipt"]["file"]).write_text("{}")
    m.save(path, proof)
    with pytest.raises(RuntimeError):
        m.reconcile_closed_sessions(path, ledger)
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("fault", ["receipt", "provider", "original_entry", "duplicate"])
def test_later_reservations_revalidate_all_reconciliation_evidence(
    budget_module, evidence, fault,
):
    m = budget_module
    ledger, path, _, _ = evidence
    result = m.reconcile_closed_sessions(path, ledger)
    data = json.loads(ledger.read_text())
    if fault == "receipt":
        Path(result["receipt"]).write_text("{}")
    elif fault == "provider":
        path.write_text("{}")
    elif fault == "original_entry":
        data["entries"][-1]["reserved_usd"] = .01
        m.save(ledger, data)
    else:
        data["reconciliations"] *= 2
        m.save(ledger, data)
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reserve("new_b200", 5, ledger)
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("amount", [True, float("nan"), float("inf"), -1, 0, 5.01])
def test_invalid_reservation_amounts_fail_without_ledger_mutation(budget_module, evidence, amount):
    ledger, _, _, _ = evidence
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        budget_module.reserve("invalid", amount, ledger)
    assert ledger.read_bytes() == before


@pytest.fixture
def second_evidence(budget_module, evidence):
    m = budget_module
    ledger, first_path, data, _ = evidence
    plans = list(m.CLOSED_SESSIONS_V2.items())
    graph = plans[0][1]
    data["entries"][-1] = dict(
        kind="b200_sandbox_max_1800_seconds_including_overhead", reserved_usd=5.0,
        created_unix=graph["created_unix"],
    )
    m.save(ledger, data)
    m.reconcile_closed_sessions(first_path, ledger)
    data = json.loads(ledger.read_text())
    data["entries"].append(dict(
        kind="b200_sandbox_max_1800_seconds_including_overhead", reserved_usd=5.0,
        created_unix=plans[1][1]["created_unix"],
    ))
    m.save(ledger, data)
    proof = dict(app_id=m.REPAIR_APP_ID, workspace="surajmvr14", queried_unix=time.time(),
                 rates=m.RECONCILIATION_CAPS.copy(), sandboxes={})
    for (identifier, plan), ended, cost in zip(plans, (
        1796103722.307754, 1796104569.9240232,
    ), ("2.69552114", "0.84959179"), strict=True):
        start = plan["created_unix"]
        local_path = ledger.parent / plan["local_receipt"]
        m.save(local_path, dict(sandbox_id=identifier, terminated_unix=ended))
        proof["sandboxes"][identifier] = dict(
            provider=dict(
                id=identifier, app_id=m.REPAIR_APP_ID, created_at=start + .4,
                task_info=dict(id="test-task", started_at=start + 60, finished_at=ended + 5,
                               result=dict(status="GENERIC_STATUS_TERMINATED")),
                resource_info=dict(gpu_type="B200", milli_cpu=dict(value=4000),
                                   milli_cpu_max=4000, memory_mb=dict(value=65536),
                                   memory_mb_max=65536),
            ),
            terminal_result=dict(result=dict(status="GENERIC_STATUS_TERMINATED"),
                                 metadata=dict(app_id=m.REPAIR_APP_ID)),
            local_receipt=dict(file=local_path.name, sha256=m.file_sha(local_path)),
            usage=dict(cost=cost),
        )
    path = ledger.parent / "provider-evidence-v2.json"
    m.save(path, proof)
    return ledger, path, data, proof


def test_second_audit_preserves_first_and_permits_one_short_session(
    budget_module, second_evidence,
):
    m = budget_module
    ledger, path, original, _ = second_evidence
    old_files = {p: p.read_bytes() for p in ledger.parent.glob("*.json") if p != ledger}
    assert m.encumbered_usd(original, ledger) == Decimal("18.95")
    result = m.reconcile_closed_sessions(path, ledger, version=2)
    after = json.loads(ledger.read_text())
    assert result["encumbered_usd"] == "15.40"
    assert after["entries"] == original["entries"]
    assert after["reconciliations"][:1] == original["reconciliations"]
    assert all(p.read_bytes() == contents for p, contents in old_files.items())
    with pytest.raises(RuntimeError, match="cannot accommodate"):
        m.reserve("b200_sandbox_max_1800_seconds_including_overhead", 5, ledger)
    m.reserve(*m.launch_envelope("B200", 1200), ledger)
    assert m.encumbered_usd(json.loads(ledger.read_text()), ledger) == Decimal("18.95")
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reserve(*m.launch_envelope("B200", 1200), ledger)
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("fault", [
    "active", "resources", "finished_late", "reported_cost", "stale", "prior_audit",
    "original_reservation", "wrong_local", "missing_sandbox", "compute_overrun",
])
def test_second_audit_fails_closed(budget_module, second_evidence, fault):
    m = budget_module
    ledger, path, data, original = second_evidence
    proof = copy.deepcopy(original)
    graph, probe = list(proof["sandboxes"].values())
    if fault == "active":
        probe["terminal_result"]["result"]["status"] = "GENERIC_STATUS_UNSPECIFIED"
    elif fault == "resources":
        graph["provider"]["resource_info"]["memory_mb_max"] = 131072
    elif fault == "finished_late":
        probe["provider"]["task_info"]["finished_at"] += 600
    elif fault == "reported_cost":
        probe["usage"]["cost"] = "2.01"
    elif fault == "stale":
        proof["queried_unix"] -= 600
    elif fault == "prior_audit":
        data["reconciliations"] = []
        m.save(ledger, data)
    elif fault == "original_reservation":
        data["entries"][-1]["reserved_usd"] = 4.5
        m.save(ledger, data)
    elif fault == "wrong_local":
        probe["local_receipt"] = graph["local_receipt"]
    elif fault == "missing_sandbox":
        proof["sandboxes"].pop(next(iter(proof["sandboxes"])))
    else:
        local_path = ledger.parent / probe["local_receipt"]["file"]
        local = json.loads(local_path.read_text())
        local["terminated_unix"] += 120
        m.save(local_path, local)
        probe["local_receipt"]["sha256"] = m.file_sha(local_path)
    m.save(path, proof)
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reconcile_closed_sessions(path, ledger, version=2)
    assert ledger.read_bytes() == before
    assert not (ledger.parent / "closed-session-reconciliation-v2.json").exists()


def test_second_receipt_remains_bound_to_first_receipt(budget_module, second_evidence):
    m = budget_module
    ledger, path, _, _ = second_evidence
    result = m.reconcile_closed_sessions(path, ledger, version=2)
    data = json.loads(ledger.read_text())
    receipt_path = Path(result["receipt"])
    receipt = json.loads(receipt_path.read_text())
    receipt["prior_reconciliations"] = []
    m.save(receipt_path, receipt)
    data["reconciliations"][-1]["sha256"] = m.file_sha(receipt_path)
    m.save(ledger, data)
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reserve(*m.launch_envelope("B200", 1200), ledger)
    assert ledger.read_bytes() == before


def test_short_launch_requires_both_audits(budget_module, evidence):
    m = budget_module
    ledger, path, _, _ = evidence
    m.reconcile_closed_sessions(path, ledger)
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError, match="Only one audited"):
        m.reserve(*m.launch_envelope("B200", 1200), ledger)
    assert ledger.read_bytes() == before


def test_snapshot_seals_probe_without_mutating_ledger_or_old_receipts(
    budget_module, second_evidence, monkeypatch,
):
    m = budget_module
    ledger, path, _, proof = second_evidence
    probe_path = ledger.parent / "session-probe-closed.json"
    current = ledger.parent / "session.json"
    current.write_bytes(probe_path.read_bytes())
    probe_path.unlink()
    old_files = {p: p.read_bytes() for p in ledger.parent.glob("*.json")}

    async def fetch(version, directory):
        assert version == 2 and directory == ledger.parent
        assert probe_path.exists()
        return proof

    monkeypatch.setattr(m, "provider_reconciliation_evidence", fetch)
    output = path.with_name("fresh-v2-evidence.json")
    result = m.snapshot_reconciliation_evidence(output, ledger)
    assert result["ledger_changed"] is False
    assert json.loads(probe_path.read_text()) == json.loads(current.read_text())
    assert all(p.read_bytes() == contents for p, contents in old_files.items())
    with pytest.raises(RuntimeError, match="new evidence file"):
        m.snapshot_reconciliation_evidence(output, ledger)


@pytest.mark.parametrize("gpu,timeout,amount", [("B200", 1200, 3.55), ("B200", 1800, 5.0),
                                                ("H200", 1800, 4.25)])
def test_launch_dispatches_only_reserved_hard_timeout(
    budget_module, tmp_path, monkeypatch, gpu, timeout, amount,
):
    m = budget_module
    monkeypatch.setattr(m, "RUN", tmp_path)
    monkeypatch.setattr(m, "workspace_info", lambda: None)
    calls = []

    def reserve(kind, value):
        calls.append(("reserve", kind, value))

    def create(*args, **kwargs):
        assert calls == [("reserve", *m.launch_envelope(gpu, timeout))]
        calls.append(("create", kwargs))
        return SimpleNamespace(object_id="test-sandbox", tunnels=lambda: {
            8000: SimpleNamespace(url="https://example.invalid"),
        })

    monkeypatch.setattr(m, "reserve", reserve)
    m.modal.App = SimpleNamespace(lookup=lambda *a, **kw: object())
    m.modal.Image = SimpleNamespace(from_id=lambda value: value)
    m.modal.Secret = SimpleNamespace(from_dict=lambda value: object())
    m.modal.Sandbox = SimpleNamespace(create=create)
    m.save(tmp_path / "image.json", dict(
        registry=m.REGISTRY, revision=m.REVISION, image_id="test-image",
        server_source_sha256=m.file_sha(m.ROOT / "scripts/serve_pear_modal.py"),
    ))
    argv = ["test", "launch", "--gpu", gpu]
    if timeout != 1800:
        argv += ["--timeout-seconds", str(timeout)]
    monkeypatch.setattr(sys, "argv", argv)
    m.main()
    assert calls[0][2] == amount
    assert calls[1][1]["timeout"] == timeout
    assert calls[1][1]["cpu"] == (4, 4)
    assert calls[1][1]["memory"] == (65536, 65536)
    session = json.loads((tmp_path / "session.json").read_text())
    assert session["hard_timeout_seconds"] == timeout
    assert session["conservative_local_deadline_unix"] == session["created_unix"] + timeout


@pytest.mark.parametrize("gpu,timeout", [("H200", 1200), ("B200", 1201), ("B200", 3600)])
def test_unsupported_launch_envelopes_rejected(budget_module, gpu, timeout):
    with pytest.raises(RuntimeError, match="Only 1800-second"):
        budget_module.launch_envelope(gpu, timeout)


@pytest.fixture
def third_evidence(budget_module, second_evidence):
    m = budget_module
    ledger, path, _, _ = second_evidence
    m.reconcile_closed_sessions(path, ledger, version=2)
    data = json.loads(ledger.read_text())
    latest_id = "sb-4m2IqP6nMWSMMxG2uQl1sw"
    latest = m.CLOSED_SESSIONS_V3[latest_id]
    data["entries"].append(dict(
        kind=m.SHORT_LAUNCH_KIND, reserved_usd=3.55, created_unix=latest["created_unix"],
    ))
    m.save(ledger, data)
    proof = dict(app_id=m.REPAIR_APP_ID, workspace="surajmvr14", queried_unix=time.time(),
                 rates=m.RECONCILIATION_CAPS.copy(), sandboxes={})
    for name in ("provider-evidence.json", "provider-evidence-v2.json"):
        old = json.loads((ledger.parent / name).read_text())
        proof["sandboxes"].update({k: v for k, v in old["sandboxes"].items()
                                    if k in m.CLOSED_SESSIONS_V3})
    local = ledger.parent / latest["local_receipt"]
    m.save(local, dict(sandbox_id=latest_id, terminated_unix=1796108108.130034))
    proof["sandboxes"][latest_id] = dict(
        provider=dict(
            id=latest_id, app_id=m.REPAIR_APP_ID, created_at=1796107380.785834,
            task_info=dict(id="test-latest", started_at=1796107389.736845,
                           finished_at=1796108114.027051,
                           result=dict(status="GENERIC_STATUS_TERMINATED")),
            resource_info=dict(gpu_type="B200", milli_cpu=dict(value=4000),
                               milli_cpu_max=4000, memory_mb=dict(value=65536),
                               memory_mb_max=65536),
        ),
        terminal_result=dict(result=dict(status="GENERIC_STATUS_TERMINATED"),
                             metadata=dict(app_id=m.REPAIR_APP_ID)),
        local_receipt=dict(file=local.name, sha256=m.file_sha(local)),
        usage=dict(cost="1.38315669"),
    )
    path = ledger.parent / "provider-evidence-v3.json"
    m.save(path, proof)
    return ledger, path, data, proof


def test_terminal_audit_preserves_cpu_and_old_audits_and_allows_one_more_20_minutes(
    budget_module, third_evidence,
):
    m = budget_module
    ledger, path, original, _ = third_evidence
    old = {p: p.read_bytes() for p in ledger.parent.glob("*.json") if p != ledger}
    assert m.encumbered_usd(original, ledger) == Decimal("18.95")
    result = m.reconcile_closed_sessions(path, ledger, version=3)
    after = json.loads(ledger.read_text())
    assert after["entries"] == original["entries"]
    assert after["reconciliations"][:2] == original["reconciliations"]
    assert all(p.read_bytes() == data for p, data in old.items())
    assert result["encumbered_usd"] == "15.05"
    receipt = json.loads(Path(result["receipt"]).read_text())
    assert receipt["window_end"] == "provider_confirmed_task_finished_at"
    assert receipt["grace_seconds"] == 60
    with pytest.raises(RuntimeError, match="cannot accommodate"):
        m.reserve(*m.launch_envelope("B200", 1800), ledger)
    m.reserve(*m.launch_envelope("B200", 1200), ledger)
    assert m.encumbered_usd(json.loads(ledger.read_text()), ledger) == Decimal("18.60")
    with pytest.raises(RuntimeError):
        m.reserve(*m.launch_envelope("B200", 1200), ledger)


@pytest.fixture
def fourth_evidence(budget_module, third_evidence):
    m = budget_module
    ledger, path, _, _ = third_evidence
    m.reconcile_closed_sessions(path, ledger, version=3)
    data = json.loads(ledger.read_text())
    identifier = "sb-vaSWWNj3M7UZveEaNCr69u"
    plan = m.CLOSED_SESSIONS_V4[identifier]
    # Actual immutable reservation precedes the separately recorded launch clock.
    # Do not derive this identity from the plan: that would hide a wrong plan pin.
    data["entries"].append(dict(kind=m.SHORT_LAUNCH_KIND, reserved_usd=3.55,
                                created_unix=1796111988.6939259))
    m.save(ledger, data)
    proof = dict(app_id=m.REPAIR_APP_ID, workspace="surajmvr14", queried_unix=time.time(),
                 rates=m.RECONCILIATION_CAPS.copy(), sandboxes={})
    old = json.loads((ledger.parent / "provider-evidence.json").read_text())
    h200 = "sb-MuNg6SsOzBXSIiH9XbRpH8"
    proof["sandboxes"][h200] = old["sandboxes"][h200]
    local = ledger.parent / plan["local_receipt"]
    m.save(local, dict(sandbox_id=identifier, created_unix=1796111988.6956959,
                       terminated_unix=1796113177.297485))
    proof["sandboxes"][identifier] = dict(
        provider=dict(
            id=identifier, app_id=m.REPAIR_APP_ID, created_at=1796111989.017671,
            task_info=dict(id="test-last", started_at=1796112023.230937,
                           finished_at=1796113184.791187,
                           result=dict(status="GENERIC_STATUS_TERMINATED")),
            resource_info=dict(gpu_type="B200", milli_cpu=dict(value=4000),
                               milli_cpu_max=4000, memory_mb=dict(value=65536),
                               memory_mb_max=65536)),
        terminal_result=dict(result=dict(status="GENERIC_STATUS_TERMINATED"),
                             metadata=dict(app_id=m.REPAIR_APP_ID)),
        local_receipt=dict(file=local.name, sha256=m.file_sha(local)), usage={})
    path = ledger.parent / "provider-evidence-v4.json"
    m.save(path, proof)
    return ledger, path, data, proof


def test_v4_preserves_original_holds_and_fits_one_absolute480_window(
    budget_module, fourth_evidence,
):
    m = budget_module
    ledger, evidence, original, _ = fourth_evidence
    old = {p: p.read_bytes() for p in ledger.parent.glob("*.json") if p != ledger}
    assert m.encumbered_usd(original, ledger) == Decimal("18.60")
    result = m.reconcile_closed_sessions(evidence, ledger, version=4)
    after = json.loads(ledger.read_text())
    assert result["encumbered_usd"] == "17.55"
    assert after["entries"] == original["entries"]
    assert after["reconciliations"][:3] == original["reconciliations"]
    assert all(path.read_bytes() == contents for path, contents in old.items())
    m.reserve(m.PRECISION_LAUNCH_KIND, 1.45, ledger)
    assert m.encumbered_usd(json.loads(ledger.read_text()), ledger) == Decimal("19.00")
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reserve(m.PRECISION_LAUNCH_KIND, 1.45, ledger)
    assert ledger.read_bytes() == before


def test_v4_matches_actual_reservation_float_not_later_session_clock(
    budget_module, fourth_evidence,
):
    m = budget_module
    ledger, evidence, original, proof = fourth_evidence
    identifier = "sb-vaSWWNj3M7UZveEaNCr69u"
    plan = m.CLOSED_SESSIONS_V4[identifier]
    local = json.loads((ledger.parent / plan["local_receipt"]).read_text())
    assert original["entries"][-1]["created_unix"] == plan["created_unix"] == 1796111988.6939259
    assert local["created_unix"] == 1796111988.6956959
    assert Decimal(str(local["created_unix"])) - Decimal(str(plan["created_unix"])) == (
        Decimal(".0017700"))
    assert proof["sandboxes"][identifier]["provider"]["created_at"] >= plan["created_unix"]
    assert m.reconcile_closed_sessions(evidence, ledger, version=4)["encumbered_usd"] == "17.55"


@pytest.mark.parametrize("failure", ["h200_late", "b200_late", "scheduled_h200", "rate", "stale",
                                     "reported_over", "prior_changed"])
def test_v4_requires_both_closed_cost_bounds_and_preserved_egress(
    budget_module, fourth_evidence, failure,
):
    m = budget_module
    ledger, path, _, proof = fourth_evidence
    h200, b200 = proof["sandboxes"].values()
    if failure == "h200_late":
        local = ledger.parent / h200["local_receipt"]["file"]
        value = json.loads(local.read_text())
        value["terminated_unix"] += 20
        m.save(local, value)
        h200["local_receipt"]["sha256"] = m.file_sha(local)
    elif failure == "b200_late":
        # Fits3.00 without egress, exceeds it once the mandatory.05 is retained.
        b200["provider"]["task_info"]["finished_at"] += 25
    elif failure == "scheduled_h200":
        h200["provider"]["task_info"]["id"] = "unexpected"
    elif failure == "rate":
        proof["rates"]["gpu_hour_cost_b200"] = "6.251"
    elif failure == "stale":
        proof["queried_unix"] -= 600
    elif failure == "reported_over":
        b200["usage"]["cost"] = "3.01"
    else:
        (ledger.parent / "closed-session-reconciliation-v2.json").write_text("{}")
    m.save(path, proof)
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reconcile_closed_sessions(path, ledger, version=4)
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("fault", [
    "task_active", "wait_active", "missing_finished", "future_finished", "compute_overrun",
    "resource_change", "wrong_app", "reported_cost", "missing_session", "rate", "stale",
    "old_proof_changed", "wrong_latest_reservation",
])
def test_terminal_audit_rejects_incomplete_or_excess_evidence(
    budget_module, third_evidence, fault,
):
    m = budget_module
    ledger, path, data, proof = third_evidence
    item = proof["sandboxes"]["sb-4m2IqP6nMWSMMxG2uQl1sw"]
    task = item["provider"]["task_info"]
    if fault == "task_active":
        task["result"]["status"] = "GENERIC_STATUS_UNSPECIFIED"
    elif fault == "wait_active":
        item["terminal_result"]["result"]["status"] = "GENERIC_STATUS_UNSPECIFIED"
    elif fault == "missing_finished":
        task.pop("finished_at")
    elif fault == "future_finished":
        task["finished_at"] = proof["queried_unix"] + 1
    elif fault == "compute_overrun":
        task["finished_at"] += 60  # Still inside old request+300, beyond new reserve.
    elif fault == "resource_change":
        item["provider"]["resource_info"]["memory_mb_max"] += 1
    elif fault == "wrong_app":
        item["terminal_result"]["metadata"]["app_id"] = "different-app"
    elif fault == "reported_cost":
        item["usage"]["cost"] = "1.91"
    elif fault == "missing_session":
        proof["sandboxes"].pop("sb-id9rXFKBXJQtUuX3wKYPfw")
    elif fault == "rate":
        proof["rates"]["gpu_hour_cost_b200"] = "6.26"
    elif fault == "stale":
        proof["queried_unix"] -= 600
    elif fault == "old_proof_changed":
        (ledger.parent / "provider-evidence-v2.json").write_text("{}")
    else:
        data["entries"][-1]["created_unix"] += 1
        m.save(ledger, data)
    m.save(path, proof)
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError):
        m.reconcile_closed_sessions(path, ledger, version=3)
    assert ledger.read_bytes() == before
    assert not (ledger.parent / "closed-session-reconciliation-v3.json").exists()


def test_third_snapshot_seals_latest_and_leaves_ledger_unchanged(
    budget_module, third_evidence, monkeypatch,
):
    m = budget_module
    ledger, path, _, proof = third_evidence
    latest = ledger.parent / "session-multiround-01-closed.json"
    current = ledger.parent / "session.json"
    current.write_bytes(latest.read_bytes())
    latest.unlink()
    old = {p: p.read_bytes() for p in ledger.parent.glob("*.json")}

    async def fetch(version, directory):
        assert version == 3 and directory == ledger.parent and latest.exists()
        return proof

    monkeypatch.setattr(m, "provider_reconciliation_evidence", fetch)
    result = m.snapshot_reconciliation_evidence(path.with_name("new-v3.json"), ledger, version=3)
    assert result["ledger_changed"] is False
    assert latest.read_bytes() == current.read_bytes()
    assert all(p.read_bytes() == value for p, value in old.items())
