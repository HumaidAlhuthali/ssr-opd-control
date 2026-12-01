"""Fabricated Modal lifecycle only: no SDK dispatch, resource allocation or real ledger writes."""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_modal_pear_budget import budget_module as budget_module
from test_modal_pear_budget import evidence as evidence
from test_modal_pear_budget import fourth_evidence as fourth_evidence
from test_modal_pear_budget import second_evidence as second_evidence
from test_modal_pear_budget import third_evidence as third_evidence


@pytest.fixture
def precision(budget_module, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal_pear_diagnostic", budget_module)
    path = Path(__file__).parents[1] / "scripts/modal_pear_precision.py"
    spec = importlib.util.spec_from_file_location("_precision_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def args(precision, fourth_evidence):
    m = precision
    ledger, evidence, _, _ = fourth_evidence
    image = ledger.parent / "image.json"
    m.budget.save(image, dict(image_id=m.IMAGE_ID, registry=m.budget.REGISTRY,
                             model_id=m.budget.MODEL, revision=m.budget.REVISION,
                             server_source_sha256=m.SERVER_SHA))
    return SimpleNamespace(ledger=ledger, evidence=evidence, image_record=image,
                           server_source=m.budget.ROOT / "scripts/serve_pear_modal.py",
                           output=ledger.parent / "precision")


def test_plan_is_read_only_and_exactly_covers_all_600_resource_seconds(precision, args):
    before = {p: p.read_bytes() for p in args.ledger.parent.glob("*.json")}
    result = precision.plan(args.ledger, args.image_record, args.server_source)
    assert result["current_reserved_usd"] == "18.60" and result["reconciliation_v4_required"]
    assert result["post_reconciliation_base_usd"] == "17.55"
    assert Decimal(result["unrounded_envelope_usd"]) == Decimal("1.4434")
    assert result["reserve_usd"] == "1.45" and result["projected_reserved_usd"] == "19.00"
    assert result["absolute_lifetime_seconds"] == 480
    assert result["resource_cleanup_grace_seconds"] == 120
    assert result["startup_inside_deadline"] and not result["image_build_allowed"]
    assert not result["provider_egress_cap_enforced"]
    assert result["egress_allowance_assumption_gib"] == 1
    assert all(path.read_bytes() == content for path, content in before.items())
    with pytest.raises(RuntimeError, match="reconciliation before launch"):
        precision.launch(args)
    assert not args.output.exists()


@pytest.mark.parametrize("fault", ["image", "server", "revision"])
def test_wrong_cached_image_or_server_never_reaches_create(precision, args, fault):
    value = json.loads(args.image_record.read_text())
    key = {"image": "image_id", "server": "server_source_sha256", "revision": "revision"}[fault]
    value[key] = "bad"
    precision.budget.save(args.image_record, value)
    with pytest.raises(RuntimeError, match="exact existing reviewed"):
        precision.plan(args.ledger, args.image_record, args.server_source)


@pytest.mark.parametrize("missing", [False, True])
def test_cached_image_has_no_build_fallback(precision, monkeypatch, missing):
    calls = []

    async def lookup(identifier):
        calls.append(identifier)
        if missing:
            raise RuntimeError("cached image unavailable")
        return SimpleNamespace(object_id=identifier)

    monkeypatch.setattr(precision.modal, "Image", SimpleNamespace(
        from_id=SimpleNamespace(aio=lookup)), raising=False)
    if missing:
        with pytest.raises(RuntimeError, match="unavailable"):
            asyncio.run(precision.Provider().cached_image())
    else:
        assert asyncio.run(precision.Provider().cached_image()).object_id == precision.IMAGE_ID
    assert calls == [precision.IMAGE_ID]  # No build/image extension API exists in this fake.


def test_actual_create_arguments_have_absolute_remote_guard_and_exact_caps(precision, monkeypatch):
    calls = []

    async def create(*command, **kwargs):
        calls.append((command, kwargs))
        return object()

    monkeypatch.setattr(precision.modal, "Sandbox", SimpleNamespace(
        create=SimpleNamespace(aio=create)), raising=False)
    monkeypatch.setattr(precision.modal, "Secret", SimpleNamespace(from_dict=lambda value: value),
                        raising=False)
    provider = precision.Provider()
    provider.app, provider.image = object(), object()
    receipt = dict(nonce="a" * 32, deadline_unix=1480.)
    asyncio.run(provider.create(receipt, "unit-secret"))
    command, kwargs = calls[0]
    assert command == ("python", "-c", precision.REMOTE_GUARD)
    assert kwargs["name"] == "opd-precision-" + receipt["nonce"]
    assert kwargs["tags"] == precision.tags(receipt["nonce"])
    assert kwargs["timeout"] == 480 and kwargs["cpu"] == (4, 4)
    assert kwargs["memory"] == (65536, 65536) and kwargs["gpu"] == "B200"
    assert kwargs["image"] is provider.image
    assert kwargs["env"]["PEAR_ABSOLUTE_DEADLINE_UNIX"] == "1480.0"
    assert kwargs["env"]["PEAR_SERVER_SHA256"] == precision.SERVER_SHA
    assert "unit-secret" not in str(kwargs["env"])
    assert not set(kwargs).intersection({"volumes", "network_file_systems"})


@pytest.mark.parametrize("case", ["expired", "wrong_source", "deadline"])
def test_container_guard_rejects_changed_source_and_bounds_entire_server_group(
    precision, tmp_path, case,
):
    server = tmp_path / "server.py"
    pidfile = tmp_path / "pid"
    server.write_text("import os,time,pathlib\npathlib.Path(%r).write_text(str(os.getpid()))\n"
                      "time.sleep(30)\n" % str(pidfile))
    guard = precision.REMOTE_GUARD.replace("/opt/serve_pear_modal.py", str(server))
    environment = dict(os.environ, PEAR_SERVER_SHA256=("0" * 64 if case == "wrong_source"
                        else precision.budget.file_sha(server)),
                       PEAR_ABSOLUTE_DEADLINE_UNIX=str(time.time() + (
                           -1 if case == "expired" else .3)))
    result = subprocess.run([sys.executable, "-c", guard], env=environment,
                             capture_output=True, timeout=5)
    assert result.returncode == (1 if case == "wrong_source" else 124)
    if case == "deadline":
        assert pidfile.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(int(pidfile.read_text()), 0)
    else:
        assert not pidfile.exists()


@pytest.mark.parametrize("failure", ["accepted_create_error", "late_create", "late_tunnel"])
def test_ambiguous_or_late_creation_consumes_startup_clock_and_is_cleaned(
    precision, tmp_path, failure,
):
    clock = [100.]
    stopped, alive, tunnels = [], [], []
    receipt = dict(nonce="b" * 32, deadline_unix=580.)
    (tmp_path / "api-key").write_text("unit-key")

    async def tunnel():
        tunnels.append(True)
        if failure == "late_tunnel":
            clock[0] = 581.
        return {8000: SimpleNamespace(url="https://unit.invalid")}

    sandbox = SimpleNamespace(object_id="owned", tunnels=SimpleNamespace(aio=tunnel))

    class FakeProvider:
        async def preflight(self):
            clock[0] += 50
            return {}

        async def create(self, received, key):
            assert received is receipt and key == "unit-key"
            alive.append(sandbox)
            if failure == "accepted_create_error":
                raise RuntimeError("create accepted but client lost response")
            clock[0] = 581. if failure == "late_create" else 579.
            return sandbox

        async def owned(self, nonce):
            assert nonce == receipt["nonce"]
            return list(alive)

        async def stop(self, item):
            assert item is sandbox
            stopped.append(item.object_id)
            alive.remove(item)

    provider = FakeProvider()
    with pytest.raises((RuntimeError, TimeoutError)):
        asyncio.run(precision.run_worker(provider, receipt, tmp_path, now=lambda: clock[0]))
    assert not (tmp_path / "session.json").exists()
    assert not tunnels or failure == "late_tunnel"
    cleanup_clock = [0.]

    async def sleep(seconds):
        cleanup_clock[0] += seconds

    result = asyncio.run(precision.cleanup_owned(
        provider, receipt, now=lambda: cleanup_clock[0], sleep=sleep))
    assert result["cleanup_confirmed"] and stopped == ["owned"] and not alive
    assert cleanup_clock[0] == 120.


def test_cleanup_catches_late_owner_and_never_touches_other_nonce(precision):
    clock, stopped = [0.], []
    sandbox = SimpleNamespace(object_id="late-owned")

    class FakeProvider:
        async def owned(self, nonce):
            assert nonce == "c" * 32
            return [sandbox] if clock[0] >= 40 and not stopped else []

        async def stop(self, item):
            stopped.append(item.object_id)

    async def sleep(seconds):
        clock[0] += seconds

    result = asyncio.run(precision.cleanup_owned(
        FakeProvider(), dict(nonce="c" * 32), now=lambda: clock[0], sleep=sleep))
    assert stopped == ["late-owned"] and result["cleanup_confirmed"] and clock[0] == 120.


@pytest.mark.parametrize("foreign", ["app", "nonce"])
def test_provider_refuses_foreign_resource_before_termination(precision, monkeypatch, foreign):
    async def get_tags():
        return precision.tags("d" * 32 if foreign == "nonce" else "c" * 32)

    sandbox = SimpleNamespace(
        _app_id="other" if foreign == "app" else precision.budget.REPAIR_APP_ID,
        get_tags=SimpleNamespace(aio=get_tags))

    async def owned(**kwargs):
        assert kwargs == dict(app_id=precision.budget.REPAIR_APP_ID, tags=precision.tags("c" * 32))
        yield sandbox

    monkeypatch.setattr(precision.modal, "Sandbox", SimpleNamespace(
        list=SimpleNamespace(aio=owned)), raising=False)
    with pytest.raises(RuntimeError, match="outside exact nonce/app ownership"):
        asyncio.run(precision.Provider().owned("c" * 32))


@pytest.mark.parametrize("failure", ["deadline", "process_create", "worker_error"])
def test_supervisor_reserves_once_and_always_closes_owned_resources(
    precision, args, monkeypatch, failure,
):
    precision.budget.reconcile_closed_sessions(args.evidence, args.ledger, version=4)
    events = []

    class Process:
        pid = 123456789
        running = True

        def wait(self, timeout=None):
            if timeout is not None:
                assert 0 < timeout <= 480
                if failure == "deadline":
                    raise subprocess.TimeoutExpired("unit", timeout)
                self.running = False
                return 2
            self.running = False
            return -9

        def poll(self):
            return None if self.running else 2

    def popen(*a, **kw):
        assert kw["start_new_session"] is True
        data = json.loads(args.ledger.read_text())
        assert precision.budget.encumbered_usd(data, args.ledger) == Decimal("19.00")
        events.append("create_worker")
        if failure == "process_create":
            raise RuntimeError("unit process creation failure")
        return Process()

    async def cleanup(provider, receipt):
        assert receipt["deadline_unix"] - receipt["started_unix"] == 480
        events.append("cleanup")
        return dict(cleanup_confirmed=True, owned_sandboxes_stopped=[])

    monkeypatch.setattr(precision.subprocess, "Popen", popen)
    monkeypatch.setattr(precision.os, "killpg", lambda *a: events.append("kill_worker"))
    monkeypatch.setattr(precision, "cleanup_owned", cleanup)
    if failure == "process_create":
        with pytest.raises(RuntimeError, match="process creation"):
            precision.launch(args)
    elif failure == "worker_error":
        with pytest.raises(RuntimeError, match="worker failed"):
            precision.launch(args)
    else:
        precision.launch(args)
    assert events[0] == "create_worker" and events[-1] == "cleanup"
    assert ("kill_worker" in events) == (failure == "deadline")
    closed = json.loads((args.output / "closed.json").read_text())
    assert closed["cleanup_confirmed"] and not closed["ledger_refunded"]
    assert (args.output / "api-key").stat().st_mode & 0o777 == 0o600
    with pytest.raises(RuntimeError, match="already consumed"):
        precision.launch(args)
