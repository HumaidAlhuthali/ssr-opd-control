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
    monkeypatch.setattr(module.modal, "__version__", "1.6.4", raising=False)
    # These lifecycle unit tests have a fabricated SDK. Real SDK loop ownership is
    # exercised separately in an isolated installed-SDK subprocess below.
    monkeypatch.setattr(module, "run_on_sdk_loop",
                        lambda function, *a, **kw: asyncio.run(function(*a, **kw)))
    return module


def api_with_client(client, **kwargs):
    async def from_env():
        return client

    return SimpleNamespace(Client=SimpleNamespace(from_env=from_env), **kwargs)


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

    async def lookup(request):
        calls.append(request.image_id)
        if missing:
            raise RuntimeError("cached image unavailable")
        return SimpleNamespace(image_id=request.image_id, metadata={})

    client = SimpleNamespace(_stub=SimpleNamespace(ImageFromId=lookup))
    api = api_with_client(client, proto=SimpleNamespace(ImageFromIdRequest=SimpleNamespace),
        Image=SimpleNamespace(_new_hydrated=lambda image_id, c, md:
                              SimpleNamespace(object_id=image_id)))
    if missing:
        with pytest.raises(RuntimeError, match="unavailable"):
            asyncio.run(precision.Provider(api).cached_image())
    else:
        assert asyncio.run(precision.Provider(api).cached_image()).object_id == precision.IMAGE_ID
    assert calls == [precision.IMAGE_ID]  # No build/image extension API exists in this fake.


def test_actual_create_arguments_have_absolute_remote_guard_and_exact_caps(precision, monkeypatch):
    calls = []

    async def create(*command, **kwargs):
        calls.append((command, kwargs))
        return object()

    client = object()
    provider = precision.Provider(api_with_client(client, Sandbox=SimpleNamespace(create=create),
        Secret=SimpleNamespace(from_dict=lambda value: value)))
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
    assert kwargs["client"] is client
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

        async def tunnels(self, received):
            assert received is sandbox
            return await tunnel()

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
        get_tags=get_tags)

    client = object()

    async def owned(**kwargs):
        assert kwargs == dict(app_id=precision.budget.REPAIR_APP_ID,
                              tags=precision.tags("c" * 32), client=client)
        yield sandbox

    with pytest.raises(RuntimeError, match="outside exact nonce/app ownership"):
        asyncio.run(precision.Provider(api_with_client(
            client, Sandbox=SimpleNamespace(list=owned))).owned("c" * 32))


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


def test_raw_provider_uses_one_client_and_loop_for_every_rpc(precision):
    events, origin = [], []
    client = SimpleNamespace()

    def check(name, supplied=client):
        assert supplied is client
        loop = asyncio.get_running_loop()
        if not origin:
            origin.append(loop)
        assert loop is origin[0]
        events.append(name)

    async def from_env():
        check('client')
        return client

    async def hydrate():
        check('workspace')

    async def rates():
        check('rates')
        return precision.budget.RECONCILIATION_CAPS

    def workspace(*, client):
        check('workspace_factory', client)
        return SimpleNamespace(name='surajmvr14', hydrate=hydrate,
                               billing=SimpleNamespace(rates=rates))

    async def lookup(name, *, create_if_missing, client):
        check('app', client)
        assert name == precision.budget.REPAIR_APP_ID and create_if_missing is False
        return SimpleNamespace(app_id=name)

    async def image(request):
        check('image')
        assert request.image_id == precision.IMAGE_ID
        return SimpleNamespace(image_id=request.image_id, metadata={})

    async def inventory(**kwargs):
        check('inventory', kwargs['client'])
        assert kwargs['app_id'] == precision.budget.REPAIR_APP_ID
        if kwargs.get('tags'):
            yield sandbox

    async def get_tags():
        check('tags')
        return precision.tags('b' * 32)

    async def stop(*, wait):
        check('stop')
        assert wait

    async def tunnels():
        check('tunnels')
        return {}

    sandbox = SimpleNamespace(_app_id=precision.budget.REPAIR_APP_ID, get_tags=get_tags,
                              terminate=stop, tunnels=tunnels)

    async def create(*args, **kwargs):
        check('create', kwargs['client'])
        return sandbox

    client._stub = SimpleNamespace(ImageFromId=image)
    api = SimpleNamespace(Client=SimpleNamespace(from_env=from_env),
        Workspace=SimpleNamespace(from_context=workspace), App=SimpleNamespace(lookup=lookup),
        Image=SimpleNamespace(_new_hydrated=lambda id, c, m: SimpleNamespace(object_id=id)),
        Sandbox=SimpleNamespace(list=inventory, create=create),
        Secret=SimpleNamespace(from_dict=lambda value: value),
        proto=SimpleNamespace(ImageFromIdRequest=SimpleNamespace))
    provider = precision.Provider(api)

    async def scenario():
        await provider.preflight()
        assert await provider.create(dict(nonce='b' * 32, deadline_unix=1480), 'key') is sandbox
        assert await provider.owned('b' * 32) == [sandbox]
        await provider.tunnels(sandbox)
        await provider.stop(sandbox)

    asyncio.run(scenario())
    assert events.count('client') == 1
    assert {'app', 'image', 'create', 'tags', 'stop', 'tunnels'} <= set(events)
    with pytest.raises(RuntimeError, match='cross asynchronous event loops'):
        asyncio.run(provider.connect())


@pytest.fixture
def retry_args(precision, args, monkeypatch):
    m = precision
    m.budget.reconcile_closed_sessions(args.evidence, args.ledger, version=4)
    reviewed = m.plan(args.ledger, args.image_record, args.server_source)
    entry = m.budget.reserve(m.budget.PRECISION_LAUNCH_KIND, 1.45, args.ledger)
    args.previous = args.ledger.parent / 'failed-attempt'
    args.previous.mkdir()
    started = time.time() - 1000
    reviewed['launcher_sha256'] = m.NO_CREATE_SOURCE
    reviewed['budget_module_sha256'] = m.NO_CREATE_BUDGET_SOURCE
    old = dict(kind=m.KIND, nonce='f' * 32, started_unix=started,
               deadline_unix=started + 480, ledger=str(args.ledger.resolve()),
               reservation=entry, plan=reviewed)
    m.budget.save(args.previous / 'launch.json', old)
    m.budget.save(args.previous / 'closed.json', dict(nonce=old['nonce'], worker_exit_code=1,
        cleanup_confirmed=True, errors=[], owned_sandboxes_stopped=[], scans=59,
        closed_unix=started + 150))
    (args.previous / 'worker.log').write_text('fabricated preflight-only timeout fixture')
    monkeypatch.setattr(m, 'NO_CREATE_PINS', {
        name: m.budget.file_sha(args.previous / name) for name in m.NO_CREATE_PINS})
    return args


def test_retry_keeps_ledger_and_original_evidence_exact_and_cannot_repeat(
    precision, retry_args, monkeypatch,
):
    m, args = precision, retry_args
    ledger_before = args.ledger.read_bytes()
    evidence_before = {p.name: p.read_bytes() for p in args.previous.iterdir()}
    calls = []

    def supervise(output, receipt):
        m.validate_worker_receipt(receipt, output)
        calls.append(receipt)

    monkeypatch.setattr(m, 'supervise', supervise)
    assert m.retry_plan(args)['reused_reservation_usd'] == '1.45'
    m.retry(args)
    assert args.ledger.read_bytes() == ledger_before
    assert all((args.previous / name).read_bytes() == raw for name, raw in evidence_before.items())
    receipt = calls[0]
    old = json.loads((args.previous / 'launch.json').read_text())
    assert receipt['reservation'] == old['reservation']
    assert receipt['nonce'] != old['nonce']
    assert receipt['started_unix'] > old['deadline_unix']
    assert receipt['deadline_unix'] - receipt['started_unix'] == 480
    assert (args.output / 'api-key').stat().st_mode & 0o777 == 0o600
    args.output = args.output.with_name('second-retry')
    with pytest.raises(RuntimeError, match='already claimed'):
        m.retry(args)
    assert len(calls) == 1 and not args.output.exists()


@pytest.mark.parametrize('fault', [
    'bytes', 'session', 'preflight', 'unexpired', 'cleanup', 'source',
])
def test_no_create_retry_rejects_any_ambiguity_before_worker(
    precision, retry_args, monkeypatch, fault,
):
    m, args = precision, retry_args
    before = args.ledger.read_bytes()
    if fault == 'bytes':
        (args.previous / 'worker.log').write_text('changed')
    elif fault in ('session', 'preflight'):
        (args.previous / (fault + '.json')).write_text('{}')
    else:
        name = 'closed.json' if fault == 'cleanup' else 'launch.json'
        value = json.loads((args.previous / name).read_text())
        if fault == 'unexpired':
            value['started_unix'] = time.time()
            value['deadline_unix'] = value['started_unix'] + 480
        elif fault == 'cleanup':
            value['errors'] = ['unverified resource']
        else:
            value['plan']['launcher_sha256'] = 'wrong-source'
        m.budget.save(args.previous / name, value)
        # Exercise semantic checks independently of exact-byte binding.
        monkeypatch.setitem(m.NO_CREATE_PINS, name, m.budget.file_sha(args.previous / name))
    with pytest.raises(RuntimeError):
        m.retry(args)
    assert not args.output.exists() and args.ledger.read_bytes() == before
    assert not (args.previous / 'retry-claim.json').exists()


def test_retry_worker_and_exclusive_claim_cannot_be_replayed(
    precision, retry_args, monkeypatch,
):
    m, args = precision, retry_args
    monkeypatch.setattr(m, 'supervise', lambda *a: None)
    m.retry(args)
    executions = []

    async def fake_worker(provider, receipt, output):
        executions.append(output)

    monkeypatch.setattr(m, 'run_worker', fake_worker)
    monkeypatch.setattr(sys, 'argv', ['precision', 'worker', '--output', str(args.output)])
    m.main()
    with pytest.raises(FileExistsError):
        m.main()
    assert executions == [args.output]
    claim = args.previous / 'retry-claim.json'
    claim.write_text(claim.read_text() + ' ')
    with pytest.raises(RuntimeError, match='exclusive claim'):
        m.validate_worker_receipt(
            json.loads((args.output / 'launch.json').read_text()), args.output)


@pytest.mark.parametrize('error', [TimeoutError('preflight timeout'),
                                 RuntimeError('app already has an active sandbox')])
def test_preflight_failure_never_crosses_create_or_writes_success(precision, tmp_path, error):
    calls = []

    class FakeProvider:
        async def preflight(self):
            raise error

        async def create(self, *args):
            calls.append('create')

    with pytest.raises(type(error), match=str(error)):
        asyncio.run(precision.run_worker(
            FakeProvider(), dict(deadline_unix=time.time() + 480), tmp_path))
    assert not calls and not list(tmp_path.iterdir())


def test_cleanup_tail_preserves_recent_empty_evidence_without_microsecond_rpc(precision):
    clock, calls, sleeps = [0.], [], []

    class Provider:
        async def owned(self, nonce):
            calls.append(clock[0])
            clock[0] = 118.0  # A successful final scan near the end of the grace.
            return []

    async def sleep(seconds):
        sleeps.append(seconds)
        clock[0] = 119.99 if len(sleeps) == 1 else 120.0

    result = asyncio.run(precision.cleanup_owned(
        Provider(), dict(nonce='a' * 32), now=lambda: clock[0], sleep=sleep))
    assert result['cleanup_confirmed'] and not result['errors']
    assert len(calls) == 1 and len(sleeps) == 2 and clock[0] == 120


def test_cleanup_grace_timeout_still_rejects_an_unconfirmed_owned_resource(
    precision, monkeypatch,
):
    monkeypatch.setattr(precision, 'CLEANUP_SECONDS', .3)
    cancelled = []

    class Provider:
        async def owned(self, nonce):
            return [SimpleNamespace(object_id='owned')]

        async def stop(self, sandbox):
            try:
                await asyncio.sleep(30)
            finally:
                cancelled.append(sandbox.object_id)

    started = time.monotonic()
    result = asyncio.run(precision.cleanup_owned(Provider(), dict(nonce='b' * 32)))
    assert time.monotonic() - started < .8
    assert cancelled == ['owned'] and not result['cleanup_confirmed']
    assert result['errors'][0]['type'] == 'TimeoutError'


def test_cleanup_retains_actual_rpc_failure_instead_of_certifying_recent_empty_scan(precision):
    clock, calls = [0.], []

    class Provider:
        async def owned(self, nonce):
            calls.append(clock[0])
            clock[0] = 117 if len(calls) == 1 else 120
            if len(calls) == 1:
                return []
            raise RuntimeError('provider unavailable')

    async def sleep(seconds):
        clock[0] += seconds

    result = asyncio.run(precision.cleanup_owned(
        Provider(), dict(nonce='b' * 32), now=lambda: clock[0], sleep=sleep))
    assert not result['cleanup_confirmed'] and result['errors'][0]['type'] == 'RuntimeError'


def test_installed_sdk_nonempty_hydration_requires_and_uses_sdk_loop_without_network():
    root = Path(__file__).parents[1]
    runtime = root / '.venv-modal/bin/python'
    if not runtime.exists():
        pytest.skip('Optional pinned Modal runtime is not installed; no cloud SDK required by CI')
    code = r'''
import asyncio,json,sys
sys.path.insert(0,'scripts')
import modal
import modal_pear_precision as precision
from modal._utils.async_utils import synchronizer
from modal.sandbox._sandbox import _Sandbox
from modal_proto import api_pb2
assert modal.__version__=='1.6.4'
async def hydrate():
    sandbox=_Sandbox._new_hydrated('sb-offline-hydration-test',object(),
        api_pb2.SandboxHandleMetadata(app_id='ap-offline-test'))
    assert sandbox._stdout is not None and sandbox._stderr is not None
    return dict(on_sdk_loop=asyncio.get_running_loop() is synchronizer._get_loop(start=False),
                sandbox_id=sandbox.object_id,app_id=sandbox._app_id,streams_constructed=2)
try:
    asyncio.run(hydrate())
except AssertionError:
    reproduced=True
else:
    raise AssertionError('Regression fixture did not reproduce actual StreamReader assertion')
try:
    asyncio.run(precision.Provider().connect())
except RuntimeError as exc:
    assert 'SDK-owned event loop' in str(exc)
else:
    raise AssertionError('Default provider allowed the wrong loop before client creation')
result=precision.run_on_sdk_loop(hydrate)
assert result['on_sdk_loop'] and result['streams_constructed']==2
print(json.dumps(dict(reproduced_old_failure=reproduced,corrected=result,network_calls=0)))
'''
    result = subprocess.run([str(runtime), '-c', code], cwd=root, text=True,
                            capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['reproduced_old_failure'] and report['network_calls'] == 0
    assert report['corrected']['on_sdk_loop'] and report['corrected']['streams_constructed'] == 2
