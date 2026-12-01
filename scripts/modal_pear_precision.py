"""One no-build BF16 precision diagnostic infrastructure window, never a model job.

`plan` is read-only. `launch` is a separate explicit action: it consumes the one
approved reservation, starts an independently supervised worker, and always
cleans up only its nonce-owned resources. The480-second absolute deadline starts
before creation; startup is included. No image creation or extension is allowed.
The unchanged baked server is also wrapped by an in-container absolute deadline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import modal
import modal_pear_diagnostic as budget

KIND = "bf16-precision-absolute480-no-build-v1"
IMAGE_ID = "im-q0WrT65tLkHrU4gxq6SLsT"
SERVER_SHA = "2670209bb51496f0f20de9c2e1370189e1c0b6ed6ca1cfe2bf7f887bee3f4bff"
LIFETIME, CLEANUP_SECONDS = 480, 120
RESERVATION = Decimal("1.45")
PROVIDER_PROTOCOL = "modal1.6.4-sdk-owned-loop-v3"
# One specific observed preflight failure, not a general-purpose refund/retry rule.
NO_CREATE_PINS = {
    "launch.json": "0e17a364355b42b869dcda53911d6a7cb8499e1ac52ecaa95cf075fd9502e7e6",
    "closed.json": "8818c138cfe72adaa9a48c1366cc3e23e2713a62df6d8c69086a72ab34b78bdc",
    "worker.log": "df7b4961797c670ac3050f351c38fcb0719cb4da7d68b2f6eaff57c660c6f56e",
}
NO_CREATE_SOURCE = "13bc3f283b461045d586b5ad31a76335e92e6b63d186ee18285570c2e11a963d"
NO_CREATE_BUDGET_SOURCE = "e340fbb265a3a9c565e7e816c553c5c8aa89f09d7d8ed74098937318d264ab25"
ENV = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_CACHE="/opt/pear-hf",
           VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", VLLM_USE_FLASHINFER_SAMPLER="0")
# Not a rebuilt image/server source: this tiny entrypoint guards the exact baked file.
REMOTE_GUARD = """
import hashlib,os,signal,subprocess,sys,time
from pathlib import Path
actual=hashlib.sha256(Path('/opt/serve_pear_modal.py').read_bytes()).hexdigest()
if actual!=os.environ['PEAR_SERVER_SHA256']:raise RuntimeError('Baked server source differs')
deadline=float(os.environ['PEAR_ABSOLUTE_DEADLINE_UNIX'])
if time.time()>=deadline:sys.exit(124)
p=None
try:
    p=subprocess.Popen([sys.executable,'/opt/serve_pear_modal.py'],start_new_session=True)
    code=p.wait(timeout=max(.001,deadline-time.time()))
except subprocess.TimeoutExpired:
    code=124
finally:
    if p is not None and p.poll() is None:
        os.killpg(p.pid,signal.SIGKILL);p.wait()
sys.exit(code)
"""


def tags(nonce):
    if (not isinstance(nonce, str) or len(nonce) != 32
            or any(c not in "0123456789abcdef" for c in nonce)):
        raise RuntimeError("Expected a unique32-hex ownership nonce")
    return {"opd_owner_nonce": nonce, "opd_purpose": KIND}


def plan(ledger, image_record, server_source):
    data = json.loads(Path(ledger).read_text())
    total = budget.encumbered_usd(data, ledger)
    image = json.loads(Path(image_record).read_text())
    expected = dict(image_id=IMAGE_ID, registry=budget.REGISTRY, model_id=budget.MODEL,
                    revision=budget.REVISION, server_source_sha256=SERVER_SHA)
    if (any(image.get(key) != value for key, value in expected.items())
            or budget.file_sha(server_source) != SERVER_SHA):
        raise RuntimeError("Only the exact existing reviewed image/server may be reused")
    if any(entry["kind"] == budget.PRECISION_LAUNCH_KIND for entry in data["entries"]):
        raise RuntimeError("The single precision reservation was already consumed")
    count = len(data.get("reconciliations", []))
    if (count, total) not in ((3, Decimal("18.60")), (4, Decimal("17.55"))):
        raise RuntimeError("Current ledger is not the reviewed closed-session budget")
    rate = (Decimal(budget.RECONCILIATION_CAPS["gpu_hour_cost_b200"])
            + 4 * Decimal(budget.RECONCILIATION_CAPS["cpu_hour_cost_sandbox"])
            + 64 * Decimal(budget.RECONCILIATION_CAPS["mem_gib_hour_cost_sandbox"]))
    envelope = (LIFETIME + CLEANUP_SECONDS) * rate / 3600 + Decimal(".05")
    if envelope > RESERVATION or Decimal("17.55") + RESERVATION > Decimal(str(budget.CEILING)):
        raise RuntimeError("Complete precision envelope exceeds unchanged task ceilings")
    return dict(kind=KIND, image=expected, ledger_sha256=budget.file_sha(ledger),
                image_record_sha256=budget.file_sha(image_record),
                current_reserved_usd=str(total), reconciliation_v4_required=count != 4,
                launchable_after_reviewed_reconciliation=count == 4,
                projected_reserved_usd="19.00", reserve_usd=str(RESERVATION),
                post_reconciliation_base_usd="17.55", unrounded_envelope_usd=str(envelope),
                rate_cap_usd_per_hour=str(rate), egress_allowance_usd=".05",
                egress_allowance_assumption_gib=1, provider_egress_cap_enforced=False,
                egress_scope=("At most two prepared nonstream K2/max7000 BF16 requests; "
                              "small health/model metadata reads, no log/weight/artifact download. "
                              "The pinned server caps n<=2 and max_tokens<=8192 per request, "
                              "but does not cap request count or total provider egress."),
                absolute_lifetime_seconds=LIFETIME,
                resource_cleanup_grace_seconds=CLEANUP_SECONDS,
                startup_inside_deadline=True, image_build_allowed=False,
                resources=dict(gpu="B200", count=1, cpu=4, memory_mib=65536),
                app_id=budget.REPAIR_APP_ID, sdk_version="1.6.4",
                provider_protocol=PROVIDER_PROTOCOL,
                launcher_sha256=budget.file_sha(__file__),
                budget_module_sha256=budget.file_sha(budget.__file__),
                teacher_requests=0, native_actions=0, training_updates=0)


def raw_api():
    """Pinned SDK internals: never cross the synchronizer's event-loop boundary."""
    from modal._utils.async_utils import synchronizer
    from modal._workspace import _Workspace
    from modal.app import _App
    from modal.client import _Client
    from modal.image import _Image
    from modal.sandbox._sandbox import _Sandbox
    from modal.secret import _Secret
    from modal_proto import api_pb2

    return SimpleNamespace(Client=_Client, Workspace=_Workspace, App=_App,
                           Image=_Image, Sandbox=_Sandbox, Secret=_Secret, proto=api_pb2,
                           owner_loop=lambda: synchronizer._get_loop(start=False))


def run_on_sdk_loop(function, *args, **kwargs):
    """Run the entire raw-SDK coroutine on the loop required by StreamReader."""
    from modal._utils.async_utils import synchronizer

    return synchronizer.create_blocking(function)(*args, **kwargs)


class Provider:
    """Only cached-image reads, one named sandbox, and exact-owner cleanup."""

    def __init__(self, api=None):
        self.api, self.client, self.loop = api, None, None

    async def connect(self):
        loop = asyncio.get_running_loop()
        if self.loop is not None and self.loop is not loop:
            raise RuntimeError("Provider cannot cross asynchronous event loops")
        if self.client is None:
            if modal.__version__ != "1.6.4":
                raise RuntimeError("Re-review the SDK before changing the pinned lifecycle")
            self.api = self.api or raw_api()
            if getattr(self.api, "owner_loop", lambda: loop)() is not loop:
                raise RuntimeError("Provider must run on Modal's SDK-owned event loop")
            self.client = await self.api.Client.from_env()
            self.loop = loop
        return self.client

    async def cached_image(self):
        client = await self.connect()
        # This RPC only retrieves an existing image. No resolver/build fallback.
        response = await client._stub.ImageFromId(
            self.api.proto.ImageFromIdRequest(image_id=IMAGE_ID))
        image = self.api.Image._new_hydrated(response.image_id, client, response.metadata)
        if image.object_id != IMAGE_ID:
            raise RuntimeError("Cached image lookup differed; building is forbidden")
        return image

    async def preflight(self):
        client = await self.connect()
        workspace = self.api.Workspace.from_context(client=client)
        await workspace.hydrate()
        if workspace.name != "surajmvr14":
            raise RuntimeError("Wrong Modal workspace")
        rates = await workspace.billing.rates()
        for key, cap in budget.RECONCILIATION_CAPS.items():
            value = Decimal(str(rates[key]))
            if not value.is_finite() or not 0 < value <= Decimal(cap):
                raise RuntimeError("Provider rates exceed reviewed resource caps")
        self.app = await self.api.App.lookup(
            budget.REPAIR_APP_ID, create_if_missing=False, client=client)
        if self.app.app_id != budget.REPAIR_APP_ID:
            raise RuntimeError("Existing diagnostic app identity differs")
        self.image = await self.cached_image()
        async for _ in self.api.Sandbox.list(app_id=budget.REPAIR_APP_ID, client=client):
            raise RuntimeError("Diagnostic app already has an active sandbox")
        return {key: str(rates[key]) for key in budget.RECONCILIATION_CAPS}

    async def create(self, receipt, key):
        client = await self.connect()
        return await self.api.Sandbox.create(
            "python", "-c", REMOTE_GUARD, app=self.app,
            name="opd-precision-" + receipt["nonce"], tags=tags(receipt["nonce"]),
            image=self.image, gpu="B200", cpu=(4, 4), memory=(65536, 65536),
            timeout=LIFETIME, encrypted_ports=[8000],
            secrets=[self.api.Secret.from_dict({"PEAR_DIAGNOSTIC_KEY": key})],
            env={**ENV, "PEAR_ABSOLUTE_DEADLINE_UNIX": str(receipt["deadline_unix"]),
                 "PEAR_SERVER_SHA256": SERVER_SHA}, client=client,
        )

    async def owned(self, nonce):
        client = await self.connect()
        expected = tags(nonce)
        found = []
        async for sandbox in self.api.Sandbox.list(
                app_id=budget.REPAIR_APP_ID, tags=expected, client=client):
            actual = await sandbox.get_tags()
            if (getattr(sandbox, "_app_id", None) != budget.REPAIR_APP_ID
                    or any(actual.get(key) != value for key, value in expected.items())):
                raise RuntimeError("Refusing to touch a sandbox outside exact nonce/app ownership")
            found.append(sandbox)
        return found

    async def stop(self, sandbox):
        await self.connect()
        return await sandbox.terminate(wait=True)

    async def tunnels(self, sandbox):
        await self.connect()
        return await sandbox.tunnels()


async def cleanup_owned(provider, receipt, *, now=time.monotonic, sleep=asyncio.sleep):
    """Keep watching the full grace window for an ambiguously accepted create RPC."""
    end = now() + CLEANUP_SECONDS
    stopped, errors, scans, last_empty = [], [], 0, None
    while now() < end:
        remaining = end - now()
        if remaining < .25:
            # Do not start an RPC with a sub-quarter-second tail budget and erase
            # a recent successful empty scan merely because the grace just ended.
            await sleep(max(0, remaining))
            break
        try:
            owned = await asyncio.wait_for(provider.owned(receipt["nonce"]), min(15, remaining))
            scans += 1
            last_empty = now() if not owned else None
            for sandbox in owned:
                remaining = end - now()
                if remaining <= 0:
                    raise TimeoutError("Owned resource remains at cleanup deadline")
                await asyncio.wait_for(provider.stop(sandbox), min(15, remaining))
                if sandbox.object_id not in stopped:
                    stopped.append(sandbox.object_id)
        except Exception as exc:
            last_empty = None
            errors.append(dict(type=type(exc).__name__, message=str(exc)))
        if now() < end:
            await sleep(min(2, end - now()))
    confirmed = last_empty is not None and last_empty >= end - 5
    return dict(owned_sandboxes_stopped=stopped, scans=scans, errors=errors,
                cleanup_confirmed=confirmed, last_confirmed_empty_monotonic=last_empty)


async def run_worker(provider, receipt, output, *, now=time.time):
    def remaining():
        seconds = receipt["deadline_unix"] - now()
        if seconds <= 0:
            raise TimeoutError("Absolute480-second deadline expired, including startup")
        return seconds

    rates = await asyncio.wait_for(provider.preflight(), min(30, remaining()))
    budget.save(output / "preflight.json", dict(rates=rates, image_builds=0))
    key = (output / "api-key").read_text()
    sandbox = await asyncio.wait_for(provider.create(receipt, key), remaining())
    remaining()  # Never reset the clock after create or startup.
    tunnels = await asyncio.wait_for(provider.tunnels(sandbox), min(30, remaining()))
    remaining()
    budget.save(output / "session.json", dict(
        kind=KIND, sandbox_id=sandbox.object_id, url=tunnels[8000].url,
        nonce=receipt["nonce"], deadline_unix=receipt["deadline_unix"],
        image_id=IMAGE_ID, server_source_sha256=SERVER_SHA,
        model_id=budget.MODEL, revision=budget.REVISION, gpu="B200", cpu_limit=4,
        memory_limit_mib=65536, hard_timeout_seconds=LIFETIME,
        provider_protocol=PROVIDER_PROTOCOL,
    ))
    # This process remains alive so its independent parent owns the entire window.
    await asyncio.sleep(remaining())


def validate_no_create(previous, ledger, *, claimed=False):
    """Prove this exact failed attempt did not reach create; keep its reserve held."""
    previous, ledger = Path(previous).resolve(), Path(ledger).resolve()
    for name, digest in NO_CREATE_PINS.items():
        path = previous / name
        if path.is_symlink() or not path.is_file() or budget.file_sha(path) != digest:
            raise RuntimeError("Original no-create evidence changed")
    old = json.loads((previous / "launch.json").read_text())
    closed = json.loads((previous / "closed.json").read_text())
    if (old["plan"]["launcher_sha256"] != NO_CREATE_SOURCE
            or old["plan"]["budget_module_sha256"] != NO_CREATE_BUDGET_SOURCE
            or Path(old["ledger"]).resolve() != ledger
            or old["deadline_unix"] - old["started_unix"] != LIFETIME
            or time.time() < old["deadline_unix"]
            or closed["nonce"] != old["nonce"] or closed["worker_exit_code"] != 1
            or closed["cleanup_confirmed"] is not True or closed["errors"]
            or closed["owned_sandboxes_stopped"] or closed["scans"] < 59
            or closed["closed_unix"] - old["started_unix"] < CLEANUP_SECONDS
            or (previous / "preflight.json").exists() or (previous / "session.json").exists()):
        raise RuntimeError("Original attempt is not the closed, expired preflight-only failure")
    if not claimed and (previous / "retry-claim.json").exists():
        raise RuntimeError("The one held-reservation retry was already claimed")
    data = json.loads(ledger.read_text())
    if (budget.encumbered_usd(data, ledger) != Decimal("19.00")
            or [entry for entry in data["entries"] if entry["kind"] ==
                budget.PRECISION_LAUNCH_KIND] != [old["reservation"]]
            or budget.file_sha(budget.__file__) != NO_CREATE_BUDGET_SOURCE):
        raise RuntimeError("Held precision reservation or budget source differs")
    return old


def retry_plan(args):
    old = validate_no_create(args.previous, args.ledger)
    image = json.loads(Path(args.image_record).read_text())
    if (any(image.get(key) != value for key, value in old["plan"]["image"].items())
            or budget.file_sha(args.server_source) != SERVER_SHA
            or budget.file_sha(args.image_record) != old["plan"]["image_record_sha256"]):
        raise RuntimeError("Retry must use the exact existing reviewed image/server")
    return {**old["plan"], "provider_protocol": PROVIDER_PROTOCOL,
            "ledger_sha256": budget.file_sha(args.ledger), "current_reserved_usd": "19.00",
            "reconciliation_v4_required": False, "reserve_usd": "0.00",
            "reused_reservation_usd": "1.45", "retry_number": 1,
            "no_create_evidence": dict(NO_CREATE_PINS),
            "launcher_sha256": budget.file_sha(__file__),
            "budget_module_sha256": budget.file_sha(budget.__file__)}


def create_key(output):
    descriptor = os.open(output / "api-key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(secrets.token_urlsafe(40))


def retry(args):
    reviewed = retry_plan(args)
    previous, output = args.previous.resolve(), args.output.resolve()
    old = json.loads((previous / "launch.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    nonce, started = secrets.token_hex(16), time.time()
    if nonce == old["nonce"]:
        raise RuntimeError("Retry requires a distinct ownership nonce")
    claim = dict(kind="precision-no-create-single-retry-claim-v1", previous=str(previous),
                 output=str(output), nonce=nonce, started_unix=started,
                 deadline_unix=started + LIFETIME, original_files=dict(NO_CREATE_PINS),
                 launcher_sha256=budget.file_sha(__file__),
                 reservation=old["reservation"], ledger_sha256=budget.file_sha(args.ledger))
    # Exclusive and never removed, including worker/create failures. No ledger write/refund.
    with (previous / "retry-claim.json").open("x") as stream:
        json.dump(claim, stream, indent=2, allow_nan=False)
        stream.write("\n")
    receipt = dict(kind=KIND, nonce=nonce, started_unix=started,
                   deadline_unix=started + LIFETIME, reservation=old["reservation"],
                   plan=reviewed, ledger=str(args.ledger.resolve()), output=str(output),
                   retry=dict(previous=str(previous),
                              claim_sha256=budget.file_sha(previous / "retry-claim.json")))
    budget.save(output / "launch.json", receipt)
    create_key(output)
    supervise(output, receipt)


def launch(args):
    reviewed = plan(args.ledger, args.image_record, args.server_source)
    if reviewed["reconciliation_v4_required"]:
        raise RuntimeError("Apply the reviewed, fresh-evidence v4 reconciliation before launch")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nonce = secrets.token_hex(16)
    tags(nonce)
    # No refund on failure. reserve() also makes this a globally one-use task operation.
    entry = budget.reserve(budget.PRECISION_LAUNCH_KIND, float(RESERVATION), args.ledger)
    started = time.time()
    receipt = dict(kind=KIND, nonce=nonce, started_unix=started,
                   deadline_unix=started + LIFETIME, reservation=entry, plan=reviewed,
                   ledger=str(args.ledger.resolve()), output=str(output))
    budget.save(output / "launch.json", receipt)
    create_key(output)
    supervise(output, receipt)


def supervise(output, receipt):
    process, code, interrupted_by = None, None, None

    def interrupt(signum, _frame):
        raise InterruptedError(f"Precision supervisor received signal {signum}")

    prior = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in prior:
            signal.signal(sig, interrupt)
        with (output / "worker.log").open("xb") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "worker", "--output", str(output)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = process.wait(timeout=max(.001, receipt["deadline_unix"] - time.time()))
    except (subprocess.TimeoutExpired, InterruptedError, KeyboardInterrupt) as exc:
        interrupted_by = type(exc).__name__
    finally:
        # Further terminal signals must not interrupt ownership cleanup.
        for sig in prior:
            signal.signal(sig, signal.SIG_IGN)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        cleanup = run_on_sdk_loop(cleanup_owned, Provider(), receipt)
        budget.save(output / "closed.json", dict(
            kind=KIND, nonce=receipt["nonce"], started_unix=receipt["started_unix"],
            closed_unix=time.time(),
            worker_exit_code=code, interruption=interrupted_by, **cleanup,
            ledger_refunded=False, teacher_requests_by_launcher=0, image_builds=0))
        for sig, handler in prior.items():
            signal.signal(sig, handler)
    if not cleanup["cleanup_confirmed"]:
        raise RuntimeError("Owned-resource closure was not confirmed; inspect closed.json")
    if code not in (None, 0):
        raise RuntimeError("Precision worker failed; owned resources were closed without a refund")


def validate_worker_receipt(receipt, output):
    if (receipt["kind"] != KIND or receipt.get("output") != str(output.resolve())
            or receipt["plan"]["launcher_sha256"] != budget.file_sha(__file__)
            or receipt["plan"]["budget_module_sha256"] != budget.file_sha(budget.__file__)
            or receipt["plan"].get("provider_protocol") != PROVIDER_PROTOCOL
            or receipt["deadline_unix"] - receipt["started_unix"] != LIFETIME):
        raise RuntimeError("Owned launch/source/deadline receipt changed")
    ledger = Path(receipt["ledger"])
    data = json.loads(ledger.read_text())
    if (budget.encumbered_usd(data, ledger) != Decimal("19.00")
            or [entry for entry in data["entries"] if entry["kind"] ==
                budget.PRECISION_LAUNCH_KIND] != [receipt["reservation"]]):
        raise RuntimeError("Worker has no matching single fully encumbered reservation")
    if "retry" in receipt:
        previous = Path(receipt["retry"]["previous"])
        old = validate_no_create(previous, ledger, claimed=True)
        claim_path = previous / "retry-claim.json"
        claim = json.loads(claim_path.read_text())
        if (claim_path.is_symlink()
                or budget.file_sha(claim_path) != receipt["retry"]["claim_sha256"]
                or claim != dict(kind="precision-no-create-single-retry-claim-v1",
                    previous=str(previous.resolve()), output=str(output.resolve()),
                    nonce=receipt["nonce"], started_unix=receipt["started_unix"],
                    deadline_unix=receipt["deadline_unix"], original_files=dict(NO_CREATE_PINS),
                    launcher_sha256=budget.file_sha(__file__), reservation=old["reservation"],
                    ledger_sha256=budget.file_sha(ledger))
                or receipt["nonce"] == old["nonce"] or receipt["plan"].get("retry_number") != 1):
            raise RuntimeError("Retry does not match its immutable exclusive claim")
    elif receipt["plan"].get("retry_number"):
        raise RuntimeError("Retry claim is missing")
    tags(receipt["nonce"])


async def preflight_receipt():
    started = time.time()
    rates = await asyncio.wait_for(Provider().preflight(), 30)
    return dict(kind="precision-readonly-preflight-v2", provider_protocol=PROVIDER_PROTOCOL,
                started_unix=started, finished_unix=time.time(), rates=rates,
                app_id=budget.REPAIR_APP_ID, image_id=IMAGE_ID, active_sandboxes=[],
                image_builds=0, resource_create_calls=0,
                launcher_sha256=budget.file_sha(__file__),
                budget_module_sha256=budget.file_sha(budget.__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "launch", "worker", "preflight",
                                             "plan-retry", "retry"))
    parser.add_argument("--ledger", type=Path, default=budget.LEDGER)
    parser.add_argument("--image-record", type=Path, default=budget.RUN / "image.json")
    parser.add_argument("--server-source", type=Path,
                        default=budget.ROOT / "scripts/serve_pear_modal.py")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previous", type=Path, default=budget.RUN / "precision-480-01")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args.ledger, args.image_record, args.server_source), indent=2))
    elif args.command == "plan-retry":
        print(json.dumps(retry_plan(args), indent=2))
    elif args.output is None:
        parser.error("A fresh owned output directory is required")
    elif args.command == "launch":
        launch(args)
    elif args.command == "retry":
        retry(args)
    elif args.command == "preflight":
        result = run_on_sdk_loop(preflight_receipt)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(result, indent=2))
    else:
        receipt = json.loads((args.output / "launch.json").read_text())
        validate_worker_receipt(receipt, args.output)
        # Direct CLI invocation cannot repeat create using an existing launch receipt.
        with (args.output / "worker-claim.json").open("x") as stream:
            json.dump(dict(launch_sha256=budget.file_sha(args.output / "launch.json"),
                           claimed_unix=time.time()), stream)
        run_on_sdk_loop(run_worker, Provider(), receipt, args.output)


if __name__ == "__main__":
    main()
