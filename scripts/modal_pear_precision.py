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

import modal
import modal_pear_diagnostic as budget

KIND = "bf16-precision-absolute480-no-build-v1"
IMAGE_ID = "im-q0WrT65tLkHrU4gxq6SLsT"
SERVER_SHA = "2670209bb51496f0f20de9c2e1370189e1c0b6ed6ca1cfe2bf7f887bee3f4bff"
LIFETIME, CLEANUP_SECONDS = 480, 120
RESERVATION = Decimal("1.45")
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
                launcher_sha256=budget.file_sha(__file__),
                budget_module_sha256=budget.file_sha(budget.__file__),
                teacher_requests=0, native_actions=0, training_updates=0)


class Provider:
    """Only cached-image reads, one named sandbox, and exact-owner cleanup."""

    async def cached_image(self):
        image = await modal.Image.from_id.aio(IMAGE_ID)
        if image.object_id != IMAGE_ID:
            raise RuntimeError("Cached image lookup differed; building is forbidden")
        return image

    async def preflight(self):
        from modal._workspace import _Workspace
        from modal.client import _Client

        if modal.__version__ != "1.6.4":
            raise RuntimeError("Re-review the SDK before changing the pinned lifecycle")
        client = await _Client.from_env()
        workspace = _Workspace.from_context(client=client)
        await workspace.hydrate()
        if workspace.name != "surajmvr14":
            raise RuntimeError("Wrong Modal workspace")
        rates = await workspace.billing.rates()
        for key, cap in budget.RECONCILIATION_CAPS.items():
            value = Decimal(str(rates[key]))
            if not value.is_finite() or not 0 < value <= Decimal(cap):
                raise RuntimeError("Provider rates exceed reviewed resource caps")
        self.app = await modal.App.lookup.aio(budget.APP, create_if_missing=False)
        if self.app.app_id != budget.REPAIR_APP_ID:
            raise RuntimeError("Existing diagnostic app identity differs")
        self.image = await self.cached_image()
        async for _ in modal.Sandbox.list.aio(app_id=budget.REPAIR_APP_ID):
            raise RuntimeError("Diagnostic app already has an active sandbox")
        return {key: str(rates[key]) for key in budget.RECONCILIATION_CAPS}

    async def create(self, receipt, key):
        return await modal.Sandbox.create.aio(
            "python", "-c", REMOTE_GUARD, app=self.app,
            name="opd-precision-" + receipt["nonce"], tags=tags(receipt["nonce"]),
            image=self.image, gpu="B200", cpu=(4, 4), memory=(65536, 65536),
            timeout=LIFETIME, encrypted_ports=[8000],
            secrets=[modal.Secret.from_dict({"PEAR_DIAGNOSTIC_KEY": key})],
            env={**ENV, "PEAR_ABSOLUTE_DEADLINE_UNIX": str(receipt["deadline_unix"]),
                 "PEAR_SERVER_SHA256": SERVER_SHA},
        )

    async def owned(self, nonce):
        expected = tags(nonce)
        found = []
        async for sandbox in modal.Sandbox.list.aio(app_id=budget.REPAIR_APP_ID, tags=expected):
            actual = await sandbox.get_tags.aio()
            if (getattr(sandbox, "_app_id", None) != budget.REPAIR_APP_ID
                    or any(actual.get(key) != value for key, value in expected.items())):
                raise RuntimeError("Refusing to touch a sandbox outside exact nonce/app ownership")
            found.append(sandbox)
        return found

    async def stop(self, sandbox):
        return await sandbox.terminate.aio(wait=True)


async def cleanup_owned(provider, receipt, *, now=time.monotonic, sleep=asyncio.sleep):
    """Keep watching the full grace window for an ambiguously accepted create RPC."""
    end = now() + CLEANUP_SECONDS
    stopped, errors, scans, last_empty = [], [], 0, None
    while now() < end:
        try:
            owned = await asyncio.wait_for(provider.owned(receipt["nonce"]), min(15, end - now()))
            scans += 1
            last_empty = now() if not owned else None
            for sandbox in owned:
                await asyncio.wait_for(provider.stop(sandbox), max(.001, min(15, end - now())))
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
    tunnels = await asyncio.wait_for(sandbox.tunnels.aio(), min(30, remaining()))
    remaining()
    budget.save(output / "session.json", dict(
        kind=KIND, sandbox_id=sandbox.object_id, url=tunnels[8000].url,
        nonce=receipt["nonce"], deadline_unix=receipt["deadline_unix"],
        image_id=IMAGE_ID, server_source_sha256=SERVER_SHA,
        model_id=budget.MODEL, revision=budget.REVISION, gpu="B200", cpu_limit=4,
        memory_limit_mib=65536, hard_timeout_seconds=LIFETIME,
    ))
    # This process remains alive so its independent parent owns the entire window.
    await asyncio.sleep(remaining())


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
                   ledger=str(args.ledger.resolve()))
    budget.save(output / "launch.json", receipt)
    descriptor = os.open(output / "api-key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(secrets.token_urlsafe(40))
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
        cleanup = asyncio.run(cleanup_owned(Provider(), receipt))
        budget.save(output / "closed.json", dict(
            kind=KIND, nonce=nonce, started_unix=started, closed_unix=time.time(),
            worker_exit_code=code, interruption=interrupted_by, **cleanup,
            ledger_refunded=False, teacher_requests_by_launcher=0, image_builds=0))
        for sig, handler in prior.items():
            signal.signal(sig, handler)
    if not cleanup["cleanup_confirmed"]:
        raise RuntimeError("Owned-resource closure was not confirmed; inspect closed.json")
    if code not in (None, 0):
        raise RuntimeError("Precision worker failed; owned resources were closed without a refund")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "launch", "worker"))
    parser.add_argument("--ledger", type=Path, default=budget.LEDGER)
    parser.add_argument("--image-record", type=Path, default=budget.RUN / "image.json")
    parser.add_argument("--server-source", type=Path,
                        default=budget.ROOT / "scripts/serve_pear_modal.py")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args.ledger, args.image_record, args.server_source), indent=2))
    elif args.output is None:
        parser.error("A fresh owned output directory is required")
    elif args.command == "launch":
        launch(args)
    else:
        receipt = json.loads((args.output / "launch.json").read_text())
        if (receipt["kind"] != KIND
                or receipt["plan"]["launcher_sha256"] != budget.file_sha(__file__)
                or receipt["plan"]["budget_module_sha256"] != budget.file_sha(budget.__file__)
                or receipt["deadline_unix"] - receipt["started_unix"] != LIFETIME):
            raise RuntimeError("Owned launch/source/deadline receipt changed")
        ledger = Path(receipt["ledger"])
        data = json.loads(ledger.read_text())
        if (budget.encumbered_usd(data, ledger) != Decimal("19.00")
                or [entry for entry in data["entries"] if entry["kind"] ==
                    budget.PRECISION_LAUNCH_KIND] != [receipt["reservation"]]):
            raise RuntimeError("Worker has no matching single fully encumbered reservation")
        tags(receipt["nonce"])
        asyncio.run(run_worker(Provider(), receipt, args.output))


if __name__ == "__main__":
    main()
