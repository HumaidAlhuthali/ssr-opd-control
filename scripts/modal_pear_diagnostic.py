"""Bounded PEAR infrastructure. No training or robotics jobs are launched here.

Each operation reserves its entire worst-case resource envelope before dispatch.
Failed or interrupted reservations are never silently refunded. One GPU sandbox
has an absolute server-enforced lifetime; there is no autoscaling or retry loop.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import secrets
import time
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/pear-vision-repair-20261130/modal"
LEDGER = RUN / "budget.json"
MODEL = "mit-han-lab/Qwen3.8-27B-PEAR"
REVISION = "65176e435e5fa80a059ebfafaf8215e6ad00a83e"
REGISTRY = (
    "vllm/vllm-openai@sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635"
)
APP = "opd-pear-bounded-diagnostic"
CEILING = 19.0  # An additional dollar remains outside all launch reservations.
REPAIR_APP_ID = "ap-k34KiPzng7h8qxnHuAne0w"
RECONCILIATION_CAPS = {
    "gpu_hour_cost_h200": "4.55", "gpu_hour_cost_b200": "6.25",
    "cpu_hour_cost_sandbox": "0.142", "mem_gib_hour_cost_sandbox": "0.0241",
    "egress_gib_cost": "0.041",
}
# Only these independently reviewed, closed sessions may release encumbrances.
CLOSED_SESSIONS = {
    "sb-MuNg6SsOzBXSIiH9XbRpH8": {
        "gpu": "H200", "created_unix": 1796100983.0380301,
        "original_reserved_usd": 4.25, "reconciled_reserved_usd": 1.50,
        "local_receipt": "h200-canceled.json", "never_scheduled": True,
    },
    "sb-id9rXFKBXJQtUuX3wKYPfw": {
        "gpu": "B200", "created_unix": 1796101428.549116,
        "original_reserved_usd": 5.0, "reconciled_reserved_usd": 2.85,
        "local_receipt": "session-eager.json", "never_scheduled": False,
    },
}
# A separate receipt appends these reductions without changing the v1 audit.
CLOSED_SESSIONS_V2 = {
    "sb-OvvR1TVkuJpVVz8oSkPYQ8": {
        "gpu": "B200", "created_unix": 1796102178.720502,
        "original_reserved_usd": 5.0, "reconciled_reserved_usd": 4.45,
        "local_receipt": "session-graphs.json", "never_scheduled": False,
    },
    "sb-MYnGRfNEgrKSgBTVeRSybl": {
        "gpu": "B200", "created_unix": 1796104071.9050088,
        "original_reserved_usd": 5.0, "reconciled_reserved_usd": 2.00,
        "local_receipt": "session-probe-closed.json", "never_scheduled": False,
    },
}
SHORT_LAUNCH_KIND = "b200_sandbox_max_1200_seconds_including_overhead"
# Unlike v1/v2's termination-request window, these bounds use the provider's
# confirmed task-finish timestamp plus 60 seconds. Original receipts stay bound
# and are revalidated; the CPU/build and canceled-H200 reserves are untouched.
CLOSED_SESSIONS_V3 = {
    "sb-id9rXFKBXJQtUuX3wKYPfw": {
        **CLOSED_SESSIONS["sb-id9rXFKBXJQtUuX3wKYPfw"],
        "reconciled_reserved_usd": 1.90, "supersedes_reserved_usd": 2.85,
    },
    "sb-OvvR1TVkuJpVVz8oSkPYQ8": {
        **CLOSED_SESSIONS_V2["sb-OvvR1TVkuJpVVz8oSkPYQ8"],
        "reconciled_reserved_usd": 3.80, "supersedes_reserved_usd": 4.45,
    },
    "sb-MYnGRfNEgrKSgBTVeRSybl": {
        **CLOSED_SESSIONS_V2["sb-MYnGRfNEgrKSgBTVeRSybl"],
        "reconciled_reserved_usd": 1.35, "supersedes_reserved_usd": 2.00,
    },
    "sb-4m2IqP6nMWSMMxG2uQl1sw": {
        "gpu": "B200", "created_unix": 1796107380.453408,
        "original_reserved_usd": 3.55, "reconciled_reserved_usd": 1.90,
        "supersedes_reserved_usd": 3.55, "original_kind": SHORT_LAUNCH_KIND,
        "local_receipt": "session-multiround-01-closed.json", "never_scheduled": False,
    },
}
PRECISION_LAUNCH_KIND = "b200_absolute_480_seconds_no_build_with_120_seconds_cleanup"
CLOSED_SESSIONS_V4 = {
    "sb-MuNg6SsOzBXSIiH9XbRpH8": {
        **CLOSED_SESSIONS["sb-MuNg6SsOzBXSIiH9XbRpH8"],
        "reconciled_reserved_usd": 1.00, "supersedes_reserved_usd": 1.50,
        "egress_allowance_usd": .05,
    },
    "sb-vaSWWNj3M7UZveEaNCr69u": {
        "gpu": "B200", "created_unix": 1796111988.6956959,
        "original_reserved_usd": 3.55, "reconciled_reserved_usd": 3.00,
        "supersedes_reserved_usd": 3.55, "original_kind": SHORT_LAUNCH_KIND,
        "local_receipt": "session-gripper-opd-01-closed.json", "never_scheduled": False,
        "egress_allowance_usd": .05,
    },
}
RECONCILIATION_PLANS = {
    1: CLOSED_SESSIONS, 2: CLOSED_SESSIONS_V2, 3: CLOSED_SESSIONS_V3, 4: CLOSED_SESSIONS_V4,
}


def reconciliation_basis(version):
    if version == 4:
        return {"grace_seconds": 60,
                "window_end": "provider_task_finish_or_confirmed_never_scheduled_termination"}
    if version == 3:
        return {"grace_seconds": 60, "window_end": "provider_confirmed_task_finished_at"}
    return {"grace_seconds": 300}


def content_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def bound_file(directory, name, digest):
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise RuntimeError("Invalid reconciliation evidence path")
    path = directory / name
    if not path.is_file() or path.is_symlink() or file_sha(path) != digest:
        raise RuntimeError("Reconciliation evidence is absent or changed")
    return json.loads(path.read_text())


def validate_reconciliation(data, reference, directory, version=1):
    """Recompute the approved bounds; never treat missing usage as zero cost."""
    receipt = bound_file(directory, reference["file"], reference["sha256"])
    count = receipt["original_entries_count"]
    plans = RECONCILIATION_PLANS[version]
    basis = reconciliation_basis(version)
    if (
        receipt["kind"] != f"modal-closed-session-reconciliation-v{version}"
        or receipt["rate_caps"] != RECONCILIATION_CAPS
        or any(receipt.get(key) != value for key, value in basis.items())
        or type(count) is not int or count < 1 or count > len(data["entries"])
        or content_sha(data["entries"][:count]) != receipt["original_entries_sha256"]
        or receipt["adjustments"] != plans
        or (version > 1 and receipt.get("prior_reconciliations")
            != data.get("reconciliations", [])[:version - 1])
    ):
        raise RuntimeError("Reconciliation differs from the independently audited plan")
    evidence = bound_file(directory, receipt["evidence_file"], receipt["evidence_sha256"])
    if (
        evidence["app_id"] != REPAIR_APP_ID or evidence["workspace"] != "surajmvr14"
        or not finite_number(evidence["queried_unix"])
        or evidence["queried_unix"] > time.time() + 5
        or set(evidence["sandboxes"]) != set(plans)
    ):
        raise RuntimeError("Invalid scoped provider evidence")
    for key, cap in RECONCILIATION_CAPS.items():
        rate = Decimal(str(evidence["rates"][key]))
        if not rate.is_finite() or not 0 < rate <= Decimal(cap):
            raise RuntimeError("Provider rate exceeds reconciliation cap")
    replacements = {}
    for sandbox_id, plan in plans.items():
        item = evidence["sandboxes"][sandbox_id]
        local_ref = item["local_receipt"]
        if local_ref["file"] != plan["local_receipt"]:
            raise RuntimeError("Wrong local termination receipt")
        local = bound_file(directory, local_ref["file"], local_ref["sha256"])
        ended = local["terminated_unix"]
        if (
            local["sandbox_id"] != sandbox_id or not finite_number(ended)
            or not plan["created_unix"] <= ended <= evidence["queried_unix"]
        ):
            raise RuntimeError("Invalid local termination window")
        provider = item["provider"]
        task = provider["task_info"]
        resources = provider["resource_info"]
        if (
            provider["id"] != sandbox_id or provider["app_id"] != REPAIR_APP_ID
            or not finite_number(provider["created_at"])
            or not plan["created_unix"] <= provider["created_at"] <= ended
            or task["result"]["status"] != "GENERIC_STATUS_TERMINATED"
            or item["terminal_result"]["result"]["status"] != "GENERIC_STATUS_TERMINATED"
            or item["terminal_result"]["metadata"]["app_id"] != REPAIR_APP_ID
            or resources["gpu_type"] != plan["gpu"]
            or resources["milli_cpu"]["value"] != 4000
            or resources["milli_cpu_max"] != 4000
            or resources["memory_mb"]["value"] != 65536
            or resources["memory_mb_max"] != 65536
        ):
            raise RuntimeError("Session is active or provider resources/identity differ")
        if plan["never_scheduled"]:
            if any(task.get(key) for key in ("id", "started_at", "finished_at")):
                raise RuntimeError("Canceled H200 unexpectedly acquired a task")
            if type(local.get("exit_code")) is not int or local["exit_code"] != 137:
                raise RuntimeError("Missing H200 terminal confirmation")
        elif (
            not finite_number(task.get("started_at"))
            or not finite_number(task.get("finished_at"))
            or not provider["created_at"] <= task["started_at"] <= task["finished_at"]
            or not task["finished_at"] <= min(ended + 300, evidence["queried_unix"])
        ):
            raise RuntimeError("Provider completion exceeds the closed-session envelope")
        rate = (
            Decimal(RECONCILIATION_CAPS["gpu_hour_cost_" + plan["gpu"].lower()])
            + 4 * Decimal(RECONCILIATION_CAPS["cpu_hour_cost_sandbox"])
            + 64 * Decimal(RECONCILIATION_CAPS["mem_gib_hour_cost_sandbox"])
        )
        window_end = task["finished_at"] if version >= 3 and not plan["never_scheduled"] else ended
        bound = (
            Decimal(str(window_end)) - Decimal(str(plan["created_unix"]))
            + basis["grace_seconds"]
        ) * rate / 3600
        allowance = Decimal(str(plan["reconciled_reserved_usd"]))
        if bound + Decimal(str(plan.get("egress_allowance_usd", 0))) > allowance:
            raise RuntimeError("Audited reserve no longer covers the compute envelope")
        cost = item["usage"].get("cost")
        if cost is not None:
            reported = Decimal(str(cost))
            if not reported.is_finite() or not 0 <= reported <= allowance:
                raise RuntimeError("Reported usage exceeds the audited reserve")
        matches = [i for i, entry in enumerate(data["entries"][:count]) if (
            entry["created_unix"] == plan["created_unix"]
            and entry["kind"] == plan.get(
                "original_kind", plan["gpu"].lower()
                + "_sandbox_max_1800_seconds_including_overhead",
            )
            and entry["reserved_usd"] == plan["original_reserved_usd"]
        )]
        if len(matches) != 1:
            raise RuntimeError("Closed session does not identify one original reservation")
        replacements[matches[0]] = allowance
    return replacements, evidence["queried_unix"]


def encumbered_usd(data, ledger=LEDGER):
    try:
        if data["usage_ceiling_usd"] != 20 or data["reservation_ceiling_usd"] != CEILING:
            raise RuntimeError("Unexpected task budget ceiling")
        amounts = []
        for entry in data["entries"]:
            amount = entry["reserved_usd"]
            if not finite_number(amount) or not 0 < amount <= 5:
                raise RuntimeError("Invalid original reservation")
            amounts.append(Decimal(str(amount)))
        references = data.get("reconciliations", [])
        if not isinstance(references, list) or len(references) > len(RECONCILIATION_PLANS):
            raise RuntimeError("Duplicate or invalid reconciliation")
        replaced = set()
        for version, reference in enumerate(references, 1):
            replacements, _ = validate_reconciliation(
                data, reference, Path(ledger).parent, version,
            )
            if version < 3 and replaced.intersection(replacements):
                raise RuntimeError("A reservation cannot be reconciled twice")
            if version >= 3:
                for index, amount in replacements.items():
                    plans = [plan for plan in RECONCILIATION_PLANS[version].values() if (
                        plan["created_unix"] == data["entries"][index]["created_unix"]
                    )]
                    if (
                        len(plans) != 1
                        or amounts[index] != Decimal(str(plans[0]["supersedes_reserved_usd"]))
                        or amount > amounts[index]
                    ):
                        raise RuntimeError("Terminal audit cannot supersede this reservation")
            replaced.update(replacements)
            for index, amount in replacements.items():
                amounts[index] = amount
        return sum(amounts, Decimal(0))
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
        raise RuntimeError("Invalid task budget reconciliation evidence") from exc


def reconcile_closed_sessions(evidence_path, ledger=LEDGER, version=1):
    """Apply only the audited reductions; originals and source receipts stay intact."""
    ledger, evidence_path = Path(ledger), Path(evidence_path)
    if type(version) is not int or version not in RECONCILIATION_PLANS:
        raise RuntimeError("Unknown reconciliation version")
    if evidence_path.parent.resolve() != ledger.parent.resolve():
        raise RuntimeError("Evidence must be stored beside the task ledger")
    with ledger.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(ledger.read_text())
        encumbered_usd(data, ledger)
        references = data.get("reconciliations", [])
        if len(references) != version - 1:
            raise RuntimeError(
                "Closed sessions have already been reconciled or a prior audit is absent"
            )
        receipt = {
            "kind": f"modal-closed-session-reconciliation-v{version}",
            "created_unix": time.time(),
            "original_entries_count": len(data["entries"]),
            "original_entries_sha256": content_sha(data["entries"]),
            "evidence_file": evidence_path.name, "evidence_sha256": file_sha(evidence_path),
            "rate_caps": RECONCILIATION_CAPS, **reconciliation_basis(version),
            "adjustments": RECONCILIATION_PLANS[version],
            "limitations": "Conservative usage encumbrance, not an invoice; retain all other "
            "reservations and noncompute margins. Missing usage is never treated as zero.",
        }
        if version > 1:
            receipt["prior_reconciliations"] = references
        path = ledger.parent / f"closed-session-reconciliation-v{version}.json"
        if path.exists():
            raise RuntimeError("Reconciliation receipt already exists; refusing overwrite")
        save(path, receipt)
        reference = {"file": path.name, "sha256": file_sha(path)}
        try:
            _, queried = validate_reconciliation(data, reference, ledger.parent, version)
            if not 0 <= time.time() - queried <= 300:
                raise RuntimeError("Provider evidence must be fresh before reconciliation")
            candidate = {**data, "reconciliations": [*references, reference]}
            total = encumbered_usd(candidate, ledger)
            if total > Decimal(str(CEILING)):
                raise RuntimeError("Reconciliation exceeds task ceiling")
        except Exception:
            path.unlink()
            raise
        save(ledger, candidate)
        return {"receipt": str(path), "sha256": reference["sha256"],
                "encumbered_usd": str(total)}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def reserve(kind, amount, ledger=LEDGER):
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = (
            json.loads(ledger.read_text())
            if ledger.exists()
            else {
                "usage_ceiling_usd": 20,
                "reservation_ceiling_usd": CEILING,
                "entries": [],
            }
        )
        if (
            not finite_number(amount) or not 0 < amount <= 5
            or encumbered_usd(data, ledger) + Decimal(str(amount)) > Decimal(str(CEILING))
        ):
            raise RuntimeError("Modal task budget cannot accommodate this complete reservation")
        if kind == SHORT_LAUNCH_KIND:
            audit_count = len(data.get("reconciliations", []))
            short_entries = [entry for entry in data["entries"] if entry["kind"] == kind]
            allowed = (
                audit_count == 2 and not short_entries
            ) or (
                audit_count == 3 and len(short_entries) == 1
                and short_entries[0]["created_unix"]
                == CLOSED_SESSIONS_V3["sb-4m2IqP6nMWSMMxG2uQl1sw"]["created_unix"]
            )
            if amount != 3.55 or not allowed:
                raise RuntimeError(
                    "Only one audited 1200-second B200 reservation per closure is permitted"
                )
        if kind == PRECISION_LAUNCH_KIND and (
            amount != 1.45 or len(data.get("reconciliations", [])) != 4
            or encumbered_usd(data, ledger) != Decimal("17.55")
            or any(entry["kind"] == kind for entry in data["entries"])
        ):
            raise RuntimeError(
                "Only one audited no-build 480-second precision reservation is allowed")
        entry = {"kind": kind, "reserved_usd": amount, "created_unix": time.time()}
        data["entries"].append(entry)
        save(ledger, data)
        return entry


def launch_envelope(gpu, timeout_seconds):
    if gpu == "B200" and timeout_seconds == 1200:
        return SHORT_LAUNCH_KIND, 3.55
    if gpu in ("H200", "B200") and timeout_seconds == 1800:
        return (gpu.lower() + "_sandbox_max_1800_seconds_including_overhead",
                5.0 if gpu == "B200" else 4.25)
    raise RuntimeError("Only 1800-second sessions or the audited 1200-second B200 are supported")


async def provider_reconciliation_evidence(version, directory):
    """Read provider metadata only; never start, stop, or resume a cloud resource."""
    from datetime import datetime, timezone

    from google.protobuf.json_format import MessageToDict
    from modal._workspace import _Workspace
    from modal.client import _Client
    from modal_proto import api_pb2

    plans = RECONCILIATION_PLANS[version]
    client = await _Client.from_env()
    workspace = _Workspace.from_context(client=client)
    await workspace.hydrate()
    if workspace.name != "surajmvr14":
        raise RuntimeError("Unexpected Modal workspace")
    rates = dict(await workspace.billing.rates())
    inventory, before = {}, None
    for _ in range(20):
        request = api_pb2.SandboxListRequest(app_id=REPAIR_APP_ID, include_finished=True)
        if before is not None:
            request.before_timestamp = before
        response = await asyncio.wait_for(client._stub.SandboxList(request), 25)
        for item in response.sandboxes:
            if item.app_id != REPAIR_APP_ID:
                raise RuntimeError("Provider returned a sandbox from another app")
            if item.id in plans:
                inventory[item.id] = MessageToDict(item, preserving_proto_field_name=True)
        if set(inventory) == set(plans):
            break
        if not response.sandboxes:
            raise RuntimeError("A closed sandbox is absent from provider inventory")
        oldest = min(item.created_at for item in response.sandboxes)
        if before is not None and oldest >= before:
            raise RuntimeError("Provider inventory pagination did not advance")
        before = oldest
    if set(inventory) != set(plans):
        raise RuntimeError("Provider inventory is incomplete")

    async def read_session(identifier, plan):
        request = api_pb2.SandboxGetStatsRequest(sandbox_id=identifier)
        request.since.FromDatetime(datetime.fromtimestamp(plan["created_unix"], timezone.utc))
        request.until.FromDatetime(datetime.now(timezone.utc))
        terminal, usage = await asyncio.gather(
            asyncio.wait_for(client._stub.SandboxWait(
                api_pb2.SandboxWaitRequest(sandbox_id=identifier, timeout=0),
            ), 25),
            asyncio.wait_for(client._stub.SandboxGetStats(request), 25),
        )
        return identifier, dict(
            provider=inventory[identifier],
            terminal_result=MessageToDict(terminal, preserving_proto_field_name=True),
            usage=MessageToDict(usage, preserving_proto_field_name=True),
            local_receipt=dict(file=plan["local_receipt"],
                               sha256=file_sha(directory / plan["local_receipt"])),
        )

    sandboxes = dict(await asyncio.gather(*(read_session(k, p) for k, p in plans.items())))
    return dict(app_id=REPAIR_APP_ID, workspace=workspace.name, queried_unix=time.time(),
                rates={key: str(rates[key]) for key in RECONCILIATION_CAPS},
                sandboxes=sandboxes)


def snapshot_reconciliation_evidence(output, ledger=LEDGER, version=2):
    """Write new local evidence only; the ledger and prior receipts remain unchanged."""
    ledger, output = Path(ledger), Path(output)
    if type(version) is not int or version not in RECONCILIATION_PLANS:
        raise RuntimeError("Unknown reconciliation version")
    if output.parent.resolve() != ledger.parent.resolve() or output.exists():
        raise RuntimeError("Choose a new evidence file beside the ledger")
    data = json.loads(ledger.read_text())
    encumbered_usd(data, ledger)
    if len(data.get("reconciliations", [])) != version - 1:
        raise RuntimeError("Snapshot must follow the prior reconciliation")
    if version in (2, 3, 4):
        identifier = (
            {2: "sb-MYnGRfNEgrKSgBTVeRSybl", 3: "sb-4m2IqP6nMWSMMxG2uQl1sw",
             4: "sb-vaSWWNj3M7UZveEaNCr69u"}[version]
        )
        sealed = ledger.parent / RECONCILIATION_PLANS[version][identifier]["local_receipt"]
        if not sealed.exists():
            source = ledger.parent / "session.json"
            value = json.loads(source.read_text())
            if value.get("sandbox_id") != identifier or not finite_number(
                value.get("terminated_unix")
            ):
                raise RuntimeError(
                    "Current session is not the audited closed session; cannot seal evidence"
                )
            with sealed.open("x") as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write("\n")
    proof = asyncio.run(provider_reconciliation_evidence(version, ledger.parent))
    with output.open("x") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return {"evidence_file": str(output), "sha256": file_sha(output),
            "ledger_changed": False, "reconciliation_version": version}


def download_weights():
    """CPU-only bounded image build; weights never cross back to the user's Mac."""
    import hashlib
    import json
    from importlib.metadata import version
    from pathlib import Path

    from huggingface_hub import snapshot_download

    expected = {"vllm": "0.28.0", "transformers": "5.10.4"}
    installed = {name: version(name) for name in expected}
    if any(installed[k].split("+", 1)[0] != v for k, v in expected.items()):
        raise RuntimeError(f"Unexpected serving package versions: {installed}")
    path = Path(
        snapshot_download(
            repo_id="mit-han-lab/Qwen3.8-27B-PEAR",
            revision="65176e435e5fa80a059ebfafaf8215e6ad00a83e",
            cache_dir="/opt/pear-hf",
            max_workers=8,
            allow_patterns=["*.json", "*.jinja", "*.safetensors"],
        )
    )
    index = json.loads((path / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    weights = []
    for name in names:
        file = path / name
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                digest.update(chunk)
        weights.append({"name": name, "bytes": file.stat().st_size, "sha256": digest.hexdigest()})
    manifest = {
        "model_id": "mit-han-lab/Qwen3.8-27B-PEAR",
        "revision": path.name,
        "snapshot": str(path),
        "packages": installed,
        "weights": weights,
        "assets": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.iterdir()
            if p.suffix in (".json", ".jinja")
        },
    }
    Path("/opt/pear-weights.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                "download_complete": True,
                "revision": path.name,
                "weight_bytes": sum(x["bytes"] for x in weights),
                "packages": installed,
            }
        )
    )


def make_image():
    return (
        modal.Image.from_registry(
            REGISTRY,
            setup_dockerfile_commands=["RUN ln -s /usr/bin/python3 /usr/local/bin/python"],
        )
        .entrypoint([])
        .pip_install("transformers==5.10.4")
        .run_function(download_weights, cpu=(2, 2), memory=(8192, 8192), timeout=900)
        .add_local_file(ROOT / "scripts/serve_pear_modal.py", "/opt/serve_pear_modal.py", copy=True)
    )


def workspace_info():
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != "surajmvr14":
        raise RuntimeError("Unexpected Modal workspace; do not use another account's credits")
    rates = dict(workspace.billing.rates())
    required = {
        k: float(rates[k])
        for k in (
            "gpu_hour_cost_h200",
            "gpu_hour_cost_b200",
            "cpu_hour_cost_sandbox",
            "mem_gib_hour_cost_sandbox",
            "cpu_hour_cost",
            "mem_gib_hour_cost",
            "egress_gib_cost",
        )
    }
    if (
        any(not math.isfinite(rate) or rate <= 0 for rate in required.values())
        or required["gpu_hour_cost_h200"] > 4.55
        or required["gpu_hour_cost_b200"] > 6.25
        or required["cpu_hour_cost_sandbox"] > 0.142
        or required["mem_gib_hour_cost_sandbox"] > 0.0241
        or required["cpu_hour_cost"] > 0.048
        or required["mem_gib_hour_cost"] > 0.0081
        or required["egress_gib_cost"] > 0.041
    ):
        raise RuntimeError("Rates exceed the reviewed reservation envelope")
    summary = dataclasses.asdict(workspace.billing.summary())
    result = {
        "workspace": workspace.name,
        "rates": required,
        "billing_summary": summary,
        "checked_unix": time.time(),
        "sdk_version": modal.__version__,
    }
    save(RUN / "account-check.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("inspect", "build", "build-server", "launch", "status", "collect", "stop",
                 "snapshot-reconciliation", "reconcile"),
    )
    parser.add_argument("--gpu", choices=("H200", "B200"), default="H200")
    parser.add_argument("--timeout-seconds", type=int, choices=(1200, 1800), default=1800)
    parser.add_argument("--reconciliation-version", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.command == "launch":
        reservation_kind, reservation_usd = launch_envelope(args.gpu, args.timeout_seconds)
    elif args.timeout_seconds != 1800:
        parser.error("--timeout-seconds applies only to launch")
    if args.command in ("snapshot-reconciliation", "reconcile"):
        if args.evidence is None:
            parser.error("--evidence is required for reconciliation commands")
        operation = (snapshot_reconciliation_evidence if args.command == "snapshot-reconciliation"
                     else reconcile_closed_sessions)
        print(json.dumps(operation(args.evidence, version=args.reconciliation_version), indent=2))
        return
    RUN.mkdir(parents=True, exist_ok=True)
    session_path = RUN / "session.json"
    if args.command == "inspect":
        print(json.dumps(workspace_info(), default=str, indent=2))
        return
    if args.command in ("build", "build-server", "launch"):
        workspace_info()
        if session_path.exists() and args.command != "build-server":
            previous = json.loads(session_path.read_text())
            if modal.Sandbox.from_id(previous["sandbox_id"]).poll() is None:
                raise RuntimeError("A diagnostic sandbox is already active")
        app = modal.App.lookup(APP, create_if_missing=True)
        if args.command == "build-server":
            previous_image = json.loads((RUN / "image.json").read_text())
            if previous_image["registry"] != REGISTRY or previous_image["revision"] != REVISION:
                raise RuntimeError("Cannot extend an unverified base image")
            reserve("cpu_copy_server_layer_only", 0.05)
            server_sha = hashlib.sha256(
                (ROOT / "scripts/serve_pear_modal.py").read_bytes()
            ).hexdigest()
            save(RUN / (previous_image["image_id"] + ".json"), previous_image)
            with modal.enable_output():
                image = modal.Image.from_id(previous_image["image_id"]).add_local_file(
                    ROOT / "scripts/serve_pear_modal.py", "/opt/serve_pear_modal.py", copy=True
                ).build(app)
            save(RUN / "image.json", dict(
                image_id=image.object_id, registry=REGISTRY, model_id=MODEL,
                revision=REVISION, server_source_sha256=server_sha,
                base_image_id=previous_image["image_id"],
            ))
            print("Updated server layer prepared; no GPU sandbox launched")
            return
        if args.command == "build":
            reserve("cpu_image_build_max_900_seconds", 1.5)
            server_sha = hashlib.sha256(
                (ROOT / "scripts/serve_pear_modal.py").read_bytes()
            ).hexdigest()
            with modal.enable_output():
                image = make_image().build(app)
            save(
                RUN / "image.json",
                {
                    "image_id": image.object_id,
                    "registry": REGISTRY,
                    "model_id": MODEL,
                    "revision": REVISION,
                    "server_source_sha256": server_sha,
                },
            )
            print("CPU image prepared; no GPU sandbox launched")
            return
        image_record = json.loads((RUN / "image.json").read_text())
        server_sha = hashlib.sha256((ROOT / "scripts/serve_pear_modal.py").read_bytes()).hexdigest()
        if (
            image_record["registry"] != REGISTRY
            or image_record["revision"] != REVISION
            or image_record.get("server_source_sha256") != server_sha
        ):
            raise RuntimeError("Image record differs from the reviewed model/runtime")
        reserve(reservation_kind, reservation_usd)
        # This ephemeral key is never written into public manifests or printed.
        key = secrets.token_urlsafe(40)
        keyfile = RUN / "api-key"
        descriptor = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(key)
        created = time.time()
        sandbox = modal.Sandbox.create(
            "python",
            "/opt/serve_pear_modal.py",
            app=app,
            image=modal.Image.from_id(image_record["image_id"]),
            gpu=args.gpu,
            cpu=(4, 4),
            memory=(65536, 65536),
            timeout=args.timeout_seconds,
            encrypted_ports=[8000],
            secrets=[modal.Secret.from_dict({"PEAR_DIAGNOSTIC_KEY": key})],
            env={
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_CACHE": "/opt/pear-hf",
                "VLLM_NO_USAGE_STATS": "1",
                "DO_NOT_TRACK": "1",
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
            },
        )
        session = {
            "sandbox_id": sandbox.object_id,
            "created_unix": created,
            "hard_timeout_seconds": args.timeout_seconds,
            "conservative_local_deadline_unix": created + args.timeout_seconds,
            "model_id": MODEL,
            "revision": REVISION,
            "image_id": image_record["image_id"],
            "gpu": args.gpu,
            "cpu_limit": 4,
            "memory_limit_mib": 65536,
        }
        save(session_path, session)
        try:
            session["url"] = sandbox.tunnels()[8000].url
            save(session_path, session)
        except BaseException:
            sandbox.terminate()
            raise
        print(json.dumps(session, indent=2))
        return
    session = json.loads(session_path.read_text())
    sandbox = modal.Sandbox.from_id(session["sandbox_id"])
    if args.command == "collect":
        collected = []
        for name in ("pear-server-manifest.json", "pear-vllm.log"):
            try:
                content = sandbox.filesystem.read_text("/tmp/" + name)
            except Exception as exc:
                print(json.dumps({"file": name, "unavailable": type(exc).__name__}))
                continue
            (RUN / name).write_text(content)
            collected.append(name)
        request = urllib.request.Request(
            session["url"] + "/health",
            headers={"Authorization": "Bearer " + (RUN / "api-key").read_text()},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                health = response.status
        except urllib.error.HTTPError as exc:
            health = exc.code
        except (urllib.error.URLError, TimeoutError):
            health = "unreachable"
        print(json.dumps({"collected": collected, "health": health}))
    if args.command == "stop":
        sandbox.terminate()
        session["terminated_unix"] = time.time()
        save(session_path, session)
    print(
        json.dumps(
            {
                "sandbox_id": sandbox.object_id,
                "exit_code": sandbox.poll(),
                "local_seconds_remaining": max(
                    0, session["conservative_local_deadline_unix"] - time.time()
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
