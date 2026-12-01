"""Read-only closeout of this PEAR repair app; writes one local usage receipt.

Run from the repository with .venv-modal/bin/python. No resources are launched,
stopped, resumed, or changed. No workspace-wide billing totals are requested.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

APP_ID = "ap-k34KiPzng7h8qxnHuAne0w"
WORKSPACE = "surajmvr14"
START = datetime(2026, 12, 1, 4, 32, tzinfo=timezone.utc)
DIRECTORY = Path(__file__).resolve().parents[1] / "runs/pear-vision-repair-20261130/modal"
TERMINAL = {
    "GENERIC_STATUS_" + name for name in (
        "SUCCESS", "FAILURE", "TERMINATED", "TIMEOUT", "INIT_FAILURE", "INTERNAL_FAILURE",
        "IDLE_TIMEOUT", "MEMORY_MANAGER_EVICTION", "MEMORY_THRASHING_EVICTION", "KERNEL_OOM_KILL",
    )
}


def local_session_ids(directory=DIRECTORY):
    paths = sorted(set(directory.glob("session*.json")) | {directory / "h200-canceled.json"})
    found = {}
    for path in paths:
        if not path.exists():
            continue
        value = json.loads(path.read_text())
        identifier = value.get("sandbox_id")
        if not isinstance(identifier, str) or not identifier.startswith("sb-"):
            raise ValueError(f"Invalid sandbox identity in {path.name}")
        found.setdefault(identifier, []).append(path.name)
    return found


def reported_sum(records):
    total = Decimal(0)
    count = 0
    for record in records:
        if record.get("cost") is not None:
            value = Decimal(str(record["cost"]))
            if not value.is_finite() or value < 0:
                raise ValueError("Invalid provider-reported cost")
            total += value
            count += 1
    return str(total), count


def summarize(inventory, expected_ids, sandbox_records, billing_rows, inventory_complete):
    """Lifetime statistics are diagnostic only; add just disjoint time windows."""
    known = set(inventory)
    missing = sorted(set(expected_ids) - known)
    gpu_ids = sorted(k for k, value in inventory.items() if value.get("gpu_type"))
    unclosed = [k for k in gpu_ids if (
        sandbox_records.get(k, {}).get("terminal_status") not in TERMINAL
    )]
    completed, count = reported_sum(billing_rows)
    recent, recent_count = reported_sum(
        [record.get("current_partial_hour", {}) for record in sandbox_records.values()]
    )
    return dict(
        all_task_gpus_confirmed_closed=bool(gpu_ids) and inventory_complete
        and not missing and not unclosed,
        discovered_gpu_count=len(gpu_ids), gpu_ids=gpu_ids,
        unclosed_or_unverified_gpu_ids=unclosed, missing_local_session_ids=missing,
        reported_completed_hour_app_usd=completed, completed_hour_rows=count,
        reported_current_partial_hour_sandbox_usd=recent,
        current_partial_hour_sandboxes_with_cost=recent_count,
        reported_nonoverlapping_subtotal_usd=str(Decimal(completed) + Decimal(recent)),
        final_invoice_verified=False,
    )


async def collect(directory=DIRECTORY):
    # One asyncio loop throughout; no mixed synchronous SDK wrappers or polling waits.
    import modal
    from google.protobuf.json_format import MessageToDict
    from modal._workspace import _Workspace
    from modal.client import _Client
    from modal_proto import api_pb2

    client = await _Client.from_env()
    workspace = _Workspace.from_context(client=client)
    await workspace.hydrate()
    if workspace.name != WORKSPACE:
        raise RuntimeError("Unexpected Modal workspace")
    until = datetime.now(timezone.utc)
    boundary = until.replace(minute=0, second=0, microsecond=0)
    expected = local_session_ids(directory)
    inventory, errors = {}, []
    complete = False
    before = None
    for _ in range(20):
        request = api_pb2.SandboxListRequest(app_id=APP_ID, include_finished=True)
        if before is not None:
            request.before_timestamp = before
        try:
            response = await asyncio.wait_for(client._stub.SandboxList(request), 25)
        except Exception as exc:
            errors.append(dict(operation="app_scoped_sandbox_inventory", error=type(exc).__name__))
            break
        if not response.sandboxes:
            complete = True
            break
        for item in response.sandboxes:
            if item.app_id != APP_ID:
                raise RuntimeError("Provider returned a sandbox outside the requested app")
            if item.created_at < START.timestamp() and item.id not in expected:
                continue
            raw = MessageToDict(item, preserving_proto_field_name=True)
            task = raw.get("task_info", {})
            inventory[item.id] = dict(
                created_at=item.created_at, gpu_type=raw.get("resource_info", {}).get("gpu_type"),
                task_id=task.get("id"), started_at=task.get("started_at"),
                finished_at=task.get("finished_at"),
                inventory_status=task.get("result", {}).get("status"),
            )
        oldest = min(item.created_at for item in response.sandboxes)
        if oldest < START.timestamp():
            complete = True
            break
        if before is not None and oldest >= before:
            errors.append(dict(operation="sandbox_inventory", error="PaginationDidNotAdvance"))
            break
        before = oldest

    async def stats(identifier, since):
        request = api_pb2.SandboxGetStatsRequest(sandbox_id=identifier)
        request.since.FromDatetime(since)
        request.until.FromDatetime(until)
        try:
            raw = MessageToDict(
                await asyncio.wait_for(client._stub.SandboxGetStats(request), 25),
                preserving_proto_field_name=True,
            )
            return {k: raw[k] for k in (
                "cost", "cost_by_resource", "duration_hours", "billed_cpu_core_seconds",
                "billed_memory_gib_seconds", "since", "until", "num_datapoints",
            ) if k in raw}
        except Exception as exc:
            return dict(error=type(exc).__name__)

    async def sandbox(identifier):
        async def terminal():
            try:
                response = await asyncio.wait_for(client._stub.SandboxWait(
                    api_pb2.SandboxWaitRequest(sandbox_id=identifier, timeout=0),
                ), 25)
                raw = MessageToDict(response, preserving_proto_field_name=True)
                if raw.get("metadata", {}).get("app_id") != APP_ID:
                    raise RuntimeError("Terminal result has wrong app identity")
                return dict(terminal_status=raw.get("result", {}).get("status"),
                            terminal_checked_utc=datetime.now(timezone.utc).isoformat())
            except Exception as exc:
                return dict(terminal_error=type(exc).__name__)
        lifetime, partial, state = await asyncio.gather(
            stats(identifier, START), stats(identifier, max(START, boundary)), terminal(),
        )
        return identifier, dict(non_additive_lifetime_statistics=lifetime,
                                current_partial_hour=partial, **state)

    async def billing():
        request = api_pb2.WorkspaceBillingReportRequest(resolution="h", app_ids=[APP_ID])
        request.start_timestamp.FromDatetime(START)
        request.end_timestamp.FromDatetime(boundary)

        async def rows():
            values = []
            async for row in client._stub.WorkspaceBillingReport.unary_stream(request):
                if row.object_id != APP_ID:
                    raise RuntimeError("Billing result has wrong app identity")
                values.append(dict(
                    object_id=row.object_id, interval_start_utc=row.interval.ToJsonString(),
                    cost=row.cost, cost_by_resource=dict(row.cost_by_resource),
                ))
            return values
        try:
            return await asyncio.wait_for(rows(), 25), None
        except Exception as exc:
            return [], type(exc).__name__

    results = await asyncio.gather(billing(), *(sandbox(k) for k in inventory))
    billing_rows, billing_error = results[0]
    sandbox_records = dict(results[1:])
    if billing_error:
        errors.append(dict(operation="app_scoped_hourly_billing", error=billing_error))
    return dict(
        kind="modal-repair-final-usage-readonly-v1", app_id=APP_ID, workspace=WORKSPACE,
        sdk_version=modal.__version__, generated_utc=datetime.now(timezone.utc).isoformat(),
        requested_start_utc=START.isoformat(), usage_until_utc=until.isoformat(),
        completed_hour_end_utc=boundary.isoformat(), local_session_artifacts=expected,
        inventory_complete=complete, inventory=inventory, sandboxes=sandbox_records,
        completed_hour_app_billing=billing_rows, errors=errors,
        summary=summarize(inventory, expected, sandbox_records, billing_rows, complete),
        unknowns=[
            "Provider usage and billing can lag by minutes, including after termination.",
            "Missing cost is absent evidence, not proof of zero charges.",
            "The completed-hour report starts at 04:00 UTC because billing rounds 04:32 down; "
            "earlier app activity, if any, is not separable in this report.",
            "The current partial-hour subtotal contains only this app's sandbox statistics. "
            "Image-builder/function charges, egress, and other non-sandbox charges in that "
            "partial hour may be missing until its app billing row appears.",
            "Lifetime sandbox statistics overlap completed-hour app billing and are never added.",
            "Active or unverified sessions can accrue additional cost after usage_until_utc.",
            "This is gross reported usage, not reservations, credits, tax, or a finalized invoice.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--session-directory", type=Path, default=DIRECTORY,
                        help="Local session artifacts for this fixed, app-scoped audit")
    parser.add_argument("--require-closed", action="store_true")
    args = parser.parse_args()
    receipt = asyncio.run(collect(args.session_directory))
    path = args.output or args.session_directory / (
        "usage-closeout-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"
    )
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(receipt=str(path.resolve()), **receipt["summary"]), indent=2))
    if args.require_closed and not receipt["summary"]["all_task_gpus_confirmed_closed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
