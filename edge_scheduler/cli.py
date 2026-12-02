"""Entry points (spec 17.1):

  python -m edge_scheduler.cli costs      --config configs/mock.yaml [--device rtx4090]
  python -m edge_scheduler.cli smoke      --config configs/mock.yaml
  python -m edge_scheduler.cli experiment --config configs/mock.yaml --policy value_aware --seeds 0 1 2
  python -m edge_scheduler.cli compare    --config configs/mock.yaml --policies main --seeds 0 1 2
  python -m edge_scheduler.cli profile    --config configs/gpu.yaml --output runs/profile.json

The CPU path never imports torch. `profile` imports it lazily and refuses to label CPU numbers as
target-device measurements.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from .config import Config, apply_dotted_overrides, load_config
from .opd_cost import OPDCostModel
from .planner import ABLATIONS, MAIN_COMPARISON, POLICY_NAMES


def _cfg(args) -> Config:
    cfg = load_config(args.config)
    if getattr(args, "set", None):
        apply_dotted_overrides(cfg, args.set)
    if getattr(args, "duration_s", None) is not None:
        cfg.mock.duration_s = args.duration_s
    return cfg


def _env_info() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}


def cmd_costs(args) -> int:
    cfg = _cfg(args)
    devices = [args.device] if args.device else list(cfg.cost_model.device_scale)
    bs = sorted(set(cfg.student_training.candidate_batch_sizes) | {cfg.value_planner.baseline_batch_size})
    period, guard = cfg.runtime.action_period_ms, cfg.runtime.inference_release_guard_ms
    print(f"PROXY cost table (placeholders until `cli profile`); action period {period} ms, guard {guard} ms\n")
    for dev in devices:
        cfg.cost_model.device = dev
        cm = OPDCostModel(cfg.cost_model)
        inf = cm.nominal_ms(__import__("edge_scheduler.runner", fromlist=["INFERENCE_KEY"]).INFERENCE_KEY)
        window = period - inf * 1.3 - guard
        print(f"== {dev}: inference p50 {inf:.1f} ms -> rough training window per period ~{window:.1f} ms")
        print(f"   {'objective':<11} {'B':>3} {'step p50 ms':>11} {'~ub ms':>7} {'fits?':>5} "
              f"{'mem MB':>7} {'teacher label ms':>16}  payload")
        for r in cm.table(bs):
            ub = r["train_step_p50_ms"] * 1.26 * cfg.resource_gate.runtime_safety_multiplier
            print(f"   {r['objective']:<11} {r['batch_size']:>3} {r['train_step_p50_ms']:>11.1f} {ub:>7.1f} "
                  f"{'yes' if ub < window else 'NO':>5} {r['train_step_mem_mb']:>7.0f} "
                  f"{r['teacher_label_latency_ms']:>16.0f}  {r['teacher_payload']}")
        print()
    return 0


def run_one(cfg: Config, policy: str, seed: int, out: Path | None, keep_events: bool = False) -> dict:
    from .mock_system import build_mock_runtime

    rt = build_mock_runtime(cfg, policy, seed, out_dir=out, keep_events=keep_events)
    t0 = time.perf_counter()
    summary = rt.run()
    summary["wall_s"] = round(time.perf_counter() - t0, 3)
    summary["eval_curve"] = rt.eval_curve
    rt.log.close()
    if out is not None:
        (out / f"{rt.run_id}.summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def cmd_smoke(args) -> int:
    cfg = _cfg(args)
    cfg.mock.duration_s = args.duration_s or 60.0
    ok = True
    for pol in ("idle_only", "value_aware"):
        s = run_one(cfg, pol, cfg.logging.deterministic_seed, None)
        s2 = run_one(cfg, pol, cfg.logging.deterministic_seed, None)
        det = s["event_digest"] == s2["event_digest"]
        ok &= det and s["inference"]["n"] > 0
        print(f"[smoke] {pol:<12} inferences={s['inference']['n']} miss={s['inference']['miss_fraction']} "
              f"steps={s['training']['steps']} train_gpu_s={s['training']['train_gpu_s']} "
              f"deterministic={det} wall={s['wall_s']}s")
    print("[smoke] OK" if ok else "[smoke] FAILED")
    return 0 if ok else 1


def _resolve_policies(spec: list[str]) -> list[str]:
    out: list[str] = []
    for p in spec:
        if p == "main":
            out += list(MAIN_COMPARISON)
        elif p == "ablations":
            out += list(ABLATIONS)
        elif p == "all":
            out += list(POLICY_NAMES)
        elif p in POLICY_NAMES:
            out.append(p)
        else:
            raise SystemExit(f"unknown policy {p!r}; choose from {POLICY_NAMES} or main/ablations/all")
    return list(dict.fromkeys(out))


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, float("nan")
    return m, 1.96 * statistics.stdev(xs) / len(xs) ** 0.5


def _row(policy: str, runs: list[dict]) -> dict:
    def col(f):
        return [f(r) for r in runs if f(r) is not None]

    def fmt(xs, nd=4):
        m, ci = _mean_ci(xs)
        return f"{m:.{nd}f}" + ("" if ci != ci else f" ±{ci:.{nd}f}")

    return {
        "policy": policy, "seeds": len(runs),
        "final_eval": fmt(col(lambda r: r["eval"]["final_weighted_eval_loss"])),
        "time_avg_eval": fmt(col(lambda r: r["eval"]["time_avg_weighted_eval_loss"])),
        "train_gpu_s": fmt(col(lambda r: r["training"]["train_gpu_s"]), 2),
        "probe_gpu_s": fmt(col(lambda r: r["training"]["probe_gpu_s"]), 2),
        "steps": fmt(col(lambda r: r["training"]["steps"]), 0),
        "miss_frac": fmt(col(lambda r: r["inference"]["miss_fraction"]), 4),
        "p99_e2e_ms": fmt(col(lambda r: r["inference"]["e2e_ms"].get("p99")), 2),
        "promotions": fmt(col(lambda r: r["versions"]["promotions"]), 0),
        "pred_mae": fmt(col(lambda r: r["estimator"]["pred_mae"]), 5),
    }


def write_table(rows: list[dict], path: Path | None) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    text = "\n".join(lines)
    if path:
        path.write_text(text + "\n")
    return text


def cmd_experiment(args, policies: list[str] | None = None) -> int:
    cfg = _cfg(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = policies or _resolve_policies(args.policies if hasattr(args, "policies") else [args.policy])
    (out / "config_resolved.json").write_text(json.dumps(
        {"config": cfg.to_dict(), "policies": policies, "seeds": args.seeds, "env": _env_info()}, indent=2))
    rows = []
    for pol in policies:
        runs = []
        for seed in args.seeds:
            s = run_one(cfg, pol, seed, out if not args.no_events else None)
            if args.no_events:
                (out / f"{s['run_id']}.summary.json").write_text(json.dumps(s, indent=2))
            runs.append(s)
            print(f"  {pol:<20} seed={seed} final_eval={s['eval']['final_weighted_eval_loss']} "
                  f"train_gpu_s={s['training']['train_gpu_s']} miss={s['inference']['miss_fraction']} "
                  f"wall={s['wall_s']}s", flush=True)
        rows.append(_row(pol, runs))
    print()
    print(write_table(rows, out / "comparison.md"))
    print(f"\nmock simulator results = engineering test, not robot task success. "
          f"Seeds: {args.seeds}; ±: 95% normal CI over seeds. Written to {out}/")
    return 0


def cmd_profile(args) -> int:
    from .profiling_torch import run_profile

    cfg = _cfg(args)
    return run_profile(cfg, args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="edge_scheduler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", default="configs/mock.yaml")
        p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. value_planner.ema_rate=0.3")
        p.add_argument("--duration-s", type=float, default=None)

    p = sub.add_parser("costs", help="print the proxy OPD cost table per device")
    common(p)
    p.add_argument("--device", default=None)
    p = sub.add_parser("smoke", help="short deterministic mock run")
    common(p)
    p = sub.add_parser("experiment", help="run one policy over seeds")
    common(p)
    p.add_argument("--policy", default="value_aware")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", default="runs/experiment")
    p.add_argument("--no-events", action="store_true", help="skip JSONL event logs (summaries only)")
    p = sub.add_parser("compare", help="run several policies over paired seeds")
    common(p)
    p.add_argument("--policies", nargs="+", default=["main"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default="runs/compare")
    p.add_argument("--no-events", action="store_true")
    p = sub.add_parser("profile", help="profile surrogate OPD ops with torch on this device")
    common(p)
    p.add_argument("--output", default="runs/profile.json")
    p.add_argument("--allow-cpu", action="store_true", help="permit a CPU/MPS dry run (marked non-target)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--chunk-tokens", type=int, default=56, help="action tokens per chunk (e.g. 7 dims x 8 steps)")
    p.add_argument("--vocab", type=int, default=256, help="action bins per token")
    p.add_argument("--feature-tokens", type=int, default=64)
    p.add_argument("--encoder-layers", type=int, default=8)

    args = ap.parse_args(argv)
    if args.cmd == "costs":
        return cmd_costs(args)
    if args.cmd == "smoke":
        return cmd_smoke(args)
    if args.cmd == "experiment":
        return cmd_experiment(args, _resolve_policies([args.policy]))
    if args.cmd == "compare":
        return cmd_experiment(args, _resolve_policies(args.policies))
    if args.cmd == "profile":
        return cmd_profile(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
