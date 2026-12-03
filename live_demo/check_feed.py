#!/usr/bin/env python3
"""Check that a live run's events give every dashboard panel what it needs. Python standard library only.

    python live_demo/check_feed.py                         # once, against http://127.0.0.1:8765
    python live_demo/check_feed.py --watch 30              # re-check every 30 s (leave it running in a terminal)
    python live_demo/check_feed.py --strict                # exit 1 if anything is an ERROR (use in scripts)
    python live_demo/check_feed.py --file runs/live_demo/events.jsonl    # check a saved log offline

It reads the server's event log (only the latest run_start onward) and reports, panel by panel:
  ERROR  the panel will be wrong or empty, or a held-out start was used for practice or teacher demos
  WARN   the panel works but something looks off (stale machine, slow inference, clock skew, ...)
  ok     what the panel is showing right now
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict

KINDS = {"practice", "demo", "gate", "report"}
STAGES = {"tier", "train", "gate", "swap", "report"}
DEFAULT_SPLITS = {"practice": (2, 9), "demo": (2, 9), "gate": (10, 29), "report": (30, 49)}


def fetch(url: str) -> list[dict]:
    with urllib.request.urlopen(url.rstrip("/") + "/api/events?since=0", timeout=10) as r:
        return json.loads(r.read())["events"]


def load_file(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def parse_range(v, default):
    """run_start may carry splits like {"practice": "2-9,1000-1499"}, "2-9" or [2, 9]. Returns the set of starts."""
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return set(range(int(v[0]), int(v[1]) + 1))
    if isinstance(v, str) and v.strip():
        out = set()
        for part in v.replace("–", "-").replace("..", "-").split(","):
            a, _, b = part.strip().partition("-")
            out |= set(range(int(a), int(b or a) + 1))
        return out
    return set(range(default[0], default[1] + 1))


def show(starts: set) -> str:
    """Compact text for a set of starts, e.g. 2–9, 1000–1499."""
    xs, out = sorted(starts), []
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(f"{xs[i]}–{xs[j]}" if j > i else f"{xs[i]}")
        i = j + 1
    return ", ".join(out)


class Report:
    def __init__(self):
        self.lines: list[tuple[str, str, str]] = []

    def add(self, level: str, panel: str, msg: str):
        self.lines.append((level, panel, msg))

    def err(self, panel, msg):
        self.add("ERROR", panel, msg)

    def warn(self, panel, msg):
        self.add("WARN", panel, msg)

    def ok(self, panel, msg):
        self.add("ok", panel, msg)

    @property
    def errors(self):
        return sum(1 for lv, _, _ in self.lines if lv == "ERROR")

    def print(self):
        width = max((len(p) for _, p, _ in self.lines), default=10)
        for lv, panel, msg in self.lines:
            print(f"{lv:5}  {panel:<{width}}  {msg}")
        n_w = sum(1 for lv, _, _ in self.lines if lv == "WARN")
        print(f"\n{self.errors} error(s), {n_w} warning(s)")


def check(events: list[dict], url: str | None, now: float | None) -> Report:
    rp = Report()
    i0 = max((i for i, e in enumerate(events) if e.get("type") == "run_start"), default=-1)
    if i0 < 0:
        rp.err("run", "no run_start event yet: the page stays on 'waiting for the run to start'")
        return rp
    run, ev = events[i0], events[i0:]
    now = now if now is not None else time.time()
    ended = next((e for e in ev if e.get("type") == "run_end"), None)
    t_last = max((e.get("t", 0) for e in ev), default=run["t"])
    ref = ended["t"] if ended else now

    # ---------------------------------------------------------------- run_start
    if run.get("simulated"):
        rp.warn("run", "run_start says simulated=true: this is the mock feed, not the real run")
    for k in ("planned_min", "machines", "baseline", "deadline_ms", "gate_margin", "steady"):
        if k not in run:
            rp.err("run", f"run_start is missing '{k}'")
    b = run.get("baseline") or {}
    if b and (b.get("n") != 40 or not isinstance(b.get("succ"), int)):
        rp.err("success", f"run_start.baseline should be {{succ: <int>, n: 40}}, got {b}")
    st = run.get("steady") or {}
    for k in ("rounds_without_deploy", "max_teacher_calls", "max_change"):
        if st and k not in st:
            rp.err("success", f"run_start.steady is missing '{k}'")
    if run.get("speed", 1) != 1:
        rp.warn("run", f"run_start.speed={run.get('speed')}: the real run should use 1")
    splits = {k: parse_range((run.get("splits") or {}).get(k), v) for k, v in DEFAULT_SPLITS.items()}
    if "demo" not in (run.get("splits") or {}):        # teacher demos run on failed practice starts
        splits["demo"] = splits["practice"]
    elapsed = (ref - run["t"]) / 60
    rp.ok("run", f"run started {elapsed:.1f} min ago" + (" and has ended" if ended else "")
          + f"; {len(ev)} events; planned {run.get('planned_min')} min")

    # ---------------------------------------------------------------- machines alive
    by_src = defaultdict(list)
    for e in ev:
        by_src[e.get("src", "?")].append(e)
    for src in ("rtx4090", "l40s"):
        es = by_src.get(src)
        if not es:
            rp.err("status strip", f"no events from src={src}" + (" (start gpu_agent.py --src l40s on the L40S)"
                                                                 if src == "l40s" else ""))
            continue
        age = ref - max(e.get("t", 0) for e in es)
        if not ended and age > 30:
            rp.warn("status strip", f"{src}: last event {age:.0f} s ago (the page shows 'No data' after 30 s)")
        skews = [e["rx"] - e["t"] for e in es[-200:] if isinstance(e.get("rx"), (int, float)) and "t" in e]
        if skews and run.get("speed", 1) == 1:      # a sped-up mock stamps its own times
            sk = sorted(skews)[len(skews) // 2]
            if abs(sk) > 2.0:
                rp.warn("status strip", f"{src}: clock differs from the dashboard machine by ~{sk:+.1f} s "
                                        "(sync clocks with chrony/ntp; the timeline uses each machine's clock)")
        gpus = [e for e in es if e.get("type") == "gpu"]
        if not gpus:
            rp.warn("status strip", f"{src}: no gpu events (run live_demo/gpu_agent.py --src {src})")
        else:
            g = gpus[-1]
            if g.get("error"):
                rp.warn("status strip", f"{src}: gpu_agent error: {g['error']}")
            elif src == "l40s" and g.get("teacher_up") is False:
                rp.err("status strip", "l40s: the PEAR server did not answer its health check")
            else:
                rp.ok("status strip", f"{src}: GPU {g.get('util')}%, {g.get('mem_gb')}/{g.get('mem_total_gb')} GB")

    # ---------------------------------------------------------------- rounds
    rounds = {}
    for e in ev:
        if e.get("type") in ("round_start", "round_end"):
            n = e.get("round")
            if not isinstance(n, int) or n < 1:
                rp.err("timeline", f"{e['type']} with round={n!r}: rounds are integers from 1")
                continue
            rounds.setdefault(n, {})[e["type"]] = e
    for n, r in sorted(rounds.items()):
        end = r.get("round_end")
        if end is None:
            continue
        if "deployed" not in end:
            rp.err("success", f"round_end {n} has no 'deployed' (needed for the steady-state check)")
        if ("teacher_actions" not in end or "student_actions" not in end) and end.get("ok") is not False:
            rp.warn("teacher", f"round_end {n} lacks teacher_actions/student_actions; the share bar falls back "
                               "to demo steps vs the tier's student steps")
    open_rounds = [n for n, r in rounds.items() if "round_end" not in r]
    if len(open_rounds) > 1:
        rp.err("timeline", f"rounds {sorted(open_rounds)} are all open: emit round_end before the next round_start")
    rp.ok("timeline", f"{len(rounds)} round(s); current {max(rounds) if rounds else '-'}")

    # ---------------------------------------------------------------- episodes
    eps, ep_err = {}, Counter()
    for e in ev:
        if e.get("type") != "episode":
            continue
        k, sid, eid = e.get("kind"), e.get("start_id"), e.get("id")
        if k not in KINDS:
            ep_err[f"kind={k!r} (use practice/demo/gate/report)"] += 1
            continue
        if not eid:
            ep_err["episode without an id"] += 1
            continue
        if not isinstance(sid, int) or sid not in splits[k]:
            held_out = isinstance(sid, int) and sid in (splits["gate"] | splits["report"])
            ep_err[f"{k} episode on start {sid!r} (expected {show(splits[k])})"
                   + (" [held-out]" if held_out and k in ("practice", "demo") else "")] += 1
        x = eps.setdefault(eid, {"kind": k, "start": None, "end": None})
        x[e.get("phase")] = e
    for msg, c in ep_err.items():
        leak = "[held-out]" in msg
        (rp.err if leak or "kind=" in msg or "id" in msg else rp.warn)("timeline", f"{c}× {msg}"
                                                                      + ("  <- held-out leak" if leak else ""))
    done = Counter()
    for eid, x in eps.items():
        end = x.get("end")
        if end is None:
            st0 = x.get("start")
            if st0 and not ended and ref - st0["t"] > 600:
                rp.warn("timeline", f"{x['kind']} episode {eid} started {(ref - st0['t']) / 60:.0f} min ago and never ended")
            continue
        done[x["kind"]] += 1
        if "success" not in end:
            rp.err("timeline", f"episode {eid} ended without 'success'")
        if x["kind"] == "practice" and "student_steps" not in end:
            ep_err["practice end without student_steps"] += 1
        if x["kind"] in ("gate", "report") and end.get("round") is None:
            rp.err("stages", f"{x['kind']} episode {eid} has no 'round' (the gate/report progress bars count by round)")
    prac = [x["end"] for x in eps.values() if x["kind"] == "practice" and x.get("end")]
    if prac:
        last20 = sorted(prac, key=lambda e: e["t"])[-20:]
        rp.ok("practice line", f"{len(prac)} practice episodes; last {len(last20)}: "
                               f"{sum(bool(e.get('success')) for e in last20)} solved")
    else:
        rp.warn("practice line", "no finished practice episodes yet")
    rp.ok("timeline", "finished episodes: " + ", ".join(f"{k} {done[k]}" for k in ("practice", "demo", "gate", "report")))
    if prac and not ended and ref - max(e["t"] for e in prac) > 120:
        rp.warn("practice line", f"no practice episode has finished for {(ref - max(e['t'] for e in prac)):.0f} s")

    # ---------------------------------------------------------------- teacher calls
    calls = {}
    for e in ev:
        if e.get("type") == "teacher":
            if e.get("kind") not in ("demo_turn", "label"):
                rp.err("teacher", f"teacher call kind={e.get('kind')!r} (use demo_turn or label)")
            if not e.get("id"):
                rp.err("teacher", "teacher event without an id")
                continue
            calls.setdefault(e["id"], {})[e.get("phase")] = e
    waiting = [c["start"] for c in calls.values() if "start" in c and "end" not in c]
    failed = [c["end"] for c in calls.values() if "end" in c and c["end"].get("ok") is False]
    if calls:
        rp.ok("teacher", f"{len(calls)} teacher calls, {len(failed)} failed, {len(waiting)} waiting")
    if waiting and not ended:
        oldest = max(ref - c["t"] for c in waiting)
        if oldest > 600:
            rp.warn("teacher", f"a teacher call has been waiting {oldest / 60:.0f} min (is PEAR stuck?)")
    if calls and len(failed) > 0.2 * len(calls):
        rp.warn("teacher", f"{len(failed)}/{len(calls)} teacher calls failed")

    # ---------------------------------------------------------------- inference timing
    dec = [e for e in ev if e.get("type") == "decisions"]
    if not dec:
        rp.err("inference", "no 'decisions' summaries: call tel.decision(latency_ms, handoff=...) on every student "
                            "forward pass")
    else:
        miss = [k for k in ("n", "p50_ms", "p99_ms", "max_ms", "late", "handoffs") if k not in dec[-1]]
        if miss:
            rp.err("inference", f"decisions summary missing {miss}")
        n = sum(e.get("n", 0) for e in dec)
        late = sum(e.get("late", 0) for e in dec)
        unsure = sum(e.get("handoffs", 0) for e in dec)
        tiers = [e for e in ev if e.get("type") == "stage" and e.get("name") == "tier" and e.get("phase") == "end"
                 and e.get("states") is not None and e.get("flagged") is not None]
        if tiers:      # the real loop reports 'unsure' per round from the tier: practice states above a fixed threshold
            unsure, n_u = sum(e["flagged"] for e in tiers), sum(e["states"] for e in tiers)
        else:
            n_u = n
        rp.ok("inference", f"{n} inferences, {100 * (1 - late / max(1, n)):.1f}% within "
                           f"{run.get('deadline_ms', 100)} ms; {100 * unsure / max(1, n_u):.1f}% flagged unsure"
                           + (" (tier counts)" if tiers else ""))
        if unsure == 0 and n > 500 and not tiers:
            rp.warn("teacher", "no inference was flagged unsure: pass handoff=<bool> to tel.decision, or the "
                               "'Model inferences flagged unsure' bars stay at 0")
        if not ended and ref - dec[-1]["t"] > 30:
            rp.warn("inference", f"last decisions summary {ref - dec[-1]['t']:.0f} s ago (student loop stopped?)")

    # ---------------------------------------------------------------- stages, loss, gate, deploys
    stage_seen = Counter()
    for e in ev:
        if e.get("type") == "stage":
            if e.get("name") not in STAGES:
                rp.warn("stages", f"stage name {e.get('name')!r} is not shown (shown: {sorted(STAGES)})")
            stage_seen[(e.get("name"), e.get("phase"))] += 1
            if e.get("name") == "train" and e.get("phase") == "start" and "steps" not in e:
                rp.warn("stages", "train start without 'steps' (no progress bar)")
            if e.get("name") == "gate" and e.get("phase") == "end":
                for k in ("results", "current", "margin", "deployed"):
                    if k not in e:
                        rp.err("stages", f"gate end (round {e.get('round')}) missing '{k}'")
                res, cur = e.get("results") or [], (e.get("current") or {}).get("succ")
                best = max((c.get("succ", -1) for c in res), default=None)
                if cur is not None and best is not None:
                    should = best >= cur + e.get("margin", run.get("gate_margin", 2))
                    if bool(e.get("deployed")) != should:
                        rp.err("stages", f"gate round {e.get('round')}: best {best}/20 vs current {cur}/20 with margin "
                                         f"{e.get('margin')} but deployed={e.get('deployed')!r}")
    losses = [e for e in ev if e.get("type") == "loss"]
    if stage_seen[("train", "end")] and not losses:
        rp.warn("loss", "candidates trained but no 'loss' events: call st.progress(step=..., loss=...) while training")
    elif losses:
        rp.ok("loss", f"{len({(e.get('round'), e.get('candidate')) for e in losses})} candidate curves")
    deploys = [e for e in ev if e.get("type") == "deployed"]
    for d in deploys:
        miss = [k for k in ("round", "model", "succ", "n", "val", "report") if k not in d]
        if miss:
            rp.err("success", f"deployed event (round {d.get('round')}) missing {miss}")
            continue
        if d["n"] != 40 or d["succ"] != d["val"][0] + d["report"][0]:
            rp.err("success", f"deployed round {d['round']}: succ {d['succ']}/{d['n']} should equal gate "
                              f"{d['val'][0]}/20 + report {d['report'][0]}/20")
    rp.ok("success", f"baseline {b.get('succ')}/{b.get('n')}; "
                     + (" → ".join(f"{d.get('succ')}/{d.get('n')}" for d in deploys) or "no model deployed yet"))

    # ---------------------------------------------------------------- videos
    vids = [e for e in ev if e.get("type") == "video"]
    if not vids:
        rp.warn("rollouts", "no videos yet")
    else:
        rp.ok("rollouts", f"{len(vids)} videos; newest round {vids[-1].get('round')}")
        for v in vids:
            if not v.get("url"):
                rp.err("rollouts", f"video event without url: {v}")
        if url:
            v = vids[-1]
            try:
                req = urllib.request.Request(url.rstrip("/") + v["url"], headers={"Range": "bytes=0-1"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    if r.status != 206:
                        rp.warn("rollouts", f"{v['url']} answered {r.status}, not 206 (seeking may fail in Safari)")
            except Exception as ex:                       # noqa: BLE001
                rp.err("rollouts", f"newest video {v.get('url')} not served: {ex}")
    notes = [e for e in ev if e.get("type") == "note" and e.get("level") in ("warn", "error")]
    for e in notes[-5:]:
        rp.warn("notes", e.get("text", ""))
    if not ended and now - t_last > 60:
        rp.err("run", f"no events at all for {now - t_last:.0f} s")
    return rp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--file", help="check a saved events.jsonl instead of the server")
    ap.add_argument("--watch", type=float, default=0, help="repeat every N seconds")
    ap.add_argument("--strict", action="store_true", help="exit 1 if there is any ERROR")
    a = ap.parse_args()
    while True:
        try:
            events = load_file(a.file) if a.file else fetch(a.url)
        except Exception as ex:                           # noqa: BLE001
            print(f"ERROR  cannot read events: {ex}")
            if not a.watch:
                sys.exit(1)
            time.sleep(a.watch)
            continue
        now = max((e.get("t", 0) for e in events), default=0) if a.file else None
        rp = check(events, None if a.file else a.url, now)
        if a.watch:
            print(f"\n=== {time.strftime('%H:%M:%S')} ===")
        rp.print()
        if not a.watch:
            sys.exit(1 if (a.strict and rp.errors) else 0)
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
