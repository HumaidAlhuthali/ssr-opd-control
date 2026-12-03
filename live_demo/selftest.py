#!/usr/bin/env python3
"""End-to-end smoke test of the dashboard plumbing, no GPU or teacher needed (about 15 s).

    python live_demo/selftest.py

Starts a throwaway server on a free port, sends one short round through telemetry.py + hooks.py exactly the way
the real loop should (run_start, practice episodes with timed inferences, a tier, teacher calls, two candidates
with loss curves, a gate, a swap, a report test, a video upload), then runs check_feed.py on the result.
Exits 0 only if the contract check finds no ERROR. Run it on the RTX 4090 machine before wiring the real loop.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from live_demo import hooks  # noqa: E402
from live_demo.check_feed import check, fetch  # noqa: E402
from live_demo.telemetry import Telemetry  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tiny_mp4(path: Path) -> Path:
    """Any small mp4 from the repo, else a few bytes (the upload path is what is being tested)."""
    for cand in sorted((ROOT / "docs" / "assets").glob("*.mp4")):
        if cand.stat().st_size < 5_000_000:
            return cand
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    return path


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="live_demo_selftest_"))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen([sys.executable, str(ROOT / "live_demo" / "server.py"), "--data", str(tmp / "data"),
                            "--port", str(port), "--token", "selftest"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.STDOUT)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(url + "/api/health", timeout=1)
                break
            except Exception:                              # noqa: BLE001
                time.sleep(0.1)
        tel = Telemetry(url=url, src="rtx4090", token="selftest", spool=tmp / "spool-4090.jsonl", decision_window_s=0.5)
        l40 = Telemetry(url=url, src="l40s", token="selftest", spool=tmp / "spool-l40s.jsonl")
        hooks.start_run(tel, run_id="selftest", task="selftest", baseline_succ=10)
        time.sleep(1.0)        # the page reads only what arrives after run_start; let it reach the server first
        tel.emit("gpu", util=50, mem_gb=15.2, mem_total_gb=24.0)

        policy = hooks.timed(lambda obs: {"action": obs, "unsure": obs % 7 == 0}, tel, unsure=lambda o: o["unsure"])
        videos = hooks.VideoSchedule(min_gap_s=0)
        with hooks.Round(tel, 1) as rnd:
            steps = 0
            for i, start in enumerate([2, 3, 4, 5]):
                with tel.episode("practice", start_id=start, round=1, model="warm18") as res:
                    for k in range(12):
                        policy(k)
                    res.update(success=i % 2 == 0, student_steps=12)
                    steps += 12
            with tel.stage("tier", round=1) as st:
                st.result(demos=1, labels=2, student_steps=steps)
            with tel.teacher_call("demo_turn", round=1) as c:
                c.update(used=True)
            for _ in range(2):
                with tel.teacher_call("label", round=1) as c:
                    c.update(used=True)
            with tel.episode("demo", start_id=6, round=1) as res:
                res.update(success=True, teacher_steps=9)
            for cand, n in (("u400_s7", 400), ("u1600_s7", 1600)):
                with tel.stage("train", round=1, candidate=cand, steps=n, pool_states=34) as st:
                    for s in range(0, n + 1, n // 4):
                        st.progress(step=s, loss=round(1.2 * (0.3 + 0.7 * (1 - s / n)), 3))
            results = [("u400_s7", 12), ("u1600_s7", 14)]
            with tel.stage("gate", round=1, candidates=[c for c, _ in results]) as st:
                for cand, _ in results:
                    for start in range(10, 30):
                        with tel.episode("gate", start_id=start, round=1, model=f"R1 {cand}") as res:
                            res.update(success=start % 3 != 0, student_steps=20)
                st.result(**hooks.gate_fields(results, current_succ=5, margin=2))
            winner = hooks.gate_decision(results, current_succ=5)
            assert winner == "u1600_s7", winner
            with tel.stage("swap", round=1, candidate=winner) as st:
                st.result(ms=6.6)
            with tel.stage("report", round=1, model=f"R1 {winner}") as st:
                for start in range(30, 50):
                    with tel.episode("report", start_id=start, round=1, model=f"R1 {winner}") as res:
                        res.update(success=start % 2 == 0, student_steps=20)
                st.result(succ=10, n=20)
            hooks.deployed(tel, round=1, model=f"R1 {winner}", gate_succ=14, report_succ=10)
            if videos.want("report", 1, f"R1 {winner}"):
                tel.video(tiny_mp4(tmp / "clip.mp4"), round=1, kind="report", start_id=30, success=True,
                          model=f"R1 {winner}")
                videos.mark("report", 1, f"R1 {winner}")
            rnd.deployed, rnd.teacher_actions, rnd.student_actions = True, 9, steps
        # the page only reads events that arrive after run_start, so the L40S sample is sent after it
        l40.emit("gpu", util=8, mem_gb=41.3, mem_total_gb=48.0, teacher_up=True)
        time.sleep(1.2)                                    # let the 0.5 s decision window flush
        tel.close()
        l40.close()
        time.sleep(0.5)
        rp = check(fetch(url), url, None)
        rp.print()
        sys.exit(1 if rp.errors else 0)
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
