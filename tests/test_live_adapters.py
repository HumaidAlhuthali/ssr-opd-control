"""Live (monotonic-clock, multi-threaded) path with dummy CPU adapters: wiring test, not a timing claim."""
import random
import threading
import time

from conftest import mock_cfg
from edge_scheduler.adapters import CallableGpuExecutor, LiveDriver
from edge_scheduler.candidates import CandidateGenerator
from edge_scheduler.clock import MonotonicClock
from edge_scheduler.experiences import ExperienceIndex, VisitationEstimator
from edge_scheduler.metrics import EventLogger
from edge_scheduler.planner import make_policy
from edge_scheduler.probes import ProbeManager
from edge_scheduler.runner import INFERENCE_KEY, SchedulerRuntime
from edge_scheduler.telemetry import MockTelemetry
from edge_scheduler.types import ProfileKey, SampleMeta

CL = ["A", "B", "C"]


class Infer:
    def infer(self, obs):
        time.sleep(0.002)
        return {"action": 0}


class Trainer:
    def prepare_batch(self, job, selection):
        return selection

    def train_one_step(self, batch):
        time.sleep(0.004)
        return 0.5


class Probe:
    def evaluate(self, version, cluster):
        time.sleep(0.001)
        return 1.0


def test_live_loop_serves_inference_and_trains_between_releases():
    cfg = mock_cfg(1.0, runtime={"clock": "monotonic", "max_poll_ms": 1.0},
                   value_planner={"baseline_batch_size": 8, "baseline_requested_steps": 1})
    index = ExperienceIndex(CL)
    for c in CL:
        for i in range(20):
            index.add_sample(SampleMeta(f"demo-{c}-{i}", c, c, 0, 0, False, 0, "train", "valid"))
    vis = VisitationEstimator(CL, 100, 1.0, 1000)
    gen = CandidateGenerator(CL, ["balanced"], [8], [1], "action_head", "forward_kl", 8)
    policy = make_policy("idle_only", cfg.value_planner, None, gen, "action_head", "forward_kl")
    probes = ProbeManager(CL, {c: 32 for c in CL}, 16)
    swaps = []
    ex = CallableGpuExecutor(Infer(), Trainer(), Probe(), promote_fn=lambda: swaps.append("p"),
                             rollback_fn=lambda: swaps.append("r"))
    tel = MockTelemetry(32 << 30, 6 << 30, lambda t: 50.0, lambda t: False)
    log = EventLogger("live", 0, "cpu", keep_events=True)
    from edge_scheduler.value_ema import HierarchicalEMAEstimator
    rt = SchedulerRuntime(cfg, clock=MonotonicClock(), executor=ex, telemetry=tel, policy=policy, index=index,
                          visitation=vis, estimator=HierarchicalEMAEstimator(CL, cfg.value_planner), probes=probes,
                          logger=log, rng_policy=random.Random(0), rng_batch=random.Random(1))
    for key, ms in [(INFERENCE_KEY, 3.0), (ProfileKey("train_step", "action_head", "forward_kl", 8), 6.0),
                    (ProfileKey("probe", "action_head", "-", 32), 2.0), (ProfileKey("promotion", "action_head"), 1.0)]:
        for _ in range(20):
            rt.profile.record(key, ms)
    rt.offline_initial_probe()

    delivered = []
    driver = LiveDriver(clock=rt.clock, deadline_ms=40.0, nominal_period_ms=50.0, jitter_ms=2.0, index=index,
                        visitation=vis, should_query=lambda r, s: True,
                        send_teacher_request=lambda qid, r, s: threading.Timer(
                            0.02, driver.submit_label, args=(qid, True, 20.0)).start(),
                        deliver_action=lambda r, s: delivered.append(r.request_id),
                        cluster_of=lambda obs: obs["task_id"])
    rt.attach_driver(driver)

    def robot():
        for i in range(16):
            driver.submit_observation({"task_id": CL[i % 3]})
            time.sleep(0.05)
        time.sleep(0.05)
        driver.stop()

    th = threading.Thread(target=robot)
    th.start()
    s = rt.run()
    th.join()
    assert len(delivered) == s["inference"]["n"] >= 14
    assert s["training"]["steps"] >= 1
    assert s["teacher"]["queries"] >= 14 and index.n_labeled() > 60
    assert s["versions"]["promotions"] == swaps.count("p")  # every promotion went through the GPU owner
