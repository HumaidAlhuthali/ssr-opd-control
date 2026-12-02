"""Spec test 3: a 4-step job pauses for inference between atomic steps and resumes without
duplicate gradient steps or duplicate reward attribution."""
from conftest import mock_cfg
from edge_scheduler.mock_system import build_mock_runtime


def test_four_step_job_yields_and_resumes_exactly_once():
    cfg = mock_cfg(20.0, value_planner={"baseline_batch_size": 16, "baseline_requested_steps": 4})
    rt = build_mock_runtime(cfg, "idle_only", 0, keep_events=True)
    rt.run()
    ev = rt.log.events
    done = [e for e in ev if e["event"] == "training_job_completed" and e.get("valid")]
    assert done
    jid = done[0]["job_id"]
    idx = [i for i, e in enumerate(ev) if e["event"] == "training_step_completed" and e["job_id"] == jid]
    assert [ev[i]["step_index"] for i in idx] == [0, 1, 2, 3]
    between = [e for e in ev[idx[0]:idx[-1]] if e["event"] == "inference_completed"]
    assert between, "job should have yielded to inference between its atomic steps"
    assert sum(e["event"] == "training_job_completed" and e["job_id"] == jid for e in ev) == 1
    versions = [ev[i]["student_version"] for i in idx]
    assert versions == sorted(set(versions))          # each step minted exactly one new version
    n_valid = sum(1 for e in ev if e["event"] == "training_job_completed" and e.get("valid"))
    assert rt.estimator.n_updates == n_valid           # one estimator update per completed job


def test_each_atomic_step_was_separately_admitted():
    cfg = mock_cfg(10.0, value_planner={"baseline_requested_steps": 4})
    rt = build_mock_runtime(cfg, "idle_only", 0, keep_events=True)
    rt.run()
    ok_train = sum(1 for e in rt.log.events if e["event"] == "admission" and e["allowed"] and e["op"] == "train_step")
    assert ok_train == rt.train_steps > 0
