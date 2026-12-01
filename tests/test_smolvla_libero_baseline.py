"""CPU-only tests: real RPC transport/cleanup, synthetic observation/action contracts."""

import base64
import copy
import importlib.util
import io
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "smolvla_baseline", Path(__file__).parents[1] / "scripts/smolvla_libero_baseline.py"
)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


def plan():
    return dict(
        execution_authorized=True,
        model_loading_authorized=True,
        cuda_execution_authorized=True,
        native_execution_authorized=True,
        training_authorized=False,
        wall_seconds=900,
        model_revision=baseline.MODEL_REVISION,
        lerobot_commit=baseline.LEROBOT_COMMIT,
        vlm_revision=baseline.VLM_REVISION,
        runner_sha256="a" * 64,
        native_worker_sha256="b" * 64,
        evaluation=dict(suite="libero_object", task_id=1, trial_ids=[0, 1, 3]),
    )


def state(z=0.3):
    return dict(eef_pos=[0.1, -0.2, z], eef_quat=[0, 0, 0, 1], gripper_qpos=[0.04, -0.04])


@pytest.mark.parametrize(
    "key",
    [
        "execution_authorized",
        "model_loading_authorized",
        "cuda_execution_authorized",
        "native_execution_authorized",
    ],
)
def test_every_execution_permission_is_enforced(key):
    value = plan()
    value[key] = False
    with pytest.raises(ValueError, match="authorization"):
        baseline.validate_plan(value)


@pytest.mark.parametrize(
    "patch",
    [
        {"wall_seconds": 901},
        {"training_authorized": True},
        {"model_revision": "other"},
        {"lerobot_commit": "other"},
        {"vlm_revision": "other"},
        {"evaluation": dict(suite="libero_object", task_id=1, trial_ids=[10])},
        {"evaluation": dict(suite="libero_goal", task_id=7, trial_ids=[40])},
        {"evaluation": dict(suite="libero_goal", task_id=8, trial_ids=[0])},
    ],
)
def test_baseline_cannot_expand_scope(patch):
    value = plan() | patch
    with pytest.raises(ValueError):
        baseline.validate_plan(value)


def test_explicit_goal_and_original_train_diagnostics():
    assert baseline.validate_plan(plan()) == [
        ("libero_object", 1, 0, 280),
        ("libero_object", 1, 1, 280),
        ("libero_object", 1, 3, 280),
    ]
    for task in (0, 7, 5):
        value = plan()
        value["evaluation"] = dict(suite="libero_goal", task_id=task, trial_ids=[0])
        assert baseline.validate_plan(value) == [("libero_goal", task, 0, 300)]


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_raw_image_and_proprio_adapter_does_not_rotate_or_change_units():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[0, 0] = [10, 20, 30]
    reply = {"images": [png(image), png(255 - image)], "raw_state": state()}
    observed = baseline.canonical_input(reply)
    np.testing.assert_array_equal(observed["pixels"]["image"], image)
    np.testing.assert_array_equal(observed["pixels"]["image2"], 255 - image)
    np.testing.assert_array_equal(observed["robot_state"]["eef"]["pos"], [0.1, -0.2, 0.3])
    np.testing.assert_array_equal(observed["robot_state"]["gripper"]["qpos"], [0.04, -0.04])
    reply["images"][0] = png(image[:100])
    with pytest.raises(ValueError, match="Raw camera"):
        baseline.canonical_input(reply)


@pytest.mark.parametrize(
    "change",
    [
        {"eef_pos": [0, 0]},
        {"eef_quat": [0, 0, 0, 0]},
        {"gripper_qpos": [float("nan"), 0]},
        {"eef_pos": [0, 0, float("inf")]},
    ],
)
def test_bad_native_state_fails(change):
    with pytest.raises(ValueError):
        baseline.validate_state(state() | change)


def trace():
    actions = [[0, 0, -0.2, 0, 0, 0, -1], [0, 0.5, 0, 0, 0, 0, 1]]
    before = dict(raw_state=state(), native_steps=2)
    after = dict(raw_state=state(0.1), native_steps=4, done=True, success=True)
    after["actions_executed"] = [
        dict(
            requested_native_action=actions[0],
            native_step=3,
            before_state=state(),
            after_state=state(0.2),
            done=False,
            success=False,
        ),
        dict(
            requested_native_action=actions[1],
            native_step=4,
            before_state=state(0.2),
            after_state=state(0.1),
            done=True,
            success=True,
        ),
    ]
    return before, actions, after


def test_native_prefix_early_success_and_exact_chain():
    before, actions, after = trace()
    baseline.audit_step(before, actions, after)
    baseline.audit_step(before, actions + [[0] * 7], after)
    after["done"] = False
    with pytest.raises(ValueError, match="partial chunk"):
        baseline.audit_step(before, actions + [[0] * 7], after)


@pytest.mark.parametrize("mutation", ["action", "count", "state", "terminal", "success"])
def test_native_chain_corruption_rejected(mutation):
    before, actions, after = trace()
    if mutation == "action":
        after["actions_executed"][0]["requested_native_action"] = [0] * 7
    elif mutation == "count":
        after["native_steps"] += 1
    elif mutation == "state":
        after["actions_executed"][1]["before_state"] = state(0.9)
    elif mutation == "terminal":
        after["actions_executed"][0]["done"] = True
    else:
        after["success"] = False
    with pytest.raises(ValueError):
        baseline.audit_step(before, actions, after)


def test_record_and_png_hash_binding(tmp_path):
    image = tmp_path / "camera.png"
    image.write_bytes(b"synthetic-image-bytes")
    path = tmp_path / "observation.json"
    baseline.save(
        path,
        {
            "raw_state": state(),
            "native_steps": 2,
            "image_sha256": {image.name: baseline.sha(image)},
        },
    )
    record = {"path": str(path), "sha256": baseline.sha(path)}
    baseline.verify_native_record(record, state(), 2, tmp_path)
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="image changed"):
        baseline.verify_native_record(record, state(), 2, tmp_path)


def test_download_assets_are_verified_and_cannot_escape(tmp_path):
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"fixture")
    receipt = tmp_path / "receipt.json"
    data = {"revision": "unit", "files": {weight.name: {"size": 7, "sha256": baseline.sha(weight)}}}
    baseline.save(receipt, data)
    baseline.verify_download(tmp_path, receipt, "unit")
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Asset mismatch"):
        baseline.verify_download(tmp_path, receipt, "unit")
    data["files"]["../outside"] = data["files"].pop(weight.name)
    baseline.save(receipt, data)
    with pytest.raises(ValueError, match="Unsafe"):
        baseline.verify_download(tmp_path, receipt, "unit")


def test_gpu_ownership_and_deadline_fail_before_runtime(monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "123, teacher\n")
    with pytest.raises(RuntimeError, match="already owned"):
        baseline.gpu_idle()
    with pytest.raises(TimeoutError):
        baseline.require_time(time.time() - 1)


def test_native_software_environment_preserves_learner_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(baseline.platform, "system", lambda: "Linux")
    inherited = {"CUDA_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": "/existing"}
    settings = dict(
        native_python=str(tmp_path / "envs/libero/bin/python"),
        pear_root=str(tmp_path / "pear"),
        repository_root=str(tmp_path),
    )
    environment = baseline.simulator_environment(settings, inherited)
    assert inherited == {"CUDA_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": "/existing"}
    assert environment["CUDA_VISIBLE_DEVICES"] == ""
    assert environment["LIBERO_CONFIG_PATH"] == str(tmp_path / "envs/libero/etc/libero")
    assert environment["LD_LIBRARY_PATH"] == str(tmp_path / "envs/mesa/lib") + ":/existing"
    assert environment["__EGL_VENDOR_LIBRARY_FILENAMES"].endswith("50_mesa.json")
    assert environment["GALLIUM_DRIVER"] == "llvmpipe"
    assert environment["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert environment["LP_NUM_THREADS"] == "4"
    assert environment["OMP_NUM_THREADS"] == "1"
    assert environment["XDG_RUNTIME_DIR"]


def test_task_and_terminal_evidence_does_not_turn_early_scene_end_into_failure():
    reply = dict(
        task=dict(suite="libero_object", task_id=1, trial_id=0),
        native_step_limit=280,
        native_steps=20,
        done=False,
        success=False,
        termination_reason=None,
    )
    baseline.validate_reply(reply, "libero_object", 1, 0, 280)
    with pytest.raises(ValueError, match="task/horizon"):
        baseline.validate_reply(reply, "libero_object", 1, 3, 280)
    reply.update(done=True, termination_reason="scene_done")
    with pytest.raises(ValueError, match="incomplete"):
        baseline.validate_reply(reply, "libero_object", 1, 0, 280)
    reply.update(native_steps=280, termination_reason="native_horizon")
    baseline.validate_reply(reply, "libero_object", 1, 0, 280)
    reply.update(native_steps=20, success=True, termination_reason="success")
    baseline.validate_reply(reply, "libero_object", 1, 0, 280)


def test_rpc_keeps_real_protocol_errors_and_times_out_without_native(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import json,sys,time\nfor line in sys.stdin:\n"
        " r=json.loads(line)\n"
        ' if r["command"]=="close": print("{}",flush=True);break\n'
        ' print(json.dumps({"error":"synthetic"}),flush=True)\n'
    )
    settings = dict(
        native_python=sys.executable,
        native_worker=str(script),
        pear_root=str(tmp_path),
        repository_root=str(tmp_path),
    )
    client = baseline.NativeClient(settings, tmp_path, time.time() + 5)
    try:
        with pytest.raises(RuntimeError, match="synthetic"):
            client.call({"command": "reset"})
    finally:
        client.close()
    assert client.process.poll() is not None


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_cleanup_removes_descendants_after_leader_exits(tmp_path):
    pid_file = tmp_path / "child.pid"
    command = (
        'import subprocess,sys; p=subprocess.Popen([sys.executable,"-c",'
        '"import time;time.sleep(30)"]);open(sys.argv[1],"w").write(str(p.pid))'
    )
    process = subprocess.Popen(
        [sys.executable, "-c", command, str(pid_file)], start_new_session=True
    )
    process.wait(timeout=3)
    child = int(pid_file.read_text())
    baseline.cleanup_group(process)
    # A terminated child may remain a zombie briefly; it must not be running.
    status = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True)
    assert not status.stdout.strip() or status.stdout.strip().startswith("Z")


@pytest.mark.parametrize("listing", ["", "123 Z\n456 S\n"])
def test_cleanup_permission_race_requires_no_live_group_members(monkeypatch, listing):
    def denied(*args):
        raise PermissionError("orphan reaping race")

    monkeypatch.setattr(baseline.os, "killpg", denied)
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout=listing))
    baseline.signal_owned_group(123, baseline.signal.SIGKILL)


def test_cleanup_does_not_hide_live_process_permission_failure(monkeypatch):
    def denied(*args):
        raise PermissionError("live group")

    monkeypatch.setattr(baseline.os, "killpg", denied)
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout="123 S\n123 Z\n"))
    with pytest.raises(PermissionError, match="live group"):
        baseline.signal_owned_group(123, baseline.signal.SIGKILL)


def test_tensor_digest_detects_changes_without_optimizing():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    before = baseline.model_digest(model)
    clone = copy.deepcopy(model)
    assert baseline.model_digest(clone) == before
    with torch.no_grad():
        clone.bias.add_(1)
    assert baseline.model_digest(clone) != before


def test_script_has_no_teacher_optimizer_or_macro_imports():
    source = Path(SPEC.origin).read_text()
    for forbidden in ("import httpx", "requests.post", "torch.optim", "MotionController"):
        assert forbidden not in source
    assert baseline.PROVENANCE["pear_distillation"] is False
    assert baseline.PROVENANCE["qualified_for_handoff"] is False
