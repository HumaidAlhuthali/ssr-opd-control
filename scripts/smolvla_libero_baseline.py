#!/usr/bin/env python3
"""Bounded, frozen official SmolVLA baseline; no PEAR labels or optimization.

The pretrained checkpoint includes LIBERO data. These are runtime diagnostics,
not evidence of PEAR distillation or novel-task generalization.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import math
import os
import platform
import selectors
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

MODEL_REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
MODEL_SHA = "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"
LEROBOT_COMMIT = "b8869a0b230370b168a11afaeafb4264dd34c6fd"
VLM_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
CANONICAL_SOURCES = {
    "utils.py": "d1f9cc110a974ac5579a0b40edaa30e6123fff6c84d238cf9a37175f8f911435",
    "libero.py": "b6d10b93d0722bdcabb120d1c2578665f8fc51e9f8c66c791fc5ae2ca44e0e43",
}
PROVENANCE = {
    "experiment": "official_pretrained_smolvla_baseline",
    "pear_distillation": False,
    "upstream_dataset": "lerobot/libero",
    "pretraining_overlap": "LIBERO task/start overlap is unresolved; not a novel-task test.",
    "teacher_queries": 0,
    "optimizer_updates": 0,
    "qualified_for_handoff": False,
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def require_time(deadline):
    if not math.isfinite(deadline) or time.time() >= deadline:
        raise TimeoutError("Absolute baseline deadline reached")


def episodes(plan):
    request = plan["evaluation"]
    suite, task, trials = request["suite"], request["task_id"], request["trial_ids"]
    if suite == "libero_object" and task == 1 and trials == [0, 1, 3]:
        return [(suite, task, trial, 280) for trial in trials]
    if suite == "libero_goal" and task in (0, 7, 5) and trials == [0]:
        return [(suite, task, 0, 300)]
    raise ValueError("Only the explicitly reviewed TRAIN diagnostics are allowed")


def validate_plan(plan):
    for key in (
        "execution_authorized",
        "model_loading_authorized",
        "cuda_execution_authorized",
        "native_execution_authorized",
    ):
        if plan.get(key) is not True:
            raise ValueError(f"Missing explicit authorization: {key}")
    if plan.get("training_authorized") is not False:
        raise ValueError("This runner cannot train")
    if plan.get("wall_seconds") != 900:
        raise ValueError("The reviewed wall bound is exactly 900 seconds")
    if plan["model_revision"] != MODEL_REVISION or plan["lerobot_commit"] != LEROBOT_COMMIT:
        raise ValueError("Unreviewed checkpoint or source")
    if plan["vlm_revision"] != VLM_REVISION:
        raise ValueError("Unreviewed base VLM dependency")
    for key in ("native_worker_sha256", "runner_sha256"):
        if not isinstance(plan.get(key), str) or len(plan[key]) != 64:
            raise ValueError(f"Missing source pin: {key}")
    return episodes(plan)


def verify_download(directory, proof_path, revision):
    proof = json.loads(Path(proof_path).read_text())
    if proof["revision"] != revision:
        raise ValueError("Download revision mismatch")
    actual = {}
    for name, expected in proof["files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe asset name")
        path = Path(directory) / name
        if path.stat().st_size != expected["size"] or sha(path) != expected["sha256"]:
            raise ValueError(f"Asset mismatch: {name}")
        actual[name] = expected
    if "model.safetensors" not in actual:
        raise ValueError("Full model assets are required")
    return actual


def verify_inputs(plan):
    validate_plan(plan)
    root = Path(plan["lerobot_root"]).absolute()
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if commit != LEROBOT_COMMIT or dirty:
        raise ValueError("Pinned LeRobot checkout changed")
    for key in ("model_download_proof", "vlm_download_proof"):
        if sha(plan[key]) != plan[key + "_sha256"]:
            raise ValueError("Asset receipt changed")
    model = verify_download(plan["model_dir"], plan["model_download_proof"], MODEL_REVISION)
    vlm = verify_download(plan["vlm_dir"], plan["vlm_download_proof"], VLM_REVISION)
    if model["model.safetensors"]["sha256"] != MODEL_SHA:
        raise ValueError("Robotics checkpoint mismatch")
    if sha(__file__) != plan["runner_sha256"]:
        raise ValueError("Runner changed")
    if sha(plan["native_worker"]) != plan["native_worker_sha256"]:
        raise ValueError("Native worker changed")
    if not plan.get("native_source_hashes"):
        raise ValueError("Native environment source pins are required")
    for path, expected in plan["native_source_hashes"].items():
        if sha(path) != expected:
            raise ValueError("Native environment source changed")
    sources = {}
    for path in sorted((root / "src/lerobot").rglob("*.py")):
        sources[str(path.relative_to(root))] = sha(path)
    return {
        "model": model,
        "base_vlm": vlm,
        "lerobot_sources": sources,
        "runner_sha256": sha(__file__),
        "native_worker_sha256": sha(plan["native_worker"]),
        "native_source_hashes": plan["native_source_hashes"],
    }


def official_canonical(lerobot_root):
    """Use exact pinned pure functions without importing the simulator package."""
    from collections.abc import Mapping

    import numpy as np

    root = Path(lerobot_root) / "src/lerobot/sim/integrations"
    namespace = {
        "np": np,
        "Mapping": Mapping,
        "OBS_IMAGES": "observation.images",
        "OBS_IMAGE": "observation.image",
        "OBS_STATE": "observation.state",
        "OBS_ENV_STATE": "observation.environment_state",
        "OBS_STR": "observation",
    }
    for filename, names in (
        ("utils.py", {"canonical_observation"}),
        ("libero.py", {"canonical_observation", "_quat_to_axisangle"}),
    ):
        path = root / filename
        if sha(path) != CANONICAL_SOURCES[filename]:
            raise ValueError("Canonical observation source changed")
        nodes = [
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        if {node.name for node in nodes} != names:
            raise ValueError("Canonical observation functions missing")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        if filename == "utils.py":
            namespace["_canonical_observation"] = namespace.pop("canonical_observation")
    return namespace["canonical_observation"]


def validate_state(state):
    for key, size in (("eef_pos", 3), ("eef_quat", 4), ("gripper_qpos", 2)):
        row = state[key]
        if len(row) != size or not all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in row
        ):
            raise ValueError(f"Invalid native observation: {key}")
    if abs(sum(x * x for x in state["eef_quat"]) - 1) > 1e-3:
        raise ValueError("Native quaternion is not normalized")


def canonical_input(reply):
    import numpy as np
    from PIL import Image

    state = reply["raw_state"]
    validate_state(state)
    if len(reply["images"]) != 2:
        raise ValueError("Exactly two raw cameras are required")
    images = []
    for encoded in reply["images"]:
        image = np.array(Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))))
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("Raw camera must be 256x256 uint8 RGB")
        images.append(image)
    return {
        "pixels": dict(zip(("image", "image2"), images, strict=True)),
        "robot_state": {
            "eef": {"pos": np.asarray(state["eef_pos"]), "quat": np.asarray(state["eef_quat"])},
            "gripper": {"qpos": np.asarray(state["gripper_qpos"])},
        },
    }


def finite_action(action):
    if len(action) != 7 or not all(
        isinstance(x, (int, float)) and math.isfinite(x) for x in action
    ):
        raise ValueError("Expected a finite native seven-dimensional action")
    return action


def verify_native_record(record, state, step, root):
    path = Path(record["path"]).absolute()
    if not path.is_relative_to(Path(root).absolute()) or sha(path) != record["sha256"]:
        raise ValueError("Native observation record path/hash mismatch")
    payload = json.loads(path.read_text())
    if payload["raw_state"] != state or payload["native_steps"] != step:
        raise ValueError("Native observation record differs from action trace")
    for name, expected in payload["image_sha256"].items():
        if Path(name).name != name or sha(path.parent / name) != expected:
            raise ValueError("Native image changed")


def audit_step(before, requested, after, archive_root=None):
    trace = after["actions_executed"]
    if not 1 <= len(trace) <= len(requested) <= 10:
        raise ValueError("Invalid native execution count")
    if after["native_steps"] != before["native_steps"] + len(trace):
        raise ValueError("Native step accounting mismatch")
    if len(trace) < len(requested) and not after["done"]:
        raise ValueError("Unexplained partial chunk")
    state = before["raw_state"]
    for index, row in enumerate(trace):
        if (
            row["requested_native_action"] != requested[index]
            or row["native_step"] != before["native_steps"] + index + 1
        ):
            raise ValueError("Native actions differ from requested prefix")
        if row["before_state"] != state:
            raise ValueError("Native state chain discontinuity")
        validate_state(row["after_state"])
        if row["done"] and index != len(trace) - 1:
            raise ValueError("Actions executed after terminal state")
        if archive_root is not None:
            verify_native_record(
                row["before_observation_record"], state, row["native_step"] - 1, archive_root
            )
            verify_native_record(
                row["after_observation_record"],
                row["after_state"],
                row["native_step"],
                archive_root,
            )
        state = row["after_state"]
    if state != after["raw_state"] or trace[-1]["done"] != after["done"]:
        raise ValueError("Native final state mismatch")
    if trace[-1]["success"] != after["success"]:
        raise ValueError("Native success mismatch")
    if after.get("task") != before.get("task"):
        raise ValueError("Native task changed")


def validate_reply(reply, suite, task, trial, horizon):
    expected = {"suite": suite, "task_id": task, "trial_id": trial}
    if reply["task"] != expected or reply["native_step_limit"] != horizon:
        raise ValueError("Native task/horizon binding mismatch")
    if not 0 <= reply["native_steps"] <= horizon:
        raise ValueError("Native count outside horizon")
    expected_reason = (
        "success"
        if reply["success"]
        else "native_horizon"
        if reply["native_steps"] == horizon
        else "scene_done"
        if reply["done"]
        else None
    )
    if reply["termination_reason"] != expected_reason:
        raise ValueError("Native termination reason mismatch")
    if expected_reason == "scene_done":
        raise ValueError("Unexpected scene_done before full task horizon; incomplete episode")


def simulator_environment(plan, inherited=None):
    """Match the existing software-Mesa worker, without hiding the learner's GPU."""
    environment = dict(os.environ if inherited is None else inherited)
    prefix = Path(plan["native_python"]).absolute().parent.parent
    mesa = Path(environment.get("LIBERO_MESA_DIR", str(prefix.parent / "mesa")))
    environment.setdefault("LIBERO_CONFIG_PATH", str(prefix / "etc/libero"))
    environment["LD_LIBRARY_PATH"] = (
        str(mesa / "lib") + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
    )
    environment["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(
        mesa / "share/glvnd/egl_vendor.d/50_mesa.json"
    )
    environment["LIBGL_DRIVERS_PATH"] = str(mesa / "lib/dri")
    environment.update(
        GALLIUM_DRIVER="llvmpipe",
        LIBGL_ALWAYS_SOFTWARE="1",
        LP_NUM_THREADS="4",
        CUDA_VISIBLE_DEVICES="",
        PYTHONUNBUFFERED="1",
    )
    environment.setdefault("XDG_RUNTIME_DIR", f"/tmp/ssr-opd-xdg-{os.getuid()}")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"
    if platform.system() == "Darwin":
        for name in (
            "__EGL_VENDOR_LIBRARY_FILENAMES",
            "LIBGL_DRIVERS_PATH",
            "LIBGL_ALWAYS_SOFTWARE",
            "GALLIUM_DRIVER",
        ):
            environment.pop(name, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(Path(plan["pear_root"]).absolute()),
            str(Path(plan["repository_root"]).absolute() / "src"),
        )
    )
    return environment


def archive_observation(directory, reply):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    record = {key: value for key, value in reply.items() if key != "images"}
    record["images"] = []
    for index, encoded in enumerate(reply["images"]):
        path = directory / f"camera-{index}.png"
        path.write_bytes(base64.b64decode(encoded, validate=True))
        record["images"].append({"file": path.name, "sha256": sha(path)})
    save(directory / "observation.json", record)


class NativeClient:
    def __init__(self, plan, output, deadline):
        self.deadline = deadline
        self.log = (Path(output) / "native-worker.log").open("wb")
        environment = simulator_environment(plan)
        Path(environment["XDG_RUNTIME_DIR"]).mkdir(mode=0o700, parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [plan["native_python"], plan["native_worker"]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=environment,
        )  # Inherit the baseline's owned process group.
        self.buffer = b""

    def call(self, request):
        require_time(self.deadline)
        self.process.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                require_time(self.deadline)
                if not selector.select(max(0, self.deadline - time.time())):
                    raise TimeoutError("Native RPC deadline")
                block = os.read(self.process.stdout.fileno(), 65536)
                if not block:
                    raise RuntimeError("Native worker closed without a response")
                self.buffer += block
                if len(self.buffer) > 16 * 1024 * 1024:
                    raise ValueError("Native response exceeds bound")
        line, self.buffer = self.buffer.split(b"\n", 1)
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"Native worker: {reply['error']}: {reply.get('message', '')}")
        return reply

    def close(self):
        try:
            if self.process.poll() is None:
                self.deadline = min(self.deadline + 25, time.time() + 5)
                self.call({"command": "close"})
        finally:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
            self.log.close()


def gpu_idle():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    if output:
        raise RuntimeError("GPU is already owned by another compute process")
    return output


def model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(dtype=__import__("torch").uint8)
            .numpy()
            .tobytes()
        )
    return digest.hexdigest()


def run_worker(plan, output, deadline):
    require_time(deadline)
    inputs = verify_inputs(plan)
    save(output / "input-proof.json", inputs)
    gpu_idle()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import lerobot
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.utils import prepare_observation_for_inference

    installed = Path(lerobot.__file__).absolute()
    if not installed.is_relative_to(Path(plan["lerobot_root"]).absolute()):
        raise ValueError("Imported LeRobot differs from pinned checkout")
    torch.manual_seed(plan.get("seed", 7))
    np.random.seed(plan.get("seed", 7))
    cfg = PreTrainedConfig.from_pretrained(
        plan["model_dir"],
        local_files_only=True,
        trust_remote_code=False,
        cli_overrides=["--device=cpu", f"--vlm_model_name={Path(plan['vlm_dir']).absolute()}"],
    )
    if (cfg.chunk_size, cfg.n_action_steps, cfg.num_steps) != (50, 10, 10):
        raise ValueError("Official chunk/queue/flow configuration changed")
    if cfg.input_features["observation.state"].shape != (8,) or cfg.action_feature.shape != (7,):
        raise ValueError("Checkpoint state/action contract changed")
    require_time(deadline)
    policy = SmolVLAPolicy.from_pretrained(
        plan["model_dir"],
        config=cfg,
        strict=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    policy.eval()
    policy.requires_grad_(False)
    policy.to("cuda")
    torch.cuda.reset_peak_memory_stats()
    cfg.device = "cuda"
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=plan["model_dir"],
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": str(Path(plan["vlm_dir"]).absolute())},
            "device_processor": {"device": "cuda"},
        },
    )
    before_hash = model_digest(policy)
    dtype_counts = Counter()
    for parameter in policy.parameters():
        dtype_counts[str(parameter.dtype)] += parameter.numel()
    save(
        output / "runtime.json",
        {
            **PROVENANCE,
            "torch": torch.__version__,
            "lerobot_file": str(installed),
            "device": torch.cuda.get_device_name(0),
            "parameter_dtypes": dict(dtype_counts),
            "parameter_count": sum(dtype_counts.values()),
            "model_tensor_sha256_before": before_hash,
            "chunk_size": 50,
            "n_action_steps": 10,
            "flow_steps": 10,
            "use_amp": cfg.use_amp,
            "offline_runtime": True,
            "checkpoint_config_overrides": {
                "device": "cuda",
                "vlm_model_name": str(Path(plan["vlm_dir"]).absolute()),
            },
            "canonical_source_sha256": CANONICAL_SOURCES,
        },
    )
    canonical = official_canonical(plan["lerobot_root"])
    client = NativeClient(plan, output, deadline)
    results = []
    inference_seconds = []
    try:
        for suite, task, trial, horizon in episodes(plan):
            require_time(deadline)
            directory = output / f"trial-{trial:03d}"
            directory.mkdir()
            policy.reset()
            preprocessor.reset()
            postprocessor.reset()
            reply = client.call(
                {
                    "command": "reset",
                    "suite": suite,
                    "task_id": task,
                    "trial_id": trial,
                    "record_path": str((directory / "video.mp4").absolute()),
                    "archive_path": str((directory / "native-observations").absolute()),
                }
            )
            validate_reply(reply, suite, task, trial, horizon)
            if reply["native_steps"] != 0 or reply["native_step_limit"] != horizon:
                raise ValueError("Unexpected reset/native horizon")
            archive_observation(directory / "reset", reply)
            count = 0
            while not reply["done"]:
                require_time(deadline)
                before = reply
                inference_start = time.perf_counter()
                observation = canonical(canonical_input(before))
                batch = prepare_observation_for_inference(
                    observation,
                    torch.device("cuda"),
                    task=before["instruction"],
                    robot_type="panda",
                )
                batch = preprocessor(batch)
                actions = []
                with (
                    torch.inference_mode(),
                    torch.autocast(device_type="cuda") if cfg.use_amp else nullcontext(),
                ):
                    for _ in range(min(10, horizon - before["native_steps"])):
                        action = postprocessor(policy.select_action(batch))
                        row = action.detach().cpu().numpy()
                        if row.shape != (1, 7):
                            raise ValueError("Postprocessed action must have shape (1,7)")
                        actions.append(finite_action(row[0].tolist()))
                elapsed = time.perf_counter() - inference_start
                inference_seconds.append(elapsed)
                chunk = directory / f"chunk-{count:03d}"
                chunk.mkdir()
                save(chunk / "performance.json", {
                    "observation_to_native_chunk_seconds": elapsed,
                    "requested_native_actions": len(actions),
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "includes": "camera decoding, processors, flow inference and action output",
                    "excludes": "simulator stepping, video and archive writes",
                })
                archive_observation(chunk / "before", before)
                save(chunk / "request.json", {"command": "step", "actions": actions})
                require_time(deadline)
                reply = client.call({"command": "step", "actions": actions})
                archive_observation(chunk / "after", reply)
                validate_reply(reply, suite, task, trial, horizon)
                audit_step(before, actions, reply, output)
                count += 1
            result = {
                "suite": suite,
                "task_id": task,
                "trial_id": trial,
                "split": "TRAIN",
                "success": reply["success"],
                "native_steps": reply["native_steps"],
                "native_step_limit": horizon,
                "chunks": count,
                "complete": True,
                "termination_reason": reply["termination_reason"],
            }
            results.append(result)
            save(directory / "summary.json", result)
            save(output / "progress.json", {**PROVENANCE, "episodes": results, "complete": False})
    finally:
        client.close()
    require_time(deadline)
    after_hash = model_digest(policy)
    if after_hash != before_hash or verify_inputs(plan) != inputs:
        raise ValueError("Model or frozen inputs changed")
    save(
        output / "summary.json",
        {
            **PROVENANCE,
            "episodes": results,
            "complete": True,
            "successes": sum(row["success"] for row in results),
            "model_tensor_sha256_before": before_hash,
            "model_tensor_sha256_after": after_hash,
            "inference_chunks": len(inference_seconds),
            "median_chunk_inference_seconds": (
                float(np.median(inference_seconds)) if inference_seconds else None
            ),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    )


def signal_owned_group(pid, signum):
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS can return EPERM while an orphaned, terminated child is being
        # reaped. Only accept that race when an independent process listing
        # proves there are no live members; never hide a live cleanup failure.
        listing = subprocess.run(
            ["ps", "-axo", "pgid=,stat="], capture_output=True, text=True,
            check=True, timeout=3,
        )
        members = [line.split()[1] for line in listing.stdout.splitlines()
                   if line.split() and int(line.split()[0]) == pid]
        if any(not state.startswith("Z") for state in members):
            raise


def cleanup_group(process):
    signal_owned_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    signal_owned_group(process.pid, signal.SIGKILL)
    process.wait(timeout=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    output = args.output.absolute()
    if args.worker:
        execution = json.loads((output / "execution.json").read_text())
        if execution["plan_sha256"] != sha(args.plan):
            raise ValueError("Execution plan changed")
        if execution["deadline_epoch"] != execution["started_epoch"] + 900:
            raise ValueError("Execution deadline changed")
        if execution["work_deadline_epoch"] != execution["deadline_epoch"] - 30:
            raise ValueError("Work/cleanup margin changed")
        with (output / "worker-claimed.json").open("x") as claim:
            json.dump({"pid": os.getpid(), "started_epoch": time.time()}, claim)
        try:
            run_worker(plan, output, execution["work_deadline_epoch"])
        except BaseException as error:
            save(
                output / "error.json",
                {
                    "error": type(error).__name__,
                    "message": str(error),
                    "complete": False,
                    **PROVENANCE,
                },
            )
            raise
        return
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    deadline = start + 900
    save(
        output / "execution.json",
        {
            "started_epoch": start,
            "deadline_epoch": deadline,
            "work_deadline_epoch": deadline - 30,
            "plan_sha256": sha(args.plan),
            **PROVENANCE,
        },
    )
    save(output / "plan.json", plan)

    def stop(signum, frame):
        raise InterruptedError(f"Supervisor received signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    process = None
    error = None
    try:
        with (output / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--plan",
                    str(args.plan.absolute()),
                    "--output",
                    str(output),
                    "--worker",
                ],
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            code = process.wait(timeout=max(0, deadline - time.time()))
            if code:
                raise RuntimeError(f"Baseline worker failed with exit {code}")
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        if process is not None:
            cleanup_group(process)
        save(
            output / "closed.json",
            {
                "closed_epoch": time.time(),
                "deadline_epoch": deadline,
                "worker_pid": process.pid if process else None,
                "worker_exit": process.returncode if process else None,
                "error": error,
                **PROVENANCE,
            },
        )


if __name__ == "__main__":
    main()
