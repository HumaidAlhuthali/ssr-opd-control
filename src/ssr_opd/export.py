import hashlib
import io
import json
from pathlib import Path

import torch

from .policy import Student
from .vlm import encoder_preprocessing_manifest

CONTROLLED_KIND = "controlled_privileged_state_libero_opd"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_SOURCES = tuple(f"src/ssr_opd/{name}.py" for name in (
    "simple_libero", "simple_libero_worker", "policy", "feature_normalization",
    "hybrid_distribution", "pear",
))


class InferencePolicy(torch.nn.Module):
    """Deterministic action selection, using the highest-weight mixture mode."""

    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, features):
        return self.student.deterministic_action_tensor(features)


def external_encoder_metadata(state):
    """Describe the saved encoder contract without loading its model or processor."""
    config = state["config"]
    if config.get("student_encoder") != "smolvlm":
        return None
    side = config.get("vlm_spatial_side", 0)
    encoding = config.get("vlm_state_encoding", "legacy")
    history_mode = config.get("vlm_history_mode", "none")
    action_contract = config.get("robot_action_contract", "bounded")
    saved = state.get("encoder_manifest")
    if saved is not None and not isinstance(saved, dict):
        raise ValueError("Invalid saved encoder manifest")
    if encoding == "continuous" and (
        saved is None or not {"feature_schema", "semantic_dim", "feature_dim"}.issubset(saved)
    ):
        raise ValueError("Continuous encoder export requires its saved encoder manifest")
    # Obtain the non-semantic block sizes from the same pure contract the live
    # encoder uses. The sentinel width loads no model and duplicates no schema.
    prototype = encoder_preprocessing_manifest(
        config["vlm_model"], config["vlm_revision"], 1, side, encoding,
        **({"history_mode": history_mode} if history_mode != "none" else {}),
        **({"action_contract": action_contract} if action_contract != "bounded" else {}),
    )
    feature_dim = state["model_spec"]["feature_dim"]
    if type(feature_dim) is not int:
        raise ValueError("Action-head input is incompatible with the configured encoder blocks")
    semantic_dim = (saved or {}).get(
        "semantic_dim", feature_dim - (prototype["feature_dim"] - 1),
    )
    if history_mode != "none" and (saved is None or "semantic_dim" not in saved):
        raise ValueError("History encoder export requires its complete saved manifest")
    metadata = encoder_preprocessing_manifest(
        config["vlm_model"], config["vlm_revision"], semantic_dim, side, encoding,
        **({"history_mode": history_mode} if history_mode != "none" else {}),
        **({"action_contract": action_contract} if action_contract != "bounded" else {}),
    )
    if metadata["feature_dim"] != feature_dim:
        raise ValueError("Action-head input dimension disagrees with the saved encoder manifest")
    metadata["frozen"] = True
    if saved is not None:
        # Older manifests may lack newly explicit fields. Any field they do
        # declare must agree, so export cannot silently relabel old features.
        for field, expected in metadata.items():
            if field in saved and saved[field] != expected:
                raise ValueError(f"Saved encoder manifest disagrees with export config: {field}")
        if "parameters" in saved:
            metadata["parameters"] = saved["parameters"]
    return metadata


def _controlled_contract(state, checkpoint_path, payload):
    """Check a state-observed baseline without inventing a PEAR/VLM configuration."""
    from .simple_libero import FEATURE_FIELDS, FEATURE_SCHEMA, TASKS

    config, spec = state["config"], state["model_spec"]
    tasks = config.get("tasks")
    if (config.get("feature_schema") != FEATURE_SCHEMA
            or not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks)
            or any(task not in TASKS for task in tasks)
            or config.get("task_contracts") != {task: TASKS[task] for task in tasks}
            or config.get("student_encoder") not in (None, "state")
            or state.get("encoder_manifest") is not None):
        raise ValueError("Controlled export has incompatible task or state-feature metadata")
    configured_branch = config.get("separate_gripper_body", False)
    saved_branch = spec.get("separate_gripper_body", False)
    if (type(configured_branch) is not bool or type(saved_branch) is not bool
            or configured_branch != saved_branch):
        raise ValueError("Controlled export separate_gripper_body model/config mismatch")
    expected = dict(feature_dim=len(FEATURE_FIELDS), action_dim=7, kind="samples", components=1,
                    gripper_mode="categorical", feature_normalization="standardize",
                    covariance_mode="fixed", hidden=config.get("hidden"),
                    fixed_action_std=config.get("action_std"))
    if (any(spec.get(key) != value for key, value in expected.items())
            or spec.get("image_side", 0) != 0):
        raise ValueError("Controlled export model specification differs from its configuration")
    model = state["model"]
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
           for value in model.values()):
        raise ValueError("Controlled export has nonfinite or invalid model state")
    mean = torch.zeros(len(FEATURE_FIELDS), dtype=torch.float32)
    scale = torch.tensor([.1 if "_minus_" in name or name.startswith("sin_") else 1.
                          for name in FEATURE_FIELDS], dtype=torch.float32)
    calibration = state.get("input_calibration", {})
    fitted = model.get("input_normalizer.fitted")
    if (calibration.get("kind") != "declared-physical-scales-v1"
            or calibration.get("feature_schema") != FEATURE_SCHEMA
            or calibration.get("estimated_from_data") is not False
            or calibration.get("mean") != mean.tolist()
            or calibration.get("scale") != scale.tolist()
            or not torch.equal(model["input_normalizer.mean"], mean)
            or not torch.equal(model["input_normalizer.scale"], scale)
            or not isinstance(fitted, torch.Tensor) or fitted.dtype != torch.bool
            or fitted.numel() != 1 or not fitted.item()):
        raise ValueError("Controlled export requires matching fitted physical normalization")
    source_manifest = checkpoint_path.parent / "source_hashes.json"
    source_payload = source_manifest.read_bytes()
    saved_sources = json.loads(source_payload)
    actual_sources = {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
                      for name in CONTROLLED_SOURCES}
    if any(saved_sources.get(name) != value for name, value in actual_sources.items()):
        raise ValueError(
            "Controlled export source differs from training; use its frozen source tree"
        )
    replay = state.get("replay")
    if (not isinstance(replay, (list, tuple)) or not replay
            or not isinstance(replay[0], torch.Tensor) or replay[0].ndim != 2
            or replay[0].shape[0] < 3 or replay[0].shape[1] != len(FEATURE_FIELDS)
            or replay[0].dtype != torch.float32 or not torch.isfinite(replay[0]).all()):
        raise ValueError("Controlled export requires at least three finite stored replay inputs")
    indices = [0, (len(replay[0]) - 1) // 2, len(replay[0]) - 1]
    inputs = replay[0][indices].detach().cpu().contiguous()
    metadata = dict(
        experiment_kind=CONTROLLED_KIND, environment="native_libero",
        task_contracts=config["task_contracts"],
        native_task_scores={task: TASKS[task]["native_task"] for task in tasks},
        source_checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
        checkpoint_model_spec=spec,
        observation_contract=dict(
            kind="privileged_simulator_state", feature_schema=FEATURE_SCHEMA,
            feature_fields=list(FEATURE_FIELDS), feature_dim=len(FEATURE_FIELDS),
            feature_construction_included=False,
        ),
        model_architecture=dict(family="MLP", hidden_width=spec["hidden"], hidden_layers=2,
                                activation="Tanh", separate_gripper_body=saved_branch),
        source_compatibility=dict(
            verified_training_sources=actual_sources,
            training_source_manifest_sha256=hashlib.sha256(source_payload).hexdigest(),
            exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        parity_verification=dict(kind="stored_student_replay", batch_sizes=[1, 3],
                                 replay_rows=len(replay[0]), batch3_replay_indices=indices,
                                 input_sha256=hashlib.sha256(inputs.numpy().tobytes()).hexdigest()),
    )
    return metadata, inputs


def export_checkpoint(checkpoint: str, output: str):
    checkpoint_path = Path(checkpoint).resolve()
    payload = checkpoint_path.read_bytes()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    controlled = state.get("kind") == CONTROLLED_KIND
    controlled_metadata = replay_inputs = None
    if controlled:
        controlled_metadata, replay_inputs = _controlled_contract(state, checkpoint_path, payload)
    output = Path(output)
    if controlled and output.exists() and any(output.iterdir()):
        raise FileExistsError("Controlled export requires a fresh empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    encoder_metadata = None if controlled else external_encoder_metadata(state)
    student = Student(**state["model_spec"])
    student.load_state_dict(state["model"])
    student.eval()
    module = InferencePolicy(student).eval()
    example = torch.zeros(2, student.spec["feature_dim"])
    with torch.no_grad():
        exported = torch.export.export(
            module,
            (example,),
            dynamic_shapes={"features": {0: torch.export.Dim("batch", min=1, max=256)}},
        )
        for batch_size in (1, 3):
            x = replay_inputs[:batch_size] if controlled else torch.randn(
                batch_size, student.spec["feature_dim"],
            )
            torch.testing.assert_close(exported.module()(x), module(x))
    destination = output / "student.pt2"
    torch.export.save(exported, destination)
    if controlled:
        # Verify the serialized standalone artifact, not just the in-memory graph.
        restored = torch.export.load(destination).module()
        maximum_error = 0.
        with torch.no_grad():
            for batch_size in (1, 3):
                inputs = replay_inputs[:batch_size]
                actual, expected = restored(inputs), module(inputs)
                torch.testing.assert_close(actual, expected)
                if not torch.equal(actual[:, -1], expected[:, -1]):
                    raise ValueError("Export changed the exact categorical gripper action")
                maximum_error = max(maximum_error, float((actual - expected).abs().max()))
        controlled_metadata["parity_verification"].update(
            loaded_artifact_verified=True, exact_gripper_match=True,
            max_absolute_action_error=maximum_error,
        )
        controlled_metadata["artifact_sha256"] = hashlib.sha256(
            destination.read_bytes(),
        ).hexdigest()
    metadata = dict(
        format="torch.export",
        artifact_scope="action_head"
        if state["config"].get("student_encoder") == "smolvlm"
        else "student_policy",
        model_spec=student.spec,
        environment="native_libero" if controlled else state["config"]["environment"],
        output="categorical index"
        if student.kind == "categorical"
        else "six unclipped normalized arm deltas plus exact gripper "
        "{-1: close, 0: hold, 1: open}; apply environment codec"
        if student.gripper_mode == "categorical"
        else "unclipped normalized continuous action; apply environment codec",
        input="float32 privileged state features in declared field order [batch, feature_dim]; "
        "normalization is in this artifact"
        if controlled else "float32 raw encoder features [batch, feature_dim]; "
        "calibration is in this artifact"
        if student.feature_normalization == "standardize"
        else "float32 [batch, feature_dim]; same preprocessing as training",
        input_normalization={
            "kind": student.feature_normalization,
            "included_in_artifact": student.feature_normalization == "standardize",
            "fit_at_inference": False,
        },
        parameter_count=sum(p.numel() for p in student.parameters()),
        artifact_bytes=destination.stat().st_size,
        handoff_included=False,
        external_encoder=encoder_metadata,
    )
    if state.get("input_calibration") is not None:
        metadata["input_normalization"]["calibration"] = state["input_calibration"]
    if controlled:
        metadata.update(controlled_metadata)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata
