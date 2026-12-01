import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .handoff import HandoffConfig


@dataclass
class Config:
    environment: str = "pick_place"
    mode: str = "opd"
    seed: int = 7
    iterations: int = 12
    labels_per_iteration: int = 512
    updates_per_iteration: int = 120
    batch_size: int = 128
    replay_capacity: int = 20000
    recent_fraction: float = 0.5
    learning_rate: float = 0.003
    max_steps: int = 50
    eval_episodes: int = 50
    action_deadline_ms: float = 50
    device: str = "cpu"
    teacher_samples: int = 8
    teacher_workers: int = 2
    max_pending: int = 32
    hidden: int = 128
    components: int = 4
    pear_root: str = ""
    simulator_python: str = ""
    teacher_url: str = "http://127.0.0.1:8000/v1"
    teacher_model: str = "qwen3_8_27b"
    teacher_temperature: float = 0.7
    teacher_timeout_seconds: float = 120
    teacher_max_tokens: int = 4096
    teacher_history_turns: int = 0
    teacher_context_mode: str = "legacy"
    teacher_tokenizer_snapshot: str | None = None
    teacher_tokenizer_python: str | None = None
    teacher_context_limit: int | None = None
    teacher_reasoning_effort: str | None = None
    teacher_top_p: float | None = None
    teacher_top_k: int | None = None
    teacher_repetition_penalty: float | None = None
    teacher_enable_thinking: bool | None = None
    teacher_preserve_thinking: bool | None = None
    teacher_control_contract: bool = False
    teacher_baseline_timing: str = "before_training"
    student_encoder: str = "cnn"
    student_feature_normalization: str = "auto"
    student_mean_initialization: str = "default"
    student_initial_action_std: list[float] | None = None
    student_covariance_mode: str = "learned"
    student_fixed_action_std: list[float] | None = None
    vlm_model: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    vlm_revision: str = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
    vlm_cache_dir: str | None = None
    vlm_spatial_side: int = 0
    vlm_state_encoding: str = "legacy"
    vlm_history_mode: str = "none"
    robot_action_contract: str = "bounded"
    suite: str = "libero_spatial"
    task_id: int = 0
    image_side: int = 32
    train_trials: list[int] = field(default_factory=lambda: list(range(30)))
    validation_trials: list[int] = field(default_factory=lambda: list(range(30, 40)))
    test_trials: list[int] = field(default_factory=lambda: list(range(40, 50)))
    handoff: HandoffConfig = field(default_factory=HandoffConfig)
    teacher_thinking_token_budget: int | None = None

    def __post_init__(self):
        if isinstance(self.handoff, dict):
            self.handoff = HandoffConfig(**self.handoff)
        if self.environment not in ("pick_place", "reach", "pear_libero"):
            raise ValueError("Unknown environment")
        if self.mode not in ("opd", "off_policy", "handoff"):
            raise ValueError("mode must be opd, off_policy, or handoff")
        if self.teacher_baseline_timing not in ("before_training", "before_final_evaluation"):
            raise ValueError("Unknown teacher baseline timing")
        if self.teacher_baseline_timing == "before_final_evaluation" and self.mode != "opd":
            raise ValueError("Deferring the teacher baseline requires pure opd collection")
        if self.student_encoder not in ("cnn", "smolvlm"):
            raise ValueError("student_encoder must be cnn or smolvlm")
        if self.student_feature_normalization not in ("auto", "none", "standardize"):
            raise ValueError("Unknown student feature normalization")
        if self.student_mean_initialization not in ("default", "zero"):
            raise ValueError("Unknown student mean initialization")
        if self.student_covariance_mode not in ("learned", "fixed"):
            raise ValueError("Unknown student covariance mode")
        if self.student_covariance_mode == "fixed":
            if self.environment != "pear_libero":
                raise ValueError("Fixed covariance requires the hybrid robot student")
            values = self.student_fixed_action_std
            if (
                not isinstance(values, list) or len(values) != 6
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       or not 0.001 <= value <= math.e for value in values)
            ):
                raise ValueError(
                    "student_fixed_action_std needs six finite arm scales between 0.001 and exp(1)"
                )
            self.student_fixed_action_std = [float(value) for value in values]
        elif self.student_fixed_action_std is not None:
            raise ValueError("student_fixed_action_std requires fixed covariance")
        if self.environment == "pick_place" and (
            self.student_mean_initialization != "default"
            or self.student_initial_action_std is not None
        ):
            raise ValueError("Arm initialization requires sampled continuous actions")
        if self.student_initial_action_std is not None:
            dimensions = 6 if self.environment == "pear_libero" else 2
            minimum = 0.001 if self.environment == "pear_libero" else math.exp(-4)
            values = self.student_initial_action_std
            if (
                not isinstance(values, list) or len(values) != dimensions
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       or not minimum <= value <= math.e for value in values)
            ):
                raise ValueError(
                    "student_initial_action_std needs one finite scale per arm dimension "
                    "between the action noise floor and exp(1)"
                )
            self.student_initial_action_std = [float(value) for value in values]
        if (
            self.student_feature_normalization == "standardize"
            and self.student_encoder != "smolvlm"
        ):
            raise ValueError("Feature standardization requires the frozen VLM encoder")
        if self.student_encoder == "smolvlm" and self.environment != "pear_libero":
            raise ValueError("The VLM student requires real robot camera observations")
        if type(self.vlm_spatial_side) is not int or not 0 <= self.vlm_spatial_side <= 64:
            raise ValueError("vlm_spatial_side must be an integer in [0, 64]")
        if self.vlm_spatial_side and self.student_encoder != "smolvlm":
            raise ValueError("Spatial camera bypass requires the VLM student encoder")
        if self.vlm_state_encoding not in ("legacy", "continuous"):
            raise ValueError("vlm_state_encoding must be legacy or continuous")
        if self.vlm_state_encoding == "continuous" and self.student_encoder != "smolvlm":
            raise ValueError("Continuous robot state encoding requires the VLM student encoder")
        if self.vlm_history_mode not in ("none", "one_transition"):
            raise ValueError("vlm_history_mode must be none or one_transition")
        if self.vlm_history_mode == "one_transition" and (
            self.student_encoder != "smolvlm" or self.vlm_state_encoding != "continuous"
            or self.teacher_context_mode != "one_transition"
        ):
            raise ValueError(
                "Student history requires continuous VLM features and matched teacher history"
            )
        if self.robot_action_contract not in ("bounded", "upstream"):
            raise ValueError("robot_action_contract must be bounded or upstream")
        if self.robot_action_contract == "upstream" and self.environment != "pear_libero":
            raise ValueError("Upstream macro actions require the PEAR robotics environment")
        from .teacher_protocol import configured_parameters

        # Validate new optional settings while retaining legacy omissions.
        configured_parameters(self)
        if self.teacher_context_mode not in ("legacy", "one_transition"):
            raise ValueError("teacher_context_mode must be legacy or one_transition")
        if self.teacher_context_mode == "one_transition":
            if self.environment != "pear_libero":
                raise ValueError("One-transition teacher context requires the robotics environment")
            configured_parameters(self, require_explicit=True)
            if self.teacher_history_turns != 0:
                raise ValueError("One-transition images cannot be combined with a text ledger")
            if any(not isinstance(value, str) or not value for value in (
                self.teacher_tokenizer_snapshot, self.teacher_tokenizer_python,
            )):
                raise ValueError(
                    "One-transition mode requires a pinned CPU tokenizer and interpreter"
                )
            if (type(self.teacher_context_limit) is not int
                    or self.teacher_context_limit <= self.teacher_max_tokens):
                raise ValueError("One-transition mode requires a declared complete context budget")
        if (type(self.teacher_timeout_seconds) not in (int, float)
                or not math.isfinite(self.teacher_timeout_seconds)
                or self.teacher_timeout_seconds <= 0):
            raise ValueError("Teacher timeout must be finite and positive")
        if self.teacher_max_tokens < 1:
            raise ValueError("Teacher token budget must be positive")
        if type(self.teacher_history_turns) is not int or not 0 <= self.teacher_history_turns <= 8:
            raise ValueError("teacher_history_turns must be an integer in [0, 8]")
        if self.teacher_reasoning_effort not in (None, "low", "medium", "xhigh"):
            raise ValueError("teacher_reasoning_effort must be None, low, medium, or xhigh")
        if type(self.teacher_control_contract) is not bool:
            raise ValueError("teacher_control_contract must be boolean")
        for key in (
            "iterations",
            "labels_per_iteration",
            "updates_per_iteration",
            "batch_size",
            "replay_capacity",
            "max_steps",
            "eval_episodes",
            "teacher_workers",
            "max_pending",
            "hidden",
            "components",
            "image_side",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if (type(self.recent_fraction) not in (int, float)
                or not math.isfinite(self.recent_fraction)
                or not 0 <= self.recent_fraction <= 1
                or type(self.learning_rate) not in (int, float)
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("Invalid optimizer/replay settings")
        if (type(self.action_deadline_ms) not in (int, float)
                or not math.isfinite(self.action_deadline_ms) or self.action_deadline_ms <= 0
                or type(self.teacher_samples) is not int or self.teacher_samples < 2):
            raise ValueError("Invalid deadline or teacher sample count")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.environment == "pear_libero":
            if not self.pear_root or not self.simulator_python:
                raise ValueError("PEAR checkout and simulator Python are required")
            splits = [self.train_trials, self.validation_trials, self.test_trials]
            if any(not s or len(set(s)) != len(s) for s in splits):
                raise ValueError("Trial splits must be nonempty and unique")
            if any(type(i) is not int or not 0 <= i < 50 for s in splits for i in s):
                raise ValueError("LIBERO trial IDs must be integers in [0, 50)")
            if type(self.task_id) is not int or self.task_id < 0:
                raise ValueError("LIBERO task_id must be a nonnegative integer")
            if any(set(splits[i]) & set(splits[j]) for i in range(3) for j in range(i)):
                raise ValueError("Train, validation and test trial IDs must be disjoint")
            if len(self.validation_trials) < self.handoff.min_validation_episodes:
                raise ValueError("Validation split smaller than handoff minimum")
        elif self.eval_episodes < self.handoff.min_validation_episodes:
            raise ValueError("Too few validation episodes for handoff")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self):
        result = asdict(self)
        if self.teacher_thinking_token_budget is None:
            result.pop("teacher_thinking_token_budget")
        return result
