"""PEAR's actual JSON macro-action protocol, not a raw LIBERO motor-action API.

Uses upstream prompts and simulator code from an explicitly supplied checkout.
The simulator is isolated in its own Python process because PEAR's renderer
changes CUDA_VISIBLE_DEVICES. No model-generated Python is executed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import platform
import re
import subprocess
import uuid
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from .execution_history import (
    HISTORY_KEY,
    ExecutionLedger,
    teacher_history_suffix,
    validate_history_turns,
)
from .teacher_control_contract import add_control_observations, control_contract_suffix
from .teacher_protocol import request_manifest, sampling_parameters
from .transition_history import (
    EPISODE_KEY,
    OBSERVATION_KEY,
    PRIOR_KEY,
    confirmed_transition,
    transition_messages,
)
from .types import Observation, TeacherTarget

ARM = ("x", "y", "z", "roll", "pitch", "yaw")
# Shared normalization and execution clipping, applied to both policies.
SCALE = np.array([20, 20, 20, np.pi, np.pi, np.pi, 8], dtype=np.float32)
PEAR_ACTION_PARSING_VERSION = "pear-choice-action-v2-terminal-reasoning"


def decode_macro_action(text: str) -> dict:
    """Parse the exact upstream macro without float32 conversion or clipping."""
    answer = text.rpartition("</think>")[2]
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", answer, flags=re.DOTALL)
    if not blocks:
        raise ValueError("PEAR response has no fenced JSON action")
    action = json.loads(blocks[-1])
    if not isinstance(action, dict) or set(action) != {"arm", "gripper"}:
        raise ValueError("Expected exactly arm and gripper")
    if not isinstance(action["arm"], dict) or set(action["arm"]) != set(ARM):
        raise ValueError("Incomplete arm action")
    if not isinstance(action["gripper"], dict) or set(action["gripper"]) != {"width"}:
        raise ValueError("Incomplete gripper action")
    values = [action["arm"][name] for name in ARM] + [action["gripper"]["width"]]
    if any(type(v) not in (int, float) or not np.isfinite(v) for v in values):
        raise ValueError("Action values must be finite numbers, not booleans")
    return action


def decode_action(text: str) -> np.ndarray:
    action = decode_macro_action(text)
    values = [action["arm"][name] for name in ARM] + [action["gripper"]["width"]]
    normalized = np.asarray(values, dtype=np.float64) / SCALE
    if not np.isfinite(normalized.astype(np.float32)).all():
        raise ValueError("Action cannot be represented as float32")
    return normalized.astype(np.float32)


def extract_choice_action_text(choice: dict) -> tuple[str, str]:
    """Select a completed answer without searching reasoning for a convenient action.

    Nonempty content retains the historical codec. Only an absent final answer
    permits vLLM's documented reasoning / former reasoning_content aliases:
    https://docs.vllm.ai/en/latest/features/reasoning_outputs/
    That fallback requires one terminal fenced action, no competing candidate,
    and no conflicting aliases. Return its text and exact response field for audit.
    """
    if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
        raise ValueError("Teacher generation did not finish normally")
    message = choice.get("message")
    if not isinstance(message, dict) or "content" not in message:
        raise ValueError("Teacher choice must contain an explicit content field")
    content = message["content"]
    if content is not None and not isinstance(content, str):
        raise ValueError("Teacher content must be text or null")
    if isinstance(content, str) and content.strip():
        return content, "content"
    if message.get("role", "assistant") != "assistant" or any(
        message.get(name) not in (None, "", [], {})
        for name in ("refusal", "tool_calls", "function_call", "audio")
    ):
        raise ValueError("Reasoning fallback conflicts with another message output type")
    aliases = {}
    for name in ("reasoning", "reasoning_content"):
        value = message.get(name)
        if value is not None and not isinstance(value, str):
            raise ValueError("Teacher reasoning must be text or null")
        if isinstance(value, str) and value.strip():
            aliases[name] = value
    if not aliases or len(set(aliases.values())) != 1:
        raise ValueError("Missing or conflicting teacher reasoning fields")
    source, text = next(iter(aliases.items()))
    matches = list(re.finditer(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL))
    if len(matches) != 1 or text[matches[0].end():].strip():
        raise ValueError("Reasoning fallback requires exactly one terminal JSON action")
    block = matches[0]
    prefix = text[:block.start()]
    # No earlier JSON-shaped object, including candidates with escaped key names.
    # Requiring prose here is intentionally stricter than extracting a final JSON.
    if "```" in prefix or "{" in prefix or "}" in prefix:
        raise ValueError("Reasoning fallback contains competing action candidates")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Reasoning action contains duplicate JSON keys")
            result[key] = value
        return result

    # Strict JSON decoding detects duplicate keys before the unchanged macro
    # codec validates the exact schema, numeric types and float32 representation.
    json.loads(block[1], object_pairs_hook=unique_object)
    selected = block[0]
    decode_action(selected)
    return selected, source


def encode_action(action: np.ndarray, *, clip: bool = True) -> dict:
    action = np.asarray(action)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected seven finite normalized macro-action values")
    if type(clip) is not bool:
        raise ValueError("Action clipping must be boolean")
    values = (np.clip(action, -1, 1) if clip else action) * SCALE
    if not np.isfinite(values).all():
        raise ValueError("Macro action exceeds finite physical units")
    return {"arm": dict(zip(ARM, map(float, values[:6]))), "gripper": {"width": float(values[6])}}


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class PearTeacher:
    def __init__(
        self,
        base_url: str,
        model: str,
        pear_root: str,
        samples: int = 8,
        temperature: float = 0.7,
        timeout: float = 120,
        max_tokens: int = 4096,
        transport=None,
        history_turns: int = 0,
        reasoning_effort: str | None = None,
        control_contract: bool = False,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        context_mode: str = "legacy",
        tokenizer_snapshot: str | None = None,
        tokenizer_python: str | None = None,
        context_limit: int | None = None,
        prompt_budget=None,
        action_contract: str = "bounded",
        student_history_mode: str = "none",
        thinking_token_budget: int | None = None,
    ):
        if samples < 2 or temperature <= 0:
            raise ValueError("Distributional sampling requires K >= 2 and temperature > 0")
        validate_history_turns(history_turns)
        self.history_turns = history_turns
        if action_contract not in ("bounded", "upstream"):
            raise ValueError("Unknown robot action contract")
        if action_contract == "upstream" and history_turns:
            raise ValueError("Upstream commands cannot use the bounded text ledger")
        self.action_contract = action_contract
        if context_mode not in ("legacy", "one_transition"):
            raise ValueError("Unknown teacher context mode")
        if context_mode == "one_transition" and history_turns:
            raise ValueError("One-transition mode cannot also include the text ledger")
        self.context_mode = context_mode
        self.prompt_budget = prompt_budget
        if reasoning_effort not in (None, "low", "medium", "xhigh"):
            raise ValueError("reasoning_effort must be None, low, medium, or xhigh")
        self.reasoning_effort = reasoning_effort
        control_contract_suffix(control_contract, action_contract=action_contract)
        self.control_contract = control_contract
        root = Path(pear_root)
        self.template = (root / "pear/envs/system_prompt.md").read_text()
        self.environment = (root / "pear/envs/libero/environment_prompt.md").read_text().strip()
        self.model, self.samples = model, samples
        self.temperature, self.max_tokens = temperature, max_tokens
        self.parameters = sampling_parameters(
            temperature=temperature, max_tokens=max_tokens, reasoning_effort=reasoning_effort,
            top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
            enable_thinking=enable_thinking, preserve_thinking=preserve_thinking,
            thinking_token_budget=thinking_token_budget,
        )
        if context_mode == "one_transition":
            sampling_parameters(
                temperature=temperature, max_tokens=max_tokens, reasoning_effort=reasoning_effort,
                top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
                enable_thinking=enable_thinking, preserve_thinking=preserve_thinking,
                thinking_token_budget=thinking_token_budget, require_explicit=True,
            )
            if self.prompt_budget is None:
                from .teacher_prompt_budget import LocalPromptBudget

                if not tokenizer_snapshot or not tokenizer_python or context_limit is None:
                    raise ValueError(
                        "One-transition requests require an exact pinned CPU token gate"
                    )
                self.prompt_budget = LocalPromptBudget(
                    tokenizer_snapshot, context_limit, image_limit=4,
                    python_executable=tokenizer_python,
                )
        self.request_manifest = request_manifest(
            model=model, parameters=self.parameters, samples=samples, history_turns=history_turns,
            control_contract=control_contract, system_prompt=self.template,
            environment_prompt=self.environment,
            context_mode=context_mode,
            prompt_budget=self.prompt_budget.manifest if context_mode == "one_transition" else None,
            **({"action_contract": action_contract} if action_contract != "bounded" else {}),
            **({"student_history_mode": student_history_mode}
               if student_history_mode != "none" else {}),
        )
        self.manifest = None
        # Teacher requests have simulation/token-counting gaps and may cross a
        # short-lived proxy keepalive. Use a fresh connection; never retry POSTs.
        headers = {"Connection": "close"}
        if os.environ.get("PEAR_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["PEAR_API_KEY"]
        self.client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout,
            headers=headers,
            limits=httpx.Limits(max_keepalive_connections=0),
            transport=transport,
        )

    def label(self, observation: Observation) -> TeacherTarget:
        """Return every requested sample for distributional OPD supervision."""
        return TeacherTarget("samples", self._request_actions(observation, self.samples))

    def act(self, observation: Observation) -> np.ndarray:
        """Draw one control action without generating unused label alternatives."""
        return self._request_actions(observation, 1)[0].copy()

    def build_payload(self, observation: Observation, samples: int) -> dict:
        """Construct and budget-check this immutable observation before any POST."""
        if type(samples) is not int or samples < 1:
            raise ValueError("Teacher request count must be a positive integer")
        context = observation.context
        system = self.template.replace("{environment}", f"## ENVIRONMENT\n\n{self.environment}\n\n")
        system = system.replace("{instruction}", context["instruction"])
        content = [
            {
                "type": "text",
                "text": json.dumps(context["state"])
                + "\n\nThe current camera frames follow. End your response with one json block "
                "containing the next action."
                + control_contract_suffix(self.control_contract,
                                          action_contract=self.action_contract)
                + teacher_history_suffix(context, self.history_turns),
            }
        ]
        for name, data in zip(("agentview", "wrist"), context["images"], strict=True):
            content.extend(
                [
                    {"type": "text", "text": f"[{name}]"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
                ]
            )
        payload = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            n=samples, **self.parameters,
        )
        if self.context_mode == "one_transition":
            suffix = ("\n\nThe current camera frames follow. End your response with one json block "
                      "containing the next action."
                      + control_contract_suffix(self.control_contract,
                                                action_contract=self.action_contract))
            payload["messages"] = transition_messages(
                context, system, suffix, allow_unbounded_actions=self.action_contract == "upstream",
            )
        add_control_observations(
            payload["messages"], context, enabled=self.control_contract,
            action_contract=self.action_contract, context_mode=self.context_mode,
        )
        if self.context_mode == "one_transition":
            self.prompt_budget.validate(payload)
        return payload

    def _request_actions(self, observation: Observation, samples: int) -> np.ndarray:
        # Count and context remain request-local under concurrent asynchronous labels.
        payload = self.build_payload(observation, samples)
        response = self.client.post("chat/completions", json=payload)
        response.raise_for_status()
        choices = response.json()["choices"]
        if len(choices) != samples:
            raise ValueError("Teacher returned a different number of samples than requested")
        # Fail the whole request on invalid/truncated samples rather than silently
        # conditioning the target distribution on parse success.
        if any(c.get("finish_reason") != "stop" for c in choices):
            raise ValueError("Teacher generation did not finish normally")
        return np.stack([decode_action(extract_choice_action_text(c)[0]) for c in choices])

    def healthcheck(self):
        response = self.client.get("models")
        response.raise_for_status()
        models = response.json()["data"]
        available = [m["id"] for m in models]
        if self.model not in available:
            raise ValueError(f"Teacher model {self.model!r} is not served; available: {available}")
        # Preserve optional server provenance without requiring nonstandard fields.
        self.manifest = next(m for m in models if m["id"] == self.model)
        if self.context_mode == "one_transition":
            declared = self.prompt_budget.manifest["max_model_len"]
            observed = self.manifest.get("max_model_len")
            if type(observed) is not int or observed < declared:
                raise ValueError(
                    "Teacher endpoint does not advertise the declared context capacity"
                )
            expected_root = self.prompt_budget.manifest.get(
                "model_id", "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4",
            )
            observed_root = self.manifest.get("root")
            revision = self.prompt_budget.manifest.get("revision")
            # HF_HUB_OFFLINE makes vLLM advertise the resolved remote cache path.
            # Match its exact repository/revision suffix without resolving that
            # remote path on this machine or accepting arbitrary served aliases.
            cache_parts = observed_root.split("/") if isinstance(observed_root, str) else []
            pinned_cache_root = (
                isinstance(expected_root, str)
                and isinstance(revision, str)
                and re.fullmatch(r"[0-9a-f]{40}", revision) is not None
                and len(cache_parts) >= 4
                and cache_parts[0] == ""
                and all(part not in ("", ".", "..") for part in cache_parts[1:])
                and cache_parts[-3:] == [
                    "models--" + expected_root.replace("/", "--"), "snapshots", revision,
                ]
            )
            if observed_root != expected_root and not pinned_cache_root:
                raise ValueError("Teacher endpoint root differs from the pinned tokenizer model")
        return available

    def close(self):
        self.client.close()


class PearLibero:
    action_dim, action_kind = 7, "samples"

    def __init__(
        self,
        pear_root: str,
        simulator_python: str,
        suite: str = "libero_spatial",
        task_id: int = 0,
        image_side: int = 32,
        timeout: float = 180,
        backend: str = "persistent",
        record_dir: str | None = None,
        teacher_context_mode: str = "legacy",
        action_contract: str = "bounded",
        progress_target: str | None = None,
        fresh_starts: str | None = None,
        native_step_limit: int | None = None,
    ):
        # fresh_starts: layouts file for starts >= 1000 (scripts/make_fresh_starts.py). native_step_limit:
        # longer episodes for teacher demos only. Both default off; starts 0-49 are unaffected either way.
        self.fresh_starts = str(Path(fresh_starts).absolute()) if fresh_starts else None
        self.native_step_limit = int(native_step_limit) if native_step_limit else None
        if backend not in ("persistent", "replay"):
            raise ValueError("Unknown simulator backend")
        if teacher_context_mode not in ("legacy", "one_transition"):
            raise ValueError("Unknown teacher context mode")
        self.teacher_context_mode = teacher_context_mode
        if action_contract not in ("bounded", "upstream"):
            raise ValueError("Unknown robot action contract")
        self.action_contract = action_contract
        self._robot_episode_id, self._robot_observation_id = None, 0
        self.backend, self.record_dir = backend, record_dir
        self.progress_target, self.evaluation_metrics = progress_target, None
        self.image_side = image_side
        self.feature_dim = 6 * image_side**2 + 7
        self.timeout = timeout
        self.suite, self.task_id = suite, task_id
        self._execution_history = ExecutionLedger(
            allow_unbounded_actions=action_contract == "upstream",
        )
        self._last_observation = None
        worker = Path(__file__).with_name("sim_worker.py")
        env = dict(os.environ)
        # Match PEAR's simulator environment without changing the learner's GPU visibility.
        prefix = Path(simulator_python).absolute().parent.parent
        mesa = Path(env.get("LIBERO_MESA_DIR", str(prefix.parent / "mesa")))
        env.setdefault("LIBERO_CONFIG_PATH", str(prefix / "etc/libero"))
        env["LD_LIBRARY_PATH"] = str(mesa / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa / "share/glvnd/egl_vendor.d/50_mesa.json")
        env["LIBGL_DRIVERS_PATH"] = str(mesa / "lib/dri")
        env["GALLIUM_DRIVER"] = "llvmpipe"
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env["LP_NUM_THREADS"] = "4"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("XDG_RUNTIME_DIR", f"/tmp/ssr-opd-xdg-{os.getuid()}")
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[name] = "1"
        if platform.system() == "Darwin":
            for name in (
                "__EGL_VENDOR_LIBRARY_FILENAMES",
                "LIBGL_DRIVERS_PATH",
                "LIBGL_ALWAYS_SOFTWARE",
                "GALLIUM_DRIVER",
            ):
                env.pop(name, None)
        env["PYTHONPATH"] = os.pathsep.join(
            (
                str(Path(pear_root).resolve()),
                str(Path(__file__).resolve().parents[1]),
                env.get("PYTHONPATH", ""),
            )
        )
        self.process = subprocess.Popen(
            [
                simulator_python,
                "-c",
                "import runpy,sys; runpy.run_path(sys.argv[1], run_name='__main__')",
                str(worker),
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _rpc(self, request):
        import selectors

        if self.process.poll() is not None:
            raise RuntimeError("PEAR simulator process has stopped")
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                self.close()
                raise TimeoutError("PEAR simulator request timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("PEAR simulator closed its output")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError("PEAR simulator: " + result["error"])
        return result

    def _observe(self, result):
        # Privileged measurements are a separate evaluation side channel. Never
        # include them in Observation.context, its history, or teacher requests.
        self.evaluation_metrics = result.get("evaluation_metrics")
        images = result["images"]
        if images is None:
            image_features = np.zeros(6 * self.image_side**2, dtype=np.float32)
        else:
            image_features = np.concatenate(
                [
                    np.asarray(
                        Image.open(io.BytesIO(base64.b64decode(data)))
                        .convert("RGB")
                        .resize((self.image_side, self.image_side)),
                        dtype=np.float32,
                    )
                    .transpose(2, 0, 1)
                    .reshape(-1)
                    / 255
                    for data in images
                ]
            )
        state = result["state"]
        values = np.array([state["arm"][x] for x in ARM] + [state["gripper"]["width"]])
        return Observation(
            np.concatenate((image_features, values / SCALE)).astype(np.float32),
            {
                "images": images,
                "state": state,
                "instruction": result["instruction"],
                "native_steps": result.get("native_steps"),
                "native_step_limit": result.get("native_step_limit"),
                "motion_outcome": result.get("outcome"),
                "gripper_command": result.get("gripper_command"),
                HISTORY_KEY: self._execution_history.snapshot(),
            },
        )

    def reset(self, seed: int):
        # Trial IDs are explicit; never modulo-wrap train/validation/test splits.
        fresh, limit = getattr(self, "fresh_starts", None), getattr(self, "native_step_limit", None)
        if not (0 <= seed < 50 or (fresh and seed >= 1000)):
            raise ValueError("PEAR LIBERO trial_id must be in [0, 50), or >= 1000 with fresh_starts")
        result = self._rpc(
            dict(
                command="reset",
                suite=self.suite,
                task_id=self.task_id,
                trial_id=seed,
                backend=self.backend,
                **({"fresh_starts": fresh} if fresh else {}),
                **({"native_step_limit": limit} if limit else {}),
                progress_target=getattr(self, "progress_target", None),
                record_path=str(Path(self.record_dir) / f"trial-{seed}.mp4")
                if self.record_dir
                else None,
            )
        )
        self._execution_history.clear()
        observation = self._observe(result)
        if self.teacher_context_mode == "one_transition":
            self._robot_episode_id, self._robot_observation_id = uuid.uuid4().hex, 0
            observation.context.update({EPISODE_KEY: self._robot_episode_id,
                                        OBSERVATION_KEY: 0, PRIOR_KEY: None})
        self._last_observation = deepcopy(observation)
        return observation

    def step(self, action):
        return self.step_with_actor(action, actor="unknown")

    def step_with_actor(self, action, *, actor):
        return self._step_macro(
            encode_action(action, clip=getattr(self, "action_contract", "bounded") == "bounded"),
            actor=actor,
        )

    def step_macro_with_actor(self, action, *, actor):
        """Explicit opt-in raw reference control; never reinterpret legacy actions."""
        if self.action_contract != "upstream":
            raise ValueError("Raw macro execution requires the upstream action contract")
        action = decode_macro_action("```json\n" + json.dumps(action, allow_nan=False) + "\n```")
        return self._step_macro(action, actor=actor)

    def _step_macro(self, executed_action, *, actor):
        if actor not in ("student", "teacher", "unknown"):
            raise ValueError("Execution actor must be student, teacher, or unknown")
        if self._last_observation is None:
            raise RuntimeError("Reset before stepping")
        result = self._rpc(dict(command="step", action=executed_action))
        success = bool(result.get("success", any(float(r) > 0 for r in result["rewards"])))
        observation, done = self._observe(result), bool(result["done"] or success)
        self._execution_history.record(
            self._last_observation, executed_action, observation,
            actor=actor, done=done, success=success,
        )
        observation.context[HISTORY_KEY] = self._execution_history.snapshot()
        if self.teacher_context_mode == "one_transition":
            self._robot_observation_id += 1
            observation.context.update({EPISODE_KEY: self._robot_episode_id,
                                        OBSERVATION_KEY: self._robot_observation_id})
            observation.context[PRIOR_KEY] = confirmed_transition(
                self._last_observation.context, executed_action, observation.context, actor,
                allow_unbounded_actions=getattr(self, "action_contract", "bounded") == "upstream",
            )
        self._last_observation = deepcopy(observation)
        return observation, done, success

    def close(self):
        if self.process.poll() is None:
            # EOF lets the worker finalize video and release the scene.
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()
