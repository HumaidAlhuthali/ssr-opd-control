"""Reference protocol/limits using fake HTTP and native RPC; no model or physics."""

import base64
import copy
import importlib.util
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from ssr_opd.execution_history import ExecutionLedger
from ssr_opd.pear import PearLibero, PearTeacher, decode_macro_action, encode_action
from ssr_opd.teacher_protocol import sampling_parameters
from ssr_opd.transition_history import PRIOR_KEY, validate_transition_context


@pytest.fixture
def runner(monkeypatch):
    folder = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "_pear_reference_test", folder / "diagnose_pear_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def robot():
    env = PearLibero.__new__(PearLibero)
    env.action_contract = "upstream"
    env.teacher_context_mode = "one_transition"
    env._robot_episode_id, env._robot_observation_id = None, 0
    env._execution_history = ExecutionLedger(allow_unbounded_actions=True)
    env._last_observation = None
    env.image_side, env.record_dir = 2, None
    env.backend, env.suite, env.task_id = "persistent", "libero_object", 1
    env.commands, env.resets = [], []
    env.steps, env.native, env.success_after = 0, 0, 3
    env.fail_native, env.reject_step, env.closed = False, False, False
    stream = io.BytesIO()
    Image.new("RGB", (512, 512), "blue").save(stream, format="PNG")
    images = [base64.b64encode(stream.getvalue()).decode()] * 2

    def rpc(request):
        if request["command"] == "reset":
            env.steps, env.native = 0, 0
            env.resets.append(request["trial_id"])
        else:
            if env.reject_step:
                raise RuntimeError("unconfirmed native call")
            env.commands.append(copy.deepcopy(request["action"]))
            env.steps += 1
            env.native = 280 if env.fail_native else env.native + 7
        success = env.steps >= env.success_after and not env.fail_native
        return dict(
            images=images,
            state=dict(
                arm=dict(x=float(env.steps), y=0, z=10, roll=0, pitch=0, yaw=0),
                gripper=dict(width=8),
            ),
            instruction="pick up the cream cheese and place it in the basket",
            native_steps=env.native,
            native_step_limit=280,
            gripper_command=1.0,
            outcome="reached",
            done=success or env.native == 280,
            success=success,
            rewards=[0],
        )

    env._rpc = rpc
    env.close = lambda: setattr(env, "closed", True)
    return env


def raw_action():
    return dict(
        arm=dict(x=25.123456789123, y=0, z=-24.5, roll=0, pitch=0, yaw=0),
        gripper=dict(width=-0.000000001),
    )


def test_enabled_contract_reaches_actual_reference_http(runner, robot, tmp_path):
    from ssr_opd.teacher_control_contract import UPSTREAM_CONTROL_CONTRACT_TEXT

    teacher, requests = make_teacher(runner)
    teacher.control_contract = True
    teacher.action_contract = "upstream"
    teacher.context_mode = "one_transition"
    teacher.history_turns = 0
    teacher.build_payload = lambda observation, samples: PearTeacher.build_payload(
        teacher, observation, samples,
    )
    result = runner.evaluate_episode(
        robot, teacher, "one_transition", 0, tmp_path, time.monotonic() + 10,
    )
    assert result["success"] and len(requests) == 3
    for request in requests:
        assert request["n"] == 1
        for message in request["messages"]:
            if message["role"] == "user":
                text = message["content"][0]["text"]
                assert UPSTREAM_CONTROL_CONTRACT_TEXT in text
                assert '"gripper_command": 1.0' in text


def make_teacher(runner, *, finish="stop", counter_error=None, tokens=10, prompt_tokens=100,
                 response_message=None):
    requests = []

    def transport(request):
        request_body = json.loads(request.content)
        requests.append(request_body)
        message = (copy.deepcopy(response_message) if response_message is not None else dict(
            role="assistant", content="```json\n" + json.dumps(raw_action()) + "\n```",
            reasoning="observed actual previous camera state",
        ))
        return httpx.Response(
            200,
            json=dict(
                choices=[
                    dict(
                        index=0,
                        finish_reason=finish,
                        message=message,
                    )
                ],
                usage=dict(prompt_tokens=prompt_tokens, completion_tokens=tokens),
            ),
        )

    class Counter:
        manifest = dict(model_id=runner.MODEL_ID, max_model_len=65536, image_limit=64)

        def validate(self, payload):
            if counter_error:
                raise ValueError(counter_error)
            return dict(prompt_tokens=100, total_token_budget=100 + payload["max_tokens"])

    teacher = SimpleNamespace(
        template="{environment}TASK {instruction}",
        environment="original camera facts",
        parameters=sampling_parameters(max_tokens=8192, **runner.SAMPLING),
        model="bf16",
        client=httpx.Client(
            base_url="http://test.invalid/v1/", transport=httpx.MockTransport(transport)
        ),
        prompt_budget=Counter(),
        request_manifest={},
        manifest=dict(root=runner.MODEL_ID),
    )
    teacher.healthcheck = lambda: None
    teacher.close = teacher.client.close
    return teacher, requests


@pytest.mark.parametrize("mode", ["full_history", "one_transition"])
def test_reference_reasoning_fallback_preserves_exact_macro_and_raw_history(
    runner, robot, tmp_path, mode,
):
    text = "```json\n" + json.dumps(raw_action()) + "\n```"
    message = dict(role="assistant", content=None, reasoning="Sanitized explanation.\n" + text)
    teacher, requests = make_teacher(runner, response_message=message)
    result = runner.evaluate_episode(robot, teacher, mode, 0, tmp_path, time.monotonic() + 30)
    teacher.close()
    assert result["success"] and robot.commands == [raw_action()] * 3
    if mode == "full_history":
        assert requests[1]["messages"][2] == message  # Never invent a returned final answer.
    else:
        assert requests[1]["messages"][2]["content"] is not None
        assert "reasoning" not in requests[1]["messages"][2]
    for turn in range(3):
        folder = tmp_path / mode / "trial-0" / f"turn-{turn:03d}"
        record = json.loads((folder / "action.json").read_text())
        assert record["executed_macro"] == raw_action()
        assert record["action_parsing"] == dict(
            version=runner.PEAR_ACTION_PARSING_VERSION, source="reasoning",
        )
        assert json.loads((folder / "response.txt").read_text())["choices"][0]["message"] == message


@pytest.mark.parametrize("mode", ["full_history", "one_transition"])
def test_raw_teacher_execution_and_exact_history_semantics(runner, robot, tmp_path, mode):
    teacher, requests = make_teacher(runner)
    result = runner.evaluate_episode(robot, teacher, mode, 0, tmp_path, time.monotonic() + 30)
    teacher.close()
    assert result["success"] and result["completed"] and result["executed_actions"] == 3
    assert robot.commands == [raw_action()] * 3
    assert requests[0]["messages"][1]["content"][0]["text"].endswith(runner.REMINDER)
    assert "Robot control contract" not in json.dumps(requests)
    if mode == "full_history":
        assert len(requests[2]["messages"]) == 6
        assert requests[2]["messages"][2]["reasoning"] == "observed actual previous camera state"
        assert decode_macro_action(requests[2]["messages"][2]["content"]) == raw_action()
    else:
        assert len(requests[2]["messages"]) == 4
        assert set(requests[2]["messages"][2]) == {"role", "content"}
        assert decode_macro_action(requests[2]["messages"][2]["content"]) == raw_action()
    for turn in range(3):
        folder = tmp_path / mode / "trial-0" / f"turn-{turn:03d}"
        assert json.loads((folder / "action.json").read_text())["executed_macro"] == raw_action()
        assert (folder / "response.txt").is_file()
        assert (folder / "token-budget.json").is_file()


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"finish": "length"}, "completion_token_limit"),
        ({"prompt_tokens": 99}, "diagnostic_error"),
        (
            {"counter_error": "Teacher prompt plus output exceeds the declared context limit"},
            "context_token_limit",
        ),
    ],
)
def test_unusable_response_or_capacity_never_executes(runner, robot, tmp_path, kwargs, reason):
    teacher, requests = make_teacher(runner, **kwargs)
    result = runner.evaluate_episode(
        robot, teacher, "full_history", 0, tmp_path, time.monotonic() + 30
    )
    teacher.close()
    assert not robot.commands and not result["success"] and not result["completed"]
    assert result["termination_reason"] == reason
    assert len(requests) == (0 if "counter_error" in kwargs else 1)


@pytest.mark.parametrize("tokens,prompt_tokens,valid_usage", [
    (8192, 100, True),
    (8193, 100, False),
    (8192, 99, False),
    (True, 100, False),
    (-1, 100, False),
    (8192, True, False),
])
def test_length_exhaustion_accounts_only_verified_usage_without_execution(
    runner, robot, tmp_path, tokens, prompt_tokens, valid_usage,
):
    teacher, requests = make_teacher(
        runner, finish="length", tokens=tokens, prompt_tokens=prompt_tokens,
    )
    original_transport = teacher.client._transport

    def no_answer(request):
        response = original_transport.handle_request(request)
        body = response.json()
        body["choices"][0]["message"]["content"] = None
        return httpx.Response(200, json=body)

    teacher.client._transport = httpx.MockTransport(no_answer)
    result = runner.evaluate_episode(
        robot, teacher, "full_history", 0, tmp_path, time.monotonic() + 30,
    )
    teacher.close()
    assert not robot.commands and len(requests) == 1
    assert not result["success"] and not result["completed"]
    assert not result["execution_uncertain"] and result["executed_actions"] == 0
    assert result["truncated"] is valid_usage
    assert result["aborted"] is not valid_usage
    assert result["completion_tokens"] == (8192 if valid_usage else 0)
    assert result["termination_reason"] == (
        "completion_token_limit" if valid_usage else "diagnostic_error"
    )
    assert not (tmp_path / "full_history/trial-0/turn-000/action.json").exists()


def test_unconfirmed_native_execution_never_commits_history(runner, robot, tmp_path):
    robot.reject_step = True
    teacher, requests = make_teacher(runner)
    result = runner.evaluate_episode(
        robot, teacher, "full_history", 0, tmp_path, time.monotonic() + 30
    )
    teacher.close()
    assert result["aborted"] and result["execution_uncertain"] and len(requests) == 1
    assert result["executed_actions"] == 0 and robot._last_observation.context[PRIOR_KEY] is None
    record = json.loads((tmp_path / "full_history/trial-0/turn-000/action.json").read_text())
    assert record["execution_status"] == "pending" and not record["action_executed"]


def test_token_and_macro_caps_stop_without_fabricating_native_completion(runner, robot, tmp_path):
    robot.success_after = 50
    teacher, requests = make_teacher(runner, tokens=8192)
    result = runner.evaluate_episode(
        robot, teacher, "full_history", 0, tmp_path, time.monotonic() + 30
    )
    teacher.close()
    assert len(requests) == 4 and result["completion_tokens"] == 32768
    assert result["truncated"] and not result["completed"]
    assert result["termination_reason"] == "completion_token_limit"
    teacher, requests = make_teacher(runner)
    result = runner.evaluate_episode(
        robot, teacher, "full_history", 1, tmp_path, time.monotonic() + 30
    )
    teacher.close()
    assert len(requests) == 24 and result["native_steps"] == 168
    assert result["termination_reason"] == "macro_request_limit" and not result["completed"]


def test_expired_deadline_prevents_reset_or_request(runner, robot, tmp_path):
    teacher, requests = make_teacher(runner)
    result = runner.evaluate_episode(
        robot, teacher, "full_history", 0, tmp_path, time.monotonic() - 1
    )
    teacher.close()
    assert not robot.resets and not requests and result["truncated"]


def test_normalized_student_actions_follow_trusted_raw_contract(robot):
    robot.reset(0)
    action = np.array([1.5, 0, -2, 0, 0, 0, 0], dtype=np.float32)
    after, _, _ = robot.step_with_actor(action, actor="student")
    assert robot.commands[0] == encode_action(action, clip=False)
    assert robot.commands[0]["arm"]["x"] == 30
    assert (
        validate_transition_context(after.context, allow_unbounded_actions=True)["actor"]
        == "student"
    )
    with pytest.raises(ValueError, match="clipped robot macro"):
        validate_transition_context(after.context)
    robot.action_contract = "bounded"
    with pytest.raises(ValueError, match="requires the upstream"):
        robot.step_macro_with_actor(raw_action(), actor="teacher")


def test_bf16_healthcheck_accepts_only_counter_identity(runner, tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}{instruction}")
    (folder / "environment_prompt.md").write_text("original")
    root = runner.MODEL_ID
    counter = SimpleNamespace(manifest=dict(model_id=root, max_model_len=65536, image_limit=4))
    body = dict(data=[dict(id="bf16", root=root, max_model_len=65536)])
    teacher = PearTeacher(
        "http://test.invalid/v1/",
        "bf16",
        str(tmp_path),
        **runner.SAMPLING,
        context_mode="one_transition",
        prompt_budget=counter,
        action_contract="upstream",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)),
    )
    assert teacher.healthcheck() == ["bf16"]
    body["data"][0]["root"] += "-NVFP4"
    with pytest.raises(ValueError, match="root differs"):
        teacher.healthcheck()
    teacher.close()


@pytest.mark.parametrize("model_id,revision", [
    ("mit-han-lab/Qwen3.8-27B-PEAR", "65176e435e5fa80a059ebfafaf8215e6ad00a83e"),
    (None, "550e58fc944fce57739253a9a880b7615177acc5"),
])
@pytest.mark.parametrize("root_kind,accepted", [
    ("canonical_id", True),
    ("pinned_cache", True),
    ("different_cache_prefix", True),
    ("wrong_repository", False),
    ("wrong_revision", False),
    ("revision_prefix", False),
    ("relative_path", False),
    ("alias", False),
    ("traversal", False),
    ("dot_component", False),
    ("duplicate_slash", False),
    ("extra_suffix", False),
    ("not_string", False),
    ("missing_manifest_revision", False),
    ("invalid_manifest_revision", False),
])
def test_healthcheck_resolves_only_exact_pinned_cache_identity(
    runner, tmp_path, model_id, revision, root_kind, accepted,
):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}{instruction}")
    (folder / "environment_prompt.md").write_text("original")
    expected = model_id or "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4"
    suffix = f"models--{expected.replace('/', '--')}/snapshots/{revision}"
    root = f"/opt/pear-hf/{suffix}"
    roots = {
        "canonical_id": expected,
        "pinned_cache": root,
        "different_cache_prefix": f"/home/user/.cache/huggingface/hub/{suffix}",
        "wrong_repository": root.replace("mit-han-lab", "other-owner"),
        "wrong_revision": root.replace(revision, "0" * 40),
        "revision_prefix": root.replace(revision, revision[:7]),
        "relative_path": root.lstrip("/"),
        "alias": "pear-bf16-65176e4",
        "traversal": root.replace("/opt/", "/opt/../"),
        "dot_component": root.replace("/opt/", "/opt/./"),
        "duplicate_slash": root.replace("/opt/", "/opt//"),
        "extra_suffix": root + "/weights",
        "not_string": {"root": root},
        "missing_manifest_revision": root,
        "invalid_manifest_revision": root.replace(revision, "main"),
    }
    budget_manifest = dict(revision=revision, max_model_len=65536, image_limit=4)
    if model_id is not None:
        budget_manifest["model_id"] = model_id
    if root_kind == "missing_manifest_revision":
        budget_manifest.pop("revision")
    elif root_kind == "invalid_manifest_revision":
        budget_manifest["revision"] = "main"
    metadata = dict(id="pear", root=roots[root_kind], max_model_len=65536)
    teacher = PearTeacher(
        "http://test.invalid/v1/", "pear", str(tmp_path),
        **runner.SAMPLING, context_mode="one_transition",
        prompt_budget=SimpleNamespace(manifest=budget_manifest),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [metadata]}),
        ),
    )
    try:
        if accepted:
            assert teacher.healthcheck() == ["pear"]
            assert teacher.manifest == metadata  # Keep the server's actual provenance.
        else:
            with pytest.raises(ValueError, match="root differs"):
                teacher.healthcheck()
    finally:
        teacher.close()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("effort", ["xhigh", "medium"])
def test_sequence_requires_three_reference_successes_before_restricted_mode(
    runner,
    robot,
    tmp_path,
    monkeypatch,
    failure,
    effort,
):
    reviewed_sampling = {**runner.SAMPLING, "reasoning_effort": effort}
    review = dict(
        teacher_reference_proposal=dict(
            model_id=runner.MODEL_ID,
            revision=runner.BF16_REVISION,
            pear_source_commit=runner.SOURCE_COMMIT,
            sampling=reviewed_sampling,
            reference_episode_resource_caps=runner.LIMITS,
            first_task=dict(
                suite="libero_object", task_id=1, training_start_ids=[0, 1, 2], native_horizon=280
            ),
        )
    )
    server = dict(
        model_id=runner.MODEL_ID,
        revision=runner.BF16_REVISION,
        precision="BF16",
        max_model_len=65536,
        max_images_per_prompt=64,
        vllm_version="0.28.0",
        transformers_version="5.10.4",
    )
    runner.write_json(tmp_path / "review.json", review)
    runner.write_json(tmp_path / "server.json", server)
    teacher, requests = make_teacher(runner)
    teacher.close = lambda: None
    robot.fail_native = failure
    monkeypatch.setattr(
        runner,
        "source_hashes",
        lambda root: {"upstream/" + key: value for key, value in runner.UPSTREAM_SHA.items()},
    )
    monkeypatch.setattr(runner, "LocalPromptBudget", lambda *a, **k: teacher.prompt_budget)
    teacher_arguments = []

    def teacher_factory(*args, **kwargs):
        teacher_arguments.append(kwargs)
        effective = {key: kwargs[key] for key in runner.SAMPLING}
        teacher.parameters = sampling_parameters(max_tokens=kwargs["max_tokens"], **effective)
        return teacher

    monkeypatch.setattr(runner, "PearTeacher", teacher_factory)
    monkeypatch.setattr(runner, "PearLibero", lambda *a, **k: robot)
    args = SimpleNamespace(
        review=tmp_path / "review.json",
        server_manifest=tmp_path / "server.json",
        wall_seconds=30,
        pear_root="unused",
        context_mode="both",
        reference_report=None,
        output=tmp_path / "output",
        tokenizer_snapshot="unused",
        tokenizer_python="unused",
        teacher_url="unused",
        teacher_model="unused",
        simulator_python="unused",
        record_video=False,
    )
    report = runner.run(args)
    teacher.client.close()
    assert not report.get("run_error"), report
    assert robot.resets == ([0] if failure else [0, 1, 2, 0, 1, 2])
    assert report["full_history_passed"] is not failure
    assert report["one_transition_passed"] is not failure
    assert report["training_updates"] == 0 and not report["student_labels_authorized"]
    assert report["binding"]["sampling"] == reviewed_sampling
    assert runner.SAMPLING["reasoning_effort"] == "xhigh"
    assert teacher_arguments
    assert all(
        {key: call[key] for key in runner.SAMPLING} == reviewed_sampling
        for call in teacher_arguments
    )
    assert requests
    assert all(
        request["chat_template_kwargs"]["reasoning_effort"] == effort for request in requests
    )
    setup = json.loads((args.output / "setup.json").read_text())
    assert setup["binding"]["sampling"] == reviewed_sampling
    if not failure:
        summary = args.output / "summary.json"
        assert runner.verify_reference(summary, report["binding"]) == runner.digest(summary)
        changed_effort = copy.deepcopy(report["binding"])
        changed_effort["sampling"]["reasoning_effort"] = (
            "medium" if effort == "xhigh" else "xhigh"
        )
        with pytest.raises(ValueError, match="successful exact reference protocol"):
            runner.verify_reference(summary, changed_effort)
        artifact = args.output / next(iter(report["artifacts"]))
        artifact.write_text("changed")
        with pytest.raises(ValueError, match="evidence is absent or changed"):
            runner.verify_reference(summary, report["binding"])


@pytest.mark.parametrize("change", [
    {"reasoning_effort": "high"},
    {"reasoning_effort": "low"},
    {"reasoning_effort": None},
    {"temperature": 0.7},
    {"temperature": True},
    {"top_p": 0.9},
    {"top_k": 20},
    {"repetition_penalty": 1.1},
    {"enable_thinking": False},
    {"preserve_thinking": False},
    {"unreviewed_setting": True},
])
def test_reference_rejects_unreviewed_sampling_before_runtime(
    runner, tmp_path, monkeypatch, change,
):
    review = dict(teacher_reference_proposal=dict(
        model_id=runner.MODEL_ID,
        revision=runner.BF16_REVISION,
        pear_source_commit=runner.SOURCE_COMMIT,
        sampling={**runner.SAMPLING, "reasoning_effort": "medium", **change},
        reference_episode_resource_caps=runner.LIMITS,
        first_task=dict(
            suite="libero_object", task_id=1, training_start_ids=[0, 1, 2], native_horizon=280,
        ),
    ))
    runner.write_json(tmp_path / "review.json", review)
    runner.write_json(tmp_path / "server.json", {})

    def forbidden(*args, **kwargs):
        pytest.fail("Unreviewed sampling must fail before runtime creation")

    monkeypatch.setattr(runner, "PearTeacher", forbidden)
    monkeypatch.setattr(runner, "PearLibero", forbidden)
    monkeypatch.setattr(runner, "LocalPromptBudget", forbidden)
    with pytest.raises(ValueError, match="approved bounded PEAR setup"):
        runner.run(SimpleNamespace(
            review=tmp_path / "review.json", server_manifest=tmp_path / "server.json",
        ))
