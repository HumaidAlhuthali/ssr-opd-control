"""Opt-in context semantics must remain bound across configuration and artifacts."""

import json
import runpy
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from test_teacher_protocol import explicit_config
from test_transition_history import Counter, make_teacher

from ssr_opd import teacher_prompt_budget
from ssr_opd.config import Config
from ssr_opd.teacher_protocol import configured_manifest, protocol_sha256


def config(**changes):
    options = dict(environment="pear_libero", pear_root="unused", simulator_python="unused",
                   handoff={"min_validation_episodes": 10},
                   teacher_context_mode="one_transition", teacher_tokenizer_snapshot="pinned",
                   teacher_tokenizer_python="python", teacher_context_limit=10240,
                   teacher_max_tokens=5000)
    options.update(changes)
    return explicit_config(**options)


@pytest.mark.parametrize("change", [
    dict(teacher_context_mode="rolling"), dict(teacher_history_turns=1),
    dict(environment="pick_place"),
    dict(teacher_context_limit=None), dict(teacher_context_limit=True),
    dict(teacher_context_limit=5000), dict(teacher_tokenizer_python=None),
    dict(teacher_tokenizer_snapshot=""),
])
def test_transition_config_rejects_missing_or_mixed_context_contract(change):
    with pytest.raises(ValueError):
        config(**change)


def test_transition_requires_explicit_sampling_but_legacy_config_stays_compatible():
    old = Config(teacher_history_turns=4)
    assert old.teacher_context_mode == "legacy"
    assert Config(**old.to_dict()) == old
    with pytest.raises(ValueError, match="explicit"):
        replace(old, environment="pear_libero", pear_root="unused", simulator_python="unused",
                teacher_context_mode="one_transition", teacher_history_turns=0,
                teacher_tokenizer_snapshot="pinned", teacher_tokenizer_python="python",
                teacher_context_limit=10240)


@pytest.mark.parametrize("root,capacity,valid", [
    ("mit-han-lab/Qwen3.8-27B-PEAR-NVFP4", 10240, True),
    ("another-model", 10240, False),
    ("mit-han-lab/Qwen3.8-27B-PEAR-NVFP4", 8192, False),
    ("mit-han-lab/Qwen3.8-27B-PEAR-NVFP4", None, False),
])
def test_transition_healthcheck_requires_declared_endpoint_capacity(
    tmp_path, root, capacity, valid,
):
    instance, _, _ = make_teacher(tmp_path)
    instance.client.close()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [dict(id="pear", root=root,
                                                      max_model_len=capacity)]})

    instance.client = httpx.Client(
        base_url="http://test/v1/", transport=httpx.MockTransport(handler),
    )
    try:
        if valid:
            assert instance.healthcheck() == ["pear"]
        else:
            with pytest.raises(ValueError):
                instance.healthcheck()
    finally:
        instance.close()
    assert len(requests) == 1 and requests[0].method == "GET"


def test_offline_candidate_cannot_relabel_saved_context_or_sampling(monkeypatch, tmp_path):
    folder = tmp_path / "pear/envs/libero"
    folder.mkdir(parents=True)
    (folder.parent / "system_prompt.md").write_text("{environment}{instruction}")
    (folder / "environment_prompt.md").write_text("fixed camera axes")
    monkeypatch.setattr(teacher_prompt_budget, "LocalPromptBudget", lambda *a, **kw: Counter())
    cfg = config(pear_root=str(tmp_path))
    manifest = configured_manifest(cfg, require_explicit=True)
    source = dict(config=cfg.to_dict(), teacher_context_manifest=manifest)
    script = runpy.run_path(str(Path(__file__).parents[1]
                                / "scripts/diagnose_student_conditioning.py"))
    validate = script["validate_replay_configuration"]
    validate(cfg, source)
    with pytest.raises(ValueError, match="context_mode"):
        validate(replace(cfg, teacher_context_mode="legacy"), source)
    with pytest.raises(ValueError, match="teacher sampling parameters"):
        validate(replace(cfg, teacher_temperature=1.0), source)
    with pytest.raises(ValueError, match="contract"):
        validate(cfg, dict(source, teacher_context_manifest=None))
    changed = deepcopy(manifest)
    changed["prompt_budget"]["image_limit"] = 2
    assert protocol_sha256(changed) != protocol_sha256(manifest)


def test_bundled_transition_config_is_explicit_bounded_and_preserves_k_two():
    path = Path(__file__).parents[1] / "configs/pear_libero_one_transition_diagnostic.json"
    cfg = Config(**json.loads(path.read_text()))
    assert cfg.teacher_context_mode == "one_transition"
    assert cfg.teacher_samples == 2 and cfg.teacher_history_turns == 0
    assert cfg.teacher_context_limit == 10240 and cfg.teacher_max_tokens == 5000
    assert cfg.vlm_state_encoding == "continuous" and cfg.vlm_spatial_side == 16
