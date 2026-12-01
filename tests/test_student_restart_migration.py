"""Teacher restart audit uses only CPU unit fakes; never serving or robotics services."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_student_diagnostic_continuation import assert_tensors_exact, saved
from test_student_online_diagnostic import config, dependencies, diagnostic

from ssr_opd import diagnostic_continuation as continuation

SERVER = json.loads((Path(__file__).parent / "fixtures/pear_bf16_server_manifest.json").read_text())


def discovery(created=100):
    return dict(id=SERVER["settings"]["served_model_name"], object="model", created=created,
                root=SERVER["model_id"], max_model_len=65536, owned_by="vllm", parent=None,
                permission=[dict(id=f"modelperm-{created}", created=created,
                                 object="model_permission", allow_sampling=True)])


def receipt_for(parent, current_config, sources):
    old = parent["state"]
    return dict(
        schema_version=1, kind=continuation.RESTART_KIND,
        parent_checkpoint_sha256=parent["checkpoint_sha256"],
        old_teacher_url=old["config"]["teacher_url"],
        new_teacher_url=current_config["teacher_url"],
        old_model_discovery=json.loads((parent["directory"] / "teacher-model.json").read_text()),
        new_model_discovery=discovery(200), old_server_manifest=copy.deepcopy(SERVER),
        new_server_manifest=copy.deepcopy(SERVER), source_before=old["source_sha256"],
        source_after=sources,
        reviewed_changes={name: dict(before=old["source_sha256"][name], after=sources[name],
                                     purpose=continuation.RESTART_SOURCE_PURPOSES[name])
                          for name in sources if old["source_sha256"][name] != sources[name]},
        review=dict(reviewer="unit-test", reason="Explicit exact diagnostic transport review"),
        long_run_authorized=False,
    )


def write_receipt(path, receipt):
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    return continuation.load_restart_receipt(path, continuation.sha256(path))


@pytest.fixture
def migration_case(tmp_path):
    before = dict(teacher_url="https://old.invalid/v1", teacher_model=discovery()["id"],
                  teacher_temperature=1.0)
    sources = dict(policy="a" * 64, student_diagnostic="b" * 64,
                   diagnostic_continuation="c" * 64, diagnostic="d" * 64)
    parent = dict(directory=tmp_path, checkpoint_sha256="e" * 64,
                  state=dict(config=before, source_sha256=sources))
    (tmp_path / "teacher-model.json").write_text(json.dumps(discovery()))
    current = before | dict(teacher_url="https://new.invalid/v1")
    new_sources = sources | dict(student_diagnostic="f" * 64)
    receipt = receipt_for(parent, current, new_sources)
    return parent, current, new_sources, receipt


def test_receipt_allows_only_reviewed_endpoint_and_ephemeral_discovery(migration_case, tmp_path):
    parent, cfg, sources, receipt = migration_case
    migration = write_receipt(tmp_path / "receipt.json", receipt)
    continuation.validate_restart_migration(migration, parent, cfg, sources, discovery(200))
    assert receipt["old_server_manifest"] == receipt["new_server_manifest"]
    assert continuation.canonical_sha256(SERVER) == continuation.PINNED_SERVER_MANIFEST_SHA256
    with pytest.raises(ValueError, match="Live teacher discovery"):
        continuation.validate_restart_migration(migration, parent, cfg, sources, discovery(201))


@pytest.mark.parametrize("change", ["config", "source", "source_review", "parent", "precision",
                                    "weights", "tokenizer", "sampling", "identity", "permission",
                                    "old_discovery", "missing_review", "long_run"])
def test_restart_fail_closed(migration_case, tmp_path, change):
    parent, cfg, sources, receipt = migration_case
    if change == "config":
        cfg["teacher_temperature"] = 0.1
    elif change == "source":
        sources["policy"] = "9" * 64
        receipt["source_after"] = sources
    elif change == "source_review":
        receipt["reviewed_changes"] = {}
    elif change == "parent":
        receipt["parent_checkpoint_sha256"] = "0" * 64
    elif change == "precision":
        receipt["new_server_manifest"]["precision"] = "FP8"
    elif change == "weights":
        receipt["new_server_manifest"]["weight_manifest"]["weights"][0]["sha256"] = "0" * 64
    elif change == "tokenizer":
        receipt["new_server_manifest"]["settings"]["tokenizer_revision"] = "0" * 40
    elif change == "sampling":
        receipt["new_server_manifest"]["settings"]["override_generation_config"]["top_p"] = 0.8
    elif change == "identity":
        receipt["new_model_discovery"]["root"] = "another/model"
    elif change == "permission":
        receipt["new_model_discovery"]["permission"][0]["allow_sampling"] = False
    elif change == "old_discovery":
        receipt["old_model_discovery"]["created"] += 1
    elif change == "missing_review":
        receipt["review"]["reason"] = ""
    elif change == "long_run":
        receipt["long_run_authorized"] = True
    migration = write_receipt(tmp_path / "receipt.json", receipt)
    with pytest.raises(ValueError):
        continuation.validate_restart_migration(migration, parent, cfg, sources)


def test_receipt_digest_and_explicit_pair_required(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text("{}")
    for candidate_path, pin in ((path, None), (None, "0" * 64), (path, "0" * 64)):
        with pytest.raises(ValueError):
            continuation.load_restart_receipt(candidate_path, pin)
    with pytest.raises(ValueError, match="verify live discovery"):
        diagnostic.run(config(), diagnostic.Settings(), tmp_path / "unused", [0],
                       diagnostic.Budget(labels=0), continue_from=tmp_path / "unused-parent",
                       restart_receipt=path, restart_receipt_sha256=continuation.sha256(path))


def fake_dependencies(monkeypatch, cfg, model):
    env, events, requests = dependencies(monkeypatch, cfg, horizon=8)
    diagnostic.PearTeacher().manifest = copy.deepcopy(model)
    return env, events, requests


def test_restart_retains_exact_learner_rng_replay_and_valid_chain(monkeypatch, tmp_path):
    cfg = config(teacher_model=discovery()["id"], teacher_url="https://old.invalid/v1")
    parent_dir = tmp_path / "parent"
    fake_dependencies(monkeypatch, cfg, discovery())
    diagnostic.run(cfg, diagnostic.Settings(), parent_dir, [0],
                   diagnostic.Budget(labels=2, label_batch=1, updates_per_batch=2))
    parent = continuation.load_verified_replay_chain(parent_dir, require_teacher_evidence=True)
    previous = saved(parent_dir)
    # Unchanged server/reference run must match the migrated run bit for bit.
    fake_dependencies(monkeypatch, cfg, discovery())
    diagnostic.run(cfg, diagnostic.Settings(), tmp_path / "strict", [0],
                   diagnostic.Budget(labels=2, label_batch=1, updates_per_batch=2),
                   continue_from=parent_dir)
    cfg.teacher_url = "https://new.invalid/v1"
    sources = {k: v["sha256"] for k, v in diagnostic.source_hashes(cfg).items()}
    receipt = receipt_for(parent["terminal"], cfg.to_dict(), sources)
    path = tmp_path / "restart.json"
    migration = write_receipt(path, receipt)
    env, events, _ = fake_dependencies(monkeypatch, cfg, discovery(200))
    summary = diagnostic.run(
        cfg, diagnostic.Settings(), tmp_path / "migrated", [0],
        diagnostic.Budget(labels=2, label_batch=1, updates_per_batch=2),
        continue_from=parent_dir, restart_receipt=path,
        restart_receipt_sha256=migration["sha256"],
    )
    after, strict = saved(tmp_path / "migrated"), saved(tmp_path / "strict")
    for key in ("model", "optimizer", "rng_state"):
        assert_tensors_exact(after[key], strict[key])
    assert after["updates"] == 8 and after["total_labels"] == 4
    assert env.resets == [0] and events == ["student_step", "teacher_query"] * 2
    assert not summary["long_run_authorized"] and not summary["physics_resume"]
    for a, b in zip(after["replay"][:2], previous["replay"], strict=True):
        assert_tensors_exact(a, b)
    verified = continuation.load_verified_replay_chain(tmp_path / "migrated",
                                                       require_teacher_evidence=True)
    assert verified["http_response_derivation_verified"] and len(verified["nodes"]) == 2
    # The next restart-free segment still loads the entire migrated lineage.
    fake_dependencies(monkeypatch, cfg, discovery(200))
    diagnostic.run(cfg, diagnostic.Settings(), tmp_path / "next", [0],
                   diagnostic.Budget(labels=1, label_batch=1, updates_per_batch=1),
                   continue_from=tmp_path / "migrated")
    continuation.load_verified_replay_chain(tmp_path / "next", require_teacher_evidence=True)


def test_batch_fit_uses_only_fresh_rows_without_rng_mutation(monkeypatch, tmp_path):
    cfg = config()
    dependencies(monkeypatch, cfg, horizon=10)
    original = diagnostic.measure_batch_fit

    def checked(student, examples):
        before = torch.get_rng_state().clone()
        result = original(student, examples)
        assert torch.equal(before, torch.get_rng_state())
        return result

    monkeypatch.setattr(diagnostic, "measure_batch_fit", checked)
    summary = diagnostic.run(cfg, diagnostic.Settings(), tmp_path / "run", [0],
                             diagnostic.Budget(labels=4, label_batch=2, updates_per_batch=3))
    rows = summary["batch_fit_diagnostics"]
    assert [r["collection_policy_version"] for r in rows] == [0, 3]
    assert [r["after_policy_version"] for r in rows] == [3, 6]
    assert [r["replay_size"] for r in rows] == [2, 4]
    assert not set(rows[0]["fresh_uids"]) & set(rows[1]["fresh_uids"])
    for row in rows:
        assert len(row["fresh_uids"]) == 2 and row["qualification_evidence"] is False
        for phase in ("before", "after"):
            values = np.asarray(row[phase]["nll_each_row_sample"])
            assert values.shape == (2, 2) and np.isfinite(values).all()
            assert row[phase]["mean_sample_nll"] == pytest.approx(values.mean())
