"""HTTP provenance tests use mocked transport and fake physics only."""

import json

import pytest
from PIL import Image
from test_student_diagnostic_continuation import rebind, saved, start

from ssr_opd import diagnostic_continuation as continuation
from ssr_opd import observation_archive as archive
from ssr_opd.pear import image_to_base64


def record_for(parent, index=0):
    traces = json.loads((parent / "trace.json").read_text())
    path = parent / traces[index]["archive_record"]
    return traces, path, json.loads(path.read_text())


def resign(parent, traces, path, record, index=0):
    record.pop("record_sha256")
    record["record_sha256"] = archive._sha(archive._json_bytes(record))
    path.write_text(json.dumps(record))
    traces[index]["record_sha256"] = record["record_sha256"]
    (parent / "trace.json").write_text(json.dumps(traces))
    rebind(parent)


@pytest.mark.parametrize("field", ["request", "response", "http"])
def test_http_blob_corruption_is_detected(parent_factory, field):
    parent = parent_factory()
    _, _, record = record_for(parent)
    (parent / "archive" / record["teacher_evidence"][field]["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="blob hash"):
        continuation.load_verified_replay_chain(parent, require_teacher_evidence=True)


@pytest.fixture
def parent_factory(monkeypatch, tmp_path):
    def make():
        parent = tmp_path / "parent"
        start(monkeypatch, parent)
        return parent
    return make


@pytest.mark.parametrize("mutation,match", [
    ("target", "decoded target"),
    ("response_model", "response model"),
    ("missing_sample", "sample count"),
    ("duplicate_index", "complete, unique"),
    ("boolean_index", "complete, unique"),
    ("truncated", "normally finished"),
    ("request_id", "request ID"),
    ("status", "not successful"),
    ("image", "images/state/history"),
    ("state", "images/state/history"),
    ("temperature", "sampling parameters"),
    ("request_model", "request model"),
    ("uid", "UID/kind"),
    ("observation", "immutable pre-observation"),
    ("prompt", "template hash"),
])
def test_rehashed_wrong_http_semantics_still_rejected(parent_factory, mutation, match):
    parent = parent_factory()
    traces, path, record = record_for(parent)
    proof = record["teacher_evidence"]
    if mutation in {"uid", "observation", "prompt"}:
        if mutation == "uid":
            proof["uid"] = "another-observation"
        elif mutation == "observation":
            proof["observation_sha256"] = "0" * 64
        else:
            proof["prompts"]["system"] += "invented hint"
    else:
        field = ("request" if mutation in {"image", "state", "temperature", "request_model"}
                 else "http" if mutation == "status" else "response")
        suffix = "txt" if field == "response" else "json"
        value = json.loads(archive._read_blob(parent / "archive", proof[field], suffix))
        if mutation == "target":
            value["choices"][0]["message"]["content"] = value["choices"][0]["message"][
                "content"].replace('"x": 20.0', '"x": 10.0')
        elif mutation == "response_model":
            value["model"] = "scripted-surrogate"
        elif mutation == "missing_sample":
            value["choices"].pop()
        elif mutation == "duplicate_index":
            value["choices"][1]["index"] = 0
        elif mutation == "boolean_index":
            value["choices"][1]["index"] = True
        elif mutation == "truncated":
            value["choices"][1]["finish_reason"] = "length"
        elif mutation == "request_id":
            value["id"] = "other-request"
        elif mutation == "status":
            value["status_code"] = 503
        elif mutation == "image":
            value["messages"][-1]["content"][2]["image_url"]["url"] = (
                "data:image/png;base64," + image_to_base64(Image.new("RGB", (2, 2), "green"))
            )
        elif mutation == "state":
            value["messages"][-1]["content"][0]["text"] = value["messages"][-1][
                "content"][0]["text"].replace('"x": 0.0', '"x": 99.0')
        elif mutation == "temperature":
            value["temperature"] = .9
        elif mutation == "request_model":
            value["model"] = "scripted-surrogate"
        descriptor, raw = archive._blob(archive._json_bytes(value), suffix)
        archive._publish(parent / "archive" / descriptor["path"], raw)
        proof[field] = descriptor
    resign(parent, traces, path, record)
    with pytest.raises(ValueError, match=match):
        continuation.load_verified_replay_chain(parent, require_teacher_evidence=True)


def test_legacy_chain_readable_but_cannot_continue_or_qualify(parent_factory):
    parent = parent_factory()
    traces = json.loads((parent / "trace.json").read_text())
    for index in range(len(traces)):
        traces, path, record = record_for(parent, index)
        record["schema_version"] = 1
        record.pop("teacher_evidence")
        resign(parent, traces, path, record, index)
    state = saved(parent)
    state["continuation_version"] = 1
    rebind(parent, state)
    integrity = parent / "continuation-integrity.json"
    binding = json.loads(integrity.read_text())
    binding["schema_version"] = 1
    integrity.write_text(json.dumps(binding))
    verified = continuation.load_verified_replay_chain(parent)
    assert verified["http_response_derivation_verified"] is False
    with pytest.raises(ValueError, match="Legacy continuation"):
        continuation.load_verified_replay_chain(parent, require_teacher_evidence=True)


def test_new_http_archive_preserves_full_response_and_request(parent_factory):
    parent = parent_factory()
    verified = continuation.load_verified_replay_chain(parent, require_teacher_evidence=True)
    assert verified["http_response_derivation_verified"] is True
    traces, _, record = record_for(parent)
    proof = record["teacher_evidence"]
    raw = archive._read_blob(parent / "archive", proof["response"], "txt")
    assert raw == (parent / "label-000/response.txt").read_bytes()
    request = json.loads(archive._read_blob(parent / "archive", proof["request"], "json"))
    assert request["n"] == 2 and proof["uid"] == traces[0]["uid"]
    # Loose audit files are not the authority; immutable blob copies retain evidence.
    (parent / "label-000/response.txt").unlink()
    assert continuation.load_verified_replay_chain(
        parent, require_teacher_evidence=True,
    )["http_response_derivation_verified"]


@pytest.mark.parametrize("parsing", ["recorded", "missing", "wrong_version", "wrong_source"])
def test_reasoning_field_wire_archive_requires_exact_parser_provenance(parent_factory, parsing):
    from ssr_opd.pear import PEAR_ACTION_PARSING_VERSION

    parent = parent_factory()
    traces, path, record = record_for(parent)
    proof = record["teacher_evidence"]
    body = json.loads(archive._read_blob(parent / "archive", proof["response"], "txt"))
    message = body["choices"][0]["message"]
    # Keep the exact target; only model the provider's relocation into reasoning.
    message["reasoning"] = message["content"]
    message["content"] = None
    descriptor, raw = archive._blob(archive._json_bytes(body), "txt")
    archive._publish(parent / "archive" / descriptor["path"], raw)
    proof["response"] = descriptor
    proof["action_parsing"] = dict(version=PEAR_ACTION_PARSING_VERSION,
                                    choice_sources=["reasoning", "content"])
    if parsing == "missing":
        proof.pop("action_parsing")
    elif parsing == "wrong_version":
        proof["action_parsing"]["version"] = "arbitrary-last-json"
    elif parsing == "wrong_source":
        proof["action_parsing"]["choice_sources"] = ["content", "content"]
    resign(parent, traces, path, record)
    if parsing == "recorded":
        assert continuation.load_verified_replay_chain(
            parent, require_teacher_evidence=True,
        )["http_response_derivation_verified"]
    else:
        with pytest.raises(ValueError, match="parsing provenance"):
            continuation.load_verified_replay_chain(parent, require_teacher_evidence=True)


def test_legacy_content_archive_needs_no_retroactive_parser_metadata(parent_factory):
    parent = parent_factory()
    traces, path, record = record_for(parent)
    record["teacher_evidence"].pop("action_parsing")
    resign(parent, traces, path, record)
    assert continuation.load_verified_replay_chain(
        parent, require_teacher_evidence=True,
    )["http_response_derivation_verified"]
