"""Execute the launcher's actual Python with fake package/patch metadata, never CUDA."""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LAUNCHER = Path(__file__).parents[1] / "scripts/serve_pear_4090_vllm.sh"
SOURCE = LAUNCHER.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
PATCH_SHA = "ddf19d5377cf8cd12d4c8e9fa41c533fb45b5dc9341670c96943f4dba5835ea0"
FAKE_MODULE = b"# Unit-test fake; not real vLLM code and never executed.\n"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for name in ("OPD_IMAGE_LIMIT", "OPD_MAX_MODEL_LEN", "OPD_CPU_OFFLOAD_GB",
                 "OPD_GPU_MEMORY_UTILIZATION"):
        monkeypatch.delenv(name, raising=False)
    versions = {"vllm": "0.28.0"}
    monkeypatch.setattr(importlib.metadata, "version", lambda name: versions.get(name, "1.0"))
    module = tmp_path / "unit-fake-marlin.py"
    module.write_bytes(FAKE_MODULE)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _: SimpleNamespace(
        locate_file=lambda _: module,
    ))
    # Mock only the synthetic fixture digest. Production still compares the real
    # installed module against the literal reviewed SHA; no external file needed.
    real_sha = hashlib.sha256
    monkeypatch.setattr(hashlib, "sha256", lambda data=b"", *a, **kw: (
        SimpleNamespace(hexdigest=lambda: PATCH_SHA) if data == FAKE_MODULE
        else real_sha(data, *a, **kw)
    ))
    patch = tmp_path / "runs/marlin-memory-patch.json"
    patch.parent.mkdir()
    recorded = dict(patch_id="ssr-opd-vllm-0.28.0-marlin-memory-v1", vllm_version="0.28.0",
                    current_sha256=PATCH_SHA, status="patched")
    patch.write_text(json.dumps(recorded))

    def execute(*, print_config=True):
        monkeypatch.setattr(sys, "argv", ["-", str(tmp_path)]
                            + (["--print-config"] if print_config else []))
        with pytest.raises(SystemExit) as error:
            exec(compile(SOURCE, str(LAUNCHER), "exec"), {"__name__": "__main__"})
        return error.value.code

    return SimpleNamespace(root=tmp_path, module=module, patch=patch, recorded=recorded,
                           versions=versions, execute=execute)


def test_default_uses_gpu_resident_profile_and_verifies_actual_patch(runtime, capsys):
    assert runtime.execute() == 0
    manifest = json.loads(capsys.readouterr().out)
    settings = manifest["settings"]
    assert settings["cpu_offload_gb"] == 0
    assert settings["gpu_memory_utilization"] == .93
    assert settings["limit_mm_per_prompt"] == {"image": 2, "video": 0}
    assert settings["quantization"] == "modelopt_mixed"
    assert settings["max_model_len"] == 8192
    assert manifest["launch_profile"] == "gpu_resident"
    assert manifest["marlin_patch_verification"] == dict(
        required=True, status="verified",
        patch_id="ssr-opd-vllm-0.28.0-marlin-memory-v1", module_sha256=PATCH_SHA,
    )
    command = manifest["command"]
    assert command[command.index("--cpu-offload-gb") + 1] == "0.0"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.93"
    assert not (runtime.root / "runs/teacher-vllm-manifest.json").exists()


@pytest.mark.parametrize("print_config", [True, False])
@pytest.mark.parametrize("fault", [
    "missing_manifest", "wrong_id", "wrong_recorded_hash", "restored", "wrong_version",
    "changed_module", "missing_module", "malformed_manifest", "nondict_manifest",
])
def test_unverified_patch_fails_before_print_or_launch(runtime, capsys, fault, print_config):
    if fault == "missing_manifest":
        runtime.patch.unlink()
    elif fault == "changed_module":
        runtime.module.write_bytes(b"# A different source file.\n")
    elif fault == "missing_module":
        runtime.module.unlink()
    elif fault == "wrong_version":
        runtime.versions["vllm"] = "0.29.0"
    elif fault == "malformed_manifest":
        runtime.patch.write_text("{malformed")
    elif fault == "nondict_manifest":
        runtime.patch.write_text("[]")
    else:
        key, value = {
            "wrong_id": ("patch_id", "unreviewed-patch"),
            "wrong_recorded_hash": ("current_sha256", "a" * 64),
            "restored": ("status", "restored"),
        }[fault]
        runtime.recorded[key] = value
        runtime.patch.write_text(json.dumps(runtime.recorded))
    result = runtime.execute(print_config=print_config)
    assert isinstance(result, str)
    assert "Marlin patch" in result and "patch_vllm_marlin_memory.py" in result
    assert capsys.readouterr().out == ""
    assert not (runtime.root / "runs/teacher-vllm-manifest.json").exists()


def test_explicit_cpu_offload_remains_visible_and_does_not_require_patch(
    runtime, monkeypatch, capsys,
):
    runtime.patch.unlink()
    for key, value in dict(OPD_CPU_OFFLOAD_GB="6", OPD_GPU_MEMORY_UTILIZATION="0.90",
                           OPD_IMAGE_LIMIT="4", OPD_MAX_MODEL_LEN="10240").items():
        monkeypatch.setenv(key, value)
    assert runtime.execute() == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["settings"]["cpu_offload_gb"] == 6
    assert manifest["settings"]["gpu_memory_utilization"] == .90
    assert manifest["settings"]["limit_mm_per_prompt"] == {"image": 4, "video": 0}
    assert manifest["settings"]["max_model_len"] == 10240
    assert manifest["launch_profile"] == "explicit_cpu_offload"
    assert manifest["marlin_patch_verification"] == dict(
        required=False, status="absent_explicit_cpu_offload",
    )


def test_explicit_offload_cannot_hide_a_tampered_installed_patch(runtime, monkeypatch):
    monkeypatch.setenv("OPD_CPU_OFFLOAD_GB", "6")
    runtime.module.write_bytes(b"# altered module\n")
    assert "Installed Marlin source hash" in runtime.execute()


@pytest.mark.parametrize("name,value", [
    ("OPD_IMAGE_LIMIT", "3"), ("OPD_IMAGE_LIMIT", "04"), ("OPD_IMAGE_LIMIT", ""),
    ("OPD_CPU_OFFLOAD_GB", "nan"), ("OPD_CPU_OFFLOAD_GB", "inf"),
    ("OPD_CPU_OFFLOAD_GB", "-1"), ("OPD_GPU_MEMORY_UTILIZATION", "nan"),
    ("OPD_GPU_MEMORY_UTILIZATION", "0"), ("OPD_GPU_MEMORY_UTILIZATION", "1.01"),
])
def test_invalid_settings_fail_before_launch(runtime, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert name in runtime.execute()
