"""A real temporary venv verifies the public replay's interpreter identity."""

import hashlib
import importlib.util
import json
import subprocess
import venv
from pathlib import Path
from types import SimpleNamespace

SPEC = importlib.util.spec_from_file_location(
    "public_vlm_demo", Path(__file__).parents[1] / "scripts/run_base_vlm_demo.py")
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_native_worker_keeps_its_virtual_environment(tmp_path):
    environment = tmp_path / "native-environment"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    interpreter = environment / "bin/python"
    package = tmp_path / "package"
    package.mkdir()
    checkpoint = package / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic path test; never loaded as a model")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    description = dict(model_id="unit-model", revision="unit-revision",
                       checkpoint_sha256=sha(checkpoint), source_sha256={"unit": "only"},
                       encoder_assets_sha256={"config.json": "unused synthetic digest"})
    (package / "delivery.json").write_text(json.dumps(description))
    args = SimpleNamespace(package=package, model_path=tmp_path, pear_root=tmp_path,
                           native_python=interpreter)
    base = SimpleNamespace(MODELS={"500m": ("unit-model", "unit-revision")},
                           KIND="unit-plan-only", sha=sha)
    plan = demo.make_plan(args, base)
    completed = subprocess.run(
        [plan["native_python"], "-c", "import sys;print(sys.prefix)"],
        capture_output=True, text=True, check=True, timeout=10)
    assert Path(completed.stdout.strip()) == environment
    assert plan["native_python"] == str(interpreter.absolute())
