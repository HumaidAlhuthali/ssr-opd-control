"""Fetch the official, revision-pinned PEAR teacher for local quantized inference."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL = "mit-han-lab/Qwen3.8-27B-PEAR"
REVISION = "65176e435e5fa80a059ebfafaf8215e6ad00a83e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="external/huggingface/hub")
    parser.add_argument("--variant", choices=["bf16", "nvfp4"], default="bf16")
    args = parser.parse_args()
    model, revision, size = MODEL, REVISION, "52 GiB"
    if args.variant == "nvfp4":
        model = "mit-han-lab/Qwen3.8-27B-PEAR-NVFP4"
        revision = "550e58fc944fce57739253a9a880b7615177acc5"
        size = "20 GiB"
    print(f"Downloading {model}@{revision}; weights are about {size}", flush=True)
    path = snapshot_download(
        model,
        revision=revision,
        cache_dir=str(Path(args.cache_dir).resolve()),
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "README.md"],
        max_workers=3,
    )
    print(f"Completed snapshot: {path}", flush=True)


if __name__ == "__main__":
    main()
