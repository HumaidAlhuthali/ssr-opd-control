"""Load the quantized teacher and format one transition for inference."""

import os
from pathlib import Path

import torch


def load_teacher():
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    teacher_path = os.getenv("TINYML_TEACHER", "/teacher")
    teacher = AutoModelForImageTextToText.from_pretrained(
        teacher_path,
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    processors = AutoProcessor.from_pretrained(teacher_path)
    return teacher, processors


def prompt(processors, ctx, device="cuda"):
    from ssr_opd.transition_history import transition_messages

    root = Path(os.getenv("TINYML_INPUT", "/data"))
    system = (
        (root / "system_prompt.md")
        .read_text()
        .replace(
            "{environment}",
            "## ENVIRONMENT\n\n" + (root / "environment_prompt.md").read_text().strip() + "\n\n",
        )
        .replace("{instruction}", ctx["instruction"])
    )
    messages = transition_messages(
        ctx,
        system,
        "\n\nThe current camera frames follow. "
        "End your response with one json block containing the next action.",
        allow_unbounded_actions=True,
    )
    for msg in messages:
        if isinstance(msg["content"], list):
            for item in msg["content"]:
                if item["type"] == "image_url":
                    item["type"] = "image"
                    item["image"] = item.pop("image_url")["url"]
    inputs = processors.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(device)
    return inputs
