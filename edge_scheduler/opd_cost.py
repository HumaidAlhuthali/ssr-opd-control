"""Static PROXY cost model for continual OPD training/inference on the edge GPU.

Stands in for real measurements until `cli profile` (scripts/profile_device.py) is run on the
target GPU. It encodes the *structure* of the costs, which is what the scheduler needs:

  objective    remote teacher must ...                         local GPU per atomic step
  ----------   ---------------------------------------------   -------------------------------------
  dagger_mse   generate 1 action chunk           (slow label)   head fwd+bwd on B samples        (1x)
  forward_kl   generate K action samples         (slowest)      log-prob of B*K teacher samples  (1+c(K-1))x
    (logits)   score student tokens, export dist (fast label)   full-distribution KL             (~1.2x)
  reverse_kl   score the student's own tokens    (fast label)   recompute log-probs + per-token
               (prefill only, needs logprob access)             reverse-KL advantage            (~1.25x)
                                                                 (+ optional extra student samples)

Reverse KL is an on-policy estimator, so its samples lose value faster as the student changes
(see `staleness_tau_promotions`, used only by the mock simulator).

All numbers are PLACEHOLDERS for a ~1B-parameter student with a frozen encoder + trainable action
head on an RTX 5090; `device_scale` multipliers for other devices are rough guesses, not benchmarks.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .config import CostModelConfig
from .types import OpKind, ProfileKey

MB = 1024 * 1024


class OPDCostModel:
    def __init__(self, cfg: CostModelConfig) -> None:
        self.cfg = cfg
        self.scale = cfg.device_scale[cfg.device]

    # ----------------------------------------------------------- structure
    def objective_factor(self, objective: str) -> float:
        c = self.cfg
        if objective == "dagger_mse":
            return c.dagger_factor
        if objective == "forward_kl":
            if c.forward_kl_mode == "logits":
                return c.forward_kl_logits_factor
            return 1.0 + c.forward_kl_per_extra_sample * (c.forward_kl_teacher_samples - 1)
        if objective == "reverse_kl":
            return c.reverse_kl_factor
        raise ValueError(f"unknown objective {objective!r}")

    def train_step_nominal_ms(self, batch_size: int, objective: str) -> float:
        c = self.cfg
        per_sample = c.train_per_sample_ms * self.objective_factor(objective)
        if not c.feature_cache:
            per_sample += c.encoder_per_sample_ms
        if objective == "reverse_kl":
            per_sample += c.reverse_kl_extra_student_samples * c.student_decode_ms_per_sample
        return self.scale * (c.train_fixed_ms + batch_size * per_sample)

    def nominal_ms(self, key: ProfileKey) -> float:
        c = self.cfg
        if key.kind == OpKind.INFERENCE.value:
            return self.scale * c.inference_p50_ms
        if key.kind == OpKind.TRAIN_STEP.value:
            return self.train_step_nominal_ms(key.batch_size, key.objective)
        if key.kind == OpKind.PROBE.value:
            return self.scale * (c.probe_fixed_ms + key.batch_size * c.probe_per_sample_ms)
        if key.kind == OpKind.PROMOTION.value:
            return self.scale * c.promotion_ms
        raise ValueError(f"unknown op kind {key.kind!r}")

    def sample_ms(self, key: ProfileKey, rng: random.Random) -> float:
        c = self.cfg
        if key.kind == OpKind.INFERENCE.value:
            sigma, p_tail, tail = c.inference_sigma, c.inference_tail_prob, c.inference_tail_mult
        else:
            sigma, p_tail, tail = c.train_sigma, c.train_tail_prob, c.train_tail_mult
        d = self.nominal_ms(key) * math.exp(sigma * rng.gauss(0.0, 1.0))
        if rng.random() < p_tail:
            d *= tail
        return d

    # ----------------------------------------------------------- memory
    def gpu_total_bytes(self) -> int:
        return int(self.cfg.device_memory_mb.get(self.cfg.device, 0) * MB)

    def resident_bytes(self) -> int:
        return int(self.cfg.resident_model_mb * MB)

    def memory_bytes(self, key: ProfileKey) -> int | None:
        if key.kind == OpKind.TRAIN_STEP.value:
            k = self.objective_factor(key.objective)
            return int(key.batch_size * self.cfg.train_activation_mb_per_sample * k * MB)
        if key.kind == OpKind.PROBE.value:
            return int(key.batch_size * 2 * MB)
        return int(64 * MB)

    # ----------------------------------------------------------- remote teacher (separate ledger)
    def teacher_latency_nominal_ms(self, objective: str) -> float:
        c = self.cfg
        if objective == "reverse_kl" or (objective == "forward_kl" and c.forward_kl_mode == "logits"):
            work = c.teacher_score_ms
        elif objective == "forward_kl":
            work = c.teacher_generate_ms * (1 + c.teacher_extra_sample_factor * (c.forward_kl_teacher_samples - 1))
        else:
            work = c.teacher_generate_ms
        return c.teacher_rtt_ms + work

    def sample_teacher_latency_ms(self, objective: str, rng: random.Random) -> float:
        return self.teacher_latency_nominal_ms(objective) * math.exp(self.cfg.teacher_sigma * rng.gauss(0.0, 1.0))

    def teacher_label_payload(self, objective: str) -> str:
        c = self.cfg
        if objective == "dagger_mse":
            return "1 teacher action chunk"
        if objective == "forward_kl":
            return ("teacher per-token distributions on student prefix" if c.forward_kl_mode == "logits"
                    else f"{c.forward_kl_teacher_samples} sampled teacher action chunks")
        return "teacher log-probs of student's executed tokens"

    # ----------------------------------------------------------- report
    def table(self, batch_sizes: list[int]) -> list[dict]:
        rows = []
        for obj in ("dagger_mse", "forward_kl", "reverse_kl"):
            for b in batch_sizes:
                key = ProfileKey(OpKind.TRAIN_STEP.value, "action_head", obj, b)
                rows.append({
                    "objective": obj, "batch_size": b,
                    "train_step_p50_ms": round(self.nominal_ms(key), 2),
                    "train_step_mem_mb": round((self.memory_bytes(key) or 0) / MB, 1),
                    "teacher_label_latency_ms": round(self.teacher_latency_nominal_ms(obj), 1),
                    "teacher_payload": self.teacher_label_payload(obj),
                })
        return rows


class EmpiricalCostModel(OPDCostModel):
    """Resamples durations measured by `cli profile`; falls back to the proxy for missing keys."""

    def __init__(self, cfg: CostModelConfig, profile_path: str | Path) -> None:
        super().__init__(cfg)
        data = json.loads(Path(profile_path).read_text())
        self.meta = data.get("meta", {})
        self.samples: dict[ProfileKey, list[float]] = {}
        self.peak_mem: dict[ProfileKey, int] = {}
        for op in data.get("ops", []):
            key = ProfileKey(op["kind"], op.get("component", "-"), op.get("objective", "-"),
                             int(op.get("batch_size", 0)))
            self.samples[key] = [float(x) for x in op["samples_ms"]]
            if op.get("peak_mem_bytes") is not None:
                self.peak_mem[key] = int(op["peak_mem_bytes"])
        self.missing: set[str] = set()

    def nominal_ms(self, key: ProfileKey) -> float:
        xs = self.samples.get(key)
        if xs:
            return sorted(xs)[len(xs) // 2]
        self.missing.add(key.as_str())
        return super().nominal_ms(key)

    def sample_ms(self, key: ProfileKey, rng: random.Random) -> float:
        xs = self.samples.get(key)
        if xs:
            return rng.choice(xs)
        self.missing.add(key.as_str())
        return super().sample_ms(key, rng)

    def memory_bytes(self, key: ProfileKey) -> int | None:
        return self.peak_mem.get(key, super().memory_bytes(key))


def build_cost_model(cfg: CostModelConfig, profile_path: str | None) -> OPDCostModel:
    if cfg.source == "profile":
        if not profile_path:
            raise ValueError("cost_model.source=profile requires profile_path")
        return EmpiricalCostModel(cfg, profile_path)
    return OPDCostModel(cfg)


# ---------------------------------------------------------------------------------------------
# Arithmetic latency ESTIMATES for a Qwen-VL-class student that emits PEAR-style JSON action
# tokens autoregressively. Not measurements: FLOPs / achieved-throughput and bytes / bandwidth.
# Replace with `cli profile` numbers on the real GPU.
DEVICE_SPECS = {   # achieved bf16 TFLOPS at small batch (well under peak), memory bandwidth (B/s)
    "rtx4090": {"tflops": 35.0, "bw": 1.008e12, "mem_mb": 24_576},
    "rtx5090": {"tflops": 45.0, "bw": 1.79e12, "mem_mb": 32_768},
    "jetson_agx_thor": {"tflops": 8.0, "bw": 2.73e11, "mem_mb": 128_000},
}
STUDENT_SIZES = {  # (LLM params, vision-encoder params): Qwen-VL-class students
    "0.9b": (0.5e9, 0.4e9),
    "2b": (1.7e9, 0.4e9),
    "4b": (3.6e9, 0.4e9),
}


def estimate_student_costs(size: str = "2b", device: str = "rtx4090", adapters: str = "top_quarter_cached",
                           vision_patches: int = 648, context_tokens: int = 250, action_tokens: int = 30,
                           launch_ms_per_token: float = 0.3) -> dict:
    """Per-op latency estimates (ms).

    inference: 2 camera images (256x256 -> 648 ViT patches), ~250 context tokens prefilled, ~30
      JSON number tokens decoded one by one (memory-bound: all LLM weights read per token).
    training, adapters="top_quarter_cached": adapters only in the top quarter of LLM layers, applied
      at action-token positions; the context's KV for those layers is cached from inference, so a
      training "prefix" (one action sequence) costs a fwd+bwd over ~30 tokens through 1/4 of the LLM.
    training, adapters="full_depth_nocache": adapters in every layer and no cache, so every sample
      re-runs the vision encoder and the context prefill, and backprops through all layers.
    """
    llm, vit = STUDENT_SIZES[size]
    d = DEVICE_SPECS[device]
    fl = d["tflops"] * 1e12
    vit_ms = 2 * vit * vision_patches / fl * 1e3
    prefill_ms = 2 * llm * context_tokens / fl * 1e3
    decode_ms = action_tokens * (2 * llm / d["bw"] * 1e3 + launch_ms_per_token)
    out = {"size": size, "device": device, "adapters": adapters,
           "inference_ms": vit_ms + prefill_ms + decode_ms + 3.0,
           "step_fixed_ms": 6.0}
    if adapters == "top_quarter_cached":
        out["train_prefix_ms"] = 6 * (llm / 4) * action_tokens / fl * 1e3
        out["fwd_prefix_ms"] = 2 * (llm / 4) * action_tokens / fl * 1e3
        out["train_sample_context_ms"] = 0.0
    elif adapters == "full_depth_nocache":
        out["train_prefix_ms"] = 6 * llm * action_tokens / fl * 1e3
        out["fwd_prefix_ms"] = 2 * llm * action_tokens / fl * 1e3
        out["train_sample_context_ms"] = vit_ms + 3 * prefill_ms   # re-encode + backprop through context
    else:
        raise ValueError(adapters)
    out["weights_mb"] = 2 * (llm + vit) / 2**20
    return out
