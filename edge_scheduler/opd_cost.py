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
