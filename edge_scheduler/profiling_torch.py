"""Profile surrogate OPD operations on the local GPU (spec 10.1, 10.2). Imported only by `cli profile`.

The surrogate is a frozen "encoder" + a trainable causal-transformer action head that reads action
tokens teacher-forced (autoregressive VLA style), sized by CLI flags to approximate the real student.
Measured per op, after warmup:
  inference (batch 1, obs -> action tokens), one optimizer step per (objective, batch), per-cluster
  probe forward, head swap (promotion). Timing = host monotonic time around the op INCLUDING H2D
  transfer and device synchronization (what the deadline gate needs); CUDA-event device time is
  recorded separately. These are surrogate numbers: re-profile with the real student when available.

Objectives (local GPU work only; the remote teacher is never timed here):
  dagger_mse  CE on 1 teacher action chunk
  forward_kl  samples: -log p_theta of K teacher sample chunks (B*K teacher-forced rows)
              logits : sum_v p_T log(p_T/p_theta) per token on the student's prefix (B rows)
  reverse_kl  policy-gradient with per-token advantage (log p_T - log p_theta), stop-grad (B rows)
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path


def _sync(torch, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _gpu_meta(torch, device: str) -> dict:
    meta: dict = {"device_type": device, "torch": torch.__version__, "python": platform.python_version(),
                  "platform": platform.platform()}
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        meta.update(gpu_name=p.name, total_memory_bytes=p.total_memory, capability=f"{p.major}.{p.minor}",
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,power.limit,clocks.sm,temperature.gpu,"
                                "pstate", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
            meta["nvidia_smi"] = q.stdout.strip()
        except Exception:  # noqa: BLE001
            meta["nvidia_smi"] = None
    return meta


def build_surrogate(torch, args, device: str):
    nn = torch.nn
    H, V, T, F = args.hidden, args.vocab, args.chunk_tokens, args.feature_tokens

    def block(n):
        layer = nn.TransformerEncoderLayer(H, nhead=max(1, H // 64), dim_feedforward=4 * H, batch_first=True,
                                           norm_first=True)
        return nn.TransformerEncoder(layer, n)

    class Encoder(nn.Module):  # frozen vision-language encoder stand-in
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(H, H)
            self.body = block(args.encoder_layers)

        def forward(self, obs):
            return self.body(self.inp(obs))

    class ActionHead(nn.Module):  # trainable, causal over action tokens, conditioned on features
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(V + 1, H)   # V = BOS
            self.pos = nn.Parameter(torch.zeros(1, F + T, H))
            self.body = block(args.layers)
            self.out = nn.Linear(H, V)
            mask = torch.full((F + T, F + T), float("-inf")).triu(1)
            mask[:, :F] = 0.0
            self.register_buffer("mask", mask)

        def forward(self, feats, tokens):
            bos = torch.full_like(tokens[:, :1], V)
            x = torch.cat([feats, self.tok(torch.cat([bos, tokens[:, :-1]], 1))], 1) + self.pos
            return self.out(self.body(x, mask=self.mask)[:, F:])

    enc, head, active = Encoder().to(device), ActionHead().to(device), ActionHead().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    active.load_state_dict(head.state_dict())
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    return enc.eval(), head, active.eval(), opt


def run_profile(cfg, args) -> int:
    try:
        import torch
    except ImportError:
        print("torch is not installed; `uv pip install torch` (cu128 wheels for RTX 5090)")
        return 2
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    target_valid = device == "cuda"
    if not target_valid and not args.allow_cpu:
        print(f"No CUDA device (found {device}). Refusing to produce target-device numbers. "
              f"Use --allow-cpu for a dry run (marked target_device_valid=false).")
        return 2
    torch.manual_seed(cfg.logging.deterministic_seed)
    enc, head, active, opt = build_surrogate(torch, args, device)
    H, V, T, F = args.hidden, args.vocab, args.chunk_tokens, args.feature_tokens
    K = cfg.cost_model.forward_kl_teacher_samples
    st = cfg.student_training
    pin = device == "cuda"
    comp = st.component
    batch_sizes = sorted(set(st.candidate_batch_sizes) | {cfg.value_planner.baseline_batch_size})
    probe_n = cfg.mock.probe_size_per_cluster

    def host(*shape, dtype=torch.float32, high=None):
        t = torch.randint(0, high, shape) if high is not None else torch.randn(*shape, dtype=dtype)
        return t.pin_memory() if pin else t

    def to_dev(t):
        return t.to(device, non_blocking=pin)

    def train_step(objective: str, B: int, feats_h, toks_h, extra_h):
        feats = to_dev(feats_h)
        if not cfg.cost_model.feature_cache:
            with torch.no_grad():
                feats = enc(feats)
        toks = to_dev(toks_h)
        logsm = torch.nn.functional.log_softmax
        if objective == "forward_kl" and cfg.cost_model.forward_kl_mode == "samples":
            f = feats.repeat_interleave(K, 0)
            logits = head(f, toks)                                    # toks: (B*K, T) teacher samples
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), toks.reshape(-1))
        elif objective == "forward_kl":
            logp = logsm(head(feats, toks), -1)
            p_t = torch.softmax(to_dev(extra_h), -1)                  # teacher logits on student prefix
            loss = (p_t * (torch.log(p_t + 1e-9) - logp)).sum(-1).mean()
        elif objective == "reverse_kl":
            logp = logsm(head(feats, toks), -1).gather(-1, toks.unsqueeze(-1)).squeeze(-1)
            adv = (to_dev(extra_h) - logp).detach()                   # teacher logprob - student logprob
            loss = -(adv * logp).mean()
        else:
            logits = head(feats, toks)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), toks.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), st.gradient_clip_norm)
        opt.step()
        return loss

    def timed(fn, n_warm, n):
        host_ms, dev_ms, peak = [], [], 0
        for i in range(n_warm + n):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            _sync(torch, device)
            t0 = time.monotonic_ns()
            if device == "cuda":
                e0.record()
            fn()
            if device == "cuda":
                e1.record()
            _sync(torch, device)
            t1 = time.monotonic_ns()
            if i >= n_warm:
                host_ms.append((t1 - t0) / 1e6)
                if device == "cuda":
                    dev_ms.append(e0.elapsed_time(e1))
                    peak = max(peak, torch.cuda.max_memory_allocated())
        return host_ms, dev_ms, peak or None

    ops = []

    def record(kind, objective, b, fn):
        h, d, peak = timed(fn, args.warmup, args.samples)
        srt = sorted(h)
        ops.append({"kind": kind, "component": comp if kind != "inference" else "full", "objective": objective,
                    "batch_size": b, "samples_ms": [round(x, 4) for x in h],
                    "device_ms": [round(x, 4) for x in d] or None, "peak_mem_bytes": peak,
                    "p50": srt[len(srt) // 2], "p99": srt[min(len(srt) - 1, int(0.99 * len(srt)))], "max": srt[-1]})
        print(f"  {kind:<10} {objective:<11} b={b:<3} p50={ops[-1]['p50']:.2f}ms p99={ops[-1]['p99']:.2f}ms "
              f"max={ops[-1]['max']:.2f}ms peak_mem={peak}")

    obs_h = host(1, F, H)

    @torch.no_grad()
    def infer():
        f = enc(to_dev(obs_h))
        toks = torch.zeros(1, T, dtype=torch.long, device=device)
        return active(f, toks).argmax(-1)  # parallel decode stand-in (one forward)

    print(f"profiling on {device} (target_device_valid={target_valid}); warmup={args.warmup} samples={args.samples}")
    record("inference", "-", 1, infer)
    for obj in ("dagger_mse", "forward_kl", "reverse_kl"):
        for B in batch_sizes:
            rows = B * K if (obj == "forward_kl" and cfg.cost_model.forward_kl_mode == "samples") else B
            fh, th = host(B, F, H), host(rows, T, high=V)
            logits_mode = obj == "forward_kl" and cfg.cost_model.forward_kl_mode == "logits"
            eh = host(B, T, V) if logits_mode else (host(B, T) if obj == "reverse_kl" else None)
            record("train_step", obj, B, lambda o=obj, b=B, f=fh, t=th, e=eh: train_step(o, b, f, t, e))

    pf, pt = host(probe_n, F, H), host(probe_n, T, high=V)

    @torch.no_grad()
    def probe():
        logits = head(to_dev(pf), to_dev(pt))
        return torch.nn.functional.cross_entropy(logits.reshape(-1, V), to_dev(pt).reshape(-1)).item()

    record("probe", "-", probe_n, probe)

    @torch.no_grad()
    def promote():
        for a, s in zip(active.parameters(), head.parameters()):
            a.copy_(s)

    record("promotion", "-", 0, promote)

    n_head = sum(p.numel() for p in head.parameters())
    n_enc = sum(p.numel() for p in enc.parameters())
    meta = _gpu_meta(torch, device)
    meta.update(target_device_valid=target_valid, n_warmup=args.warmup, n_samples=args.samples,
                surrogate={"hidden": H, "layers": args.layers, "encoder_layers": args.encoder_layers,
                           "feature_tokens": F, "chunk_tokens": T, "vocab": V, "head_params": n_head,
                           "encoder_params": n_enc, "forward_kl_mode": cfg.cost_model.forward_kl_mode,
                           "forward_kl_teacher_samples": K, "feature_cache": cfg.cost_model.feature_cache},
                timing="host monotonic around op incl. H2D + synchronize; device_ms from CUDA events",
                note="surrogate model; finite-sample empirical bounds are not worst-case guarantees")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "ops": ops}, indent=1))
    print(f"wrote {out} ({len(ops)} ops). target_device_valid={target_valid}")
    return 0
