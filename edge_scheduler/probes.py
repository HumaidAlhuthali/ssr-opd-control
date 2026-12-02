"""Paired before/after diagnostic probe snapshots and attribution validity (spec 6.1).

Probe evaluation is real GPU work: each per-cluster probe is its own gated, budgeted GpuOp.
A "before" snapshot may be reused only if it was taken on exactly the same shadow (lineage, version).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ProbeSnapshot:
    lineage: int
    version: int
    losses: dict[str, float] = field(default_factory=dict)
    taken_ns: int = 0
    gpu_ms: float = 0.0

    def complete(self, clusters: list[str]) -> bool:
        return all(c in self.losses for c in clusters)


class ProbeManager:
    def __init__(self, clusters: list[str], probe_sizes: dict[str, int], min_per_cluster: int) -> None:
        self.clusters = list(clusters)
        self.probe_sizes = dict(probe_sizes)
        self.reliable = {c: probe_sizes.get(c, 0) >= min_per_cluster for c in clusters}
        self.scale: dict[str, float] = {}
        self.latest: ProbeSnapshot | None = None
        self.active_reference: ProbeSnapshot | None = None

    def set_initial(self, snap: ProbeSnapshot) -> None:
        """Initial frozen-student probe: fixes the normalization scales s_c."""
        if not snap.complete(self.clusters):
            raise ValueError("initial probe snapshot must cover every cluster")
        self.scale = {c: max(abs(v), 1e-6) for c, v in snap.losses.items()}
        self.latest = snap
        self.active_reference = snap

    def valid_before(self, lineage: int, version: int, allow_stale: bool = False) -> ProbeSnapshot | None:
        s = self.latest
        if s is None or not s.complete(self.clusters):
            return None
        if s.lineage == lineage and s.version == version:
            return s
        return s if allow_stale else None

    def total_probe_samples(self) -> int:
        return sum(self.probe_sizes.values())

    def normalized_deltas(self, before: ProbeSnapshot, after: ProbeSnapshot) -> dict[str, float]:
        """delta_c = (L_before - L_after)/s_c over reliable clusters; positive = improvement."""
        out = {}
        for c in self.clusters:
            if not self.reliable[c] or c not in before.losses or c not in after.losses:
                continue
            d = (before.losses[c] - after.losses[c]) / self.scale[c]
            if math.isfinite(d):
                out[c] = d
        return out

    def normalized_losses(self, snap: ProbeSnapshot | None) -> dict[str, float] | None:
        if snap is None or not self.scale:
            return None
        return {c: snap.losses[c] / self.scale[c] for c in self.clusters if c in snap.losses}
