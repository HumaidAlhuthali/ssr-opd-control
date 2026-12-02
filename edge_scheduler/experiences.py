"""Teacher-labelled replay metadata, partitions, visitation estimates and batch sampling (spec Sec. 5).

Invariants enforced here:
  * train / probe / eval partitions are disjoint; a sample id can only ever live in one partition;
  * a training batch only contains `train` samples whose teacher label is `valid`;
  * delayed teacher labels join their originating sample by `teacher_request_id`.
"""
from __future__ import annotations

import bisect
import math
import random
from collections import Counter, deque

from .types import BatchSelection, SampleMeta

PARTITIONS = ("train", "probe", "eval")


class PartitionError(ValueError):
    pass


class VisitationEstimator:
    """p_t(c) = (n_recent(c) + alpha) / (sum_k n_recent(k) + K*alpha) over a rolling window,
    plus a slow exponentially-decayed long-run share used as the forgetting weight rho(c)."""

    def __init__(self, clusters: list[str], window: int, alpha: float, longrun_halflife_obs: float) -> None:
        self.clusters = list(clusters)
        self.alpha = alpha
        self._win: deque[str] = deque(maxlen=window)
        self._counts = Counter()
        self._decay = 0.5 ** (1.0 / max(longrun_halflife_obs, 1.0))
        self._longrun = {c: 0.0 for c in clusters}
        self.n_observed = 0

    def observe(self, cluster: str) -> None:
        if cluster not in self._longrun:
            raise KeyError(f"unknown cluster {cluster!r}")
        if len(self._win) == self._win.maxlen:
            self._counts[self._win[0]] -= 1
        self._win.append(cluster)
        self._counts[cluster] += 1
        for c in self._longrun:
            self._longrun[c] *= self._decay
        self._longrun[cluster] += 1.0
        self.n_observed += 1

    def distribution(self) -> dict[str, float]:
        k = len(self.clusters)
        denom = len(self._win) + k * self.alpha
        return {c: (self._counts[c] + self.alpha) / denom for c in self.clusters}

    def longrun_distribution(self) -> dict[str, float]:
        tot = sum(self._longrun.values())
        if tot <= 0:
            return {c: 1.0 / len(self.clusters) for c in self.clusters}
        return {c: v / tot for c, v in self._longrun.items()}


def total_variation(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


class ExperienceIndex:
    def __init__(self, clusters: list[str], *, recent_window: int = 256, recent_ratio: float = 0.5,
                 focus_min_replay_fraction: float = 0.25, max_replay_size: int = 50_000,
                 min_batch_fraction: float = 0.5) -> None:
        self.clusters = list(clusters)
        self.recent_window = recent_window
        self.recent_ratio = recent_ratio
        self.focus_min_replay = focus_min_replay_fraction
        self.max_replay_size = max_replay_size
        self.min_batch_fraction = min_batch_fraction
        self._samples: dict[str, SampleMeta] = {}
        self._by_request: dict[str, str] = {}
        self._labeled: list[str] = []                      # valid train samples, label order
        self._labeled_by_cluster: dict[str, list[str]] = {c: [] for c in clusters}
        self._partition_ids: dict[str, set[str]] = {p: set() for p in PARTITIONS}
        self._label_seq = 0
        self.evicted = 0
        self.fallback_events = 0

    # ----------------------------------------------------------------- ingestion
    def add_sample(self, meta: SampleMeta) -> None:
        if meta.partition not in PARTITIONS:
            raise PartitionError(f"unknown partition {meta.partition!r}")
        if meta.sample_id in self._samples:
            raise PartitionError(f"duplicate sample id {meta.sample_id!r} "
                                 f"(existing partition {self._samples[meta.sample_id].partition})")
        if meta.cluster_id not in self._labeled_by_cluster:
            raise KeyError(f"unknown cluster {meta.cluster_id!r}")
        self._samples[meta.sample_id] = meta
        self._partition_ids[meta.partition].add(meta.sample_id)
        if meta.teacher_request_id is not None:
            self._by_request[meta.teacher_request_id] = meta.sample_id
        if meta.partition == "train" and meta.teacher_label_status == "valid":
            self._append_labeled(meta)

    def request_label(self, sample_id: str, request_id: str) -> None:
        meta = self._samples[sample_id]
        meta.teacher_request_id = request_id
        meta.teacher_label_status = "pending"
        self._by_request[request_id] = sample_id

    def attach_label(self, request_id: str, valid: bool, latency_ms: float,
                     error: float | None = None) -> SampleMeta | None:
        """Join a (possibly very late) teacher reply to its originating observation."""
        sid = self._by_request.pop(request_id, None)
        if sid is None or sid not in self._samples:
            return None  # unknown or evicted request: dropped, never invented
        meta = self._samples[sid]
        if meta.teacher_label_status != "pending":
            return None
        meta.teacher_response_latency_ms = latency_ms
        meta.error = error
        if not valid:
            meta.teacher_label_status = "invalid"
            return meta
        meta.teacher_label_status = "valid"
        if meta.partition == "train":
            self._append_labeled(meta)
        return meta

    def _append_labeled(self, meta: SampleMeta) -> None:
        meta.label_seq = self._label_seq
        self._label_seq += 1
        self._labeled.append(meta.sample_id)
        self._labeled_by_cluster[meta.cluster_id].append(meta.sample_id)
        while len(self._labeled) > self.max_replay_size:
            old = self._labeled.pop(0)
            m = self._samples.pop(old)
            self._labeled_by_cluster[m.cluster_id].remove(old)
            self._partition_ids["train"].discard(old)
            self.evicted += 1

    # ----------------------------------------------------------------- queries
    def get(self, sample_id: str) -> SampleMeta | None:
        return self._samples.get(sample_id)

    def partition_ids(self, partition: str) -> set[str]:
        return set(self._partition_ids[partition])

    def n_labeled(self, cluster: str | None = None) -> int:
        if cluster is None or cluster == "all":
            return len(self._labeled)
        return len(self._labeled_by_cluster.get(cluster, ()))

    def n_pending(self) -> int:
        return len(self._by_request)

    def assert_isolation(self) -> None:
        tr, pr, ev = (self._partition_ids[p] for p in PARTITIONS)
        if tr & pr or tr & ev or pr & ev:
            raise PartitionError("train/probe/eval partitions overlap")
        for sid in self._labeled:
            if self._samples[sid].partition != "train":
                raise PartitionError(f"non-train sample {sid} in replay")

    def is_trainable(self, sample_id: str) -> bool:
        m = self._samples.get(sample_id)
        return m is not None and m.partition == "train" and m.teacher_label_status == "valid"

    def recent_ids(self, n: int | None = None) -> list[str]:
        n = self.recent_window if n is None else n
        return self._labeled[-n:]

    def cluster_stats(self) -> dict[str, dict]:
        out = {}
        recent = set(self.recent_ids())
        for c in self.clusters:
            ids = self._labeled_by_cluster[c]
            rec = [self._samples[s] for s in ids if s in recent]
            unc = [m.student_uncertainty for m in rec if m.student_uncertainty is not None]
            err = [m.error for m in rec if m.error is not None]
            out[c] = {"n_labeled": len(ids), "n_recent": len(rec),
                      "mean_uncertainty": sum(unc) / len(unc) if unc else None,
                      "mean_error": sum(err) / len(err) if err else None}
        return out

    def mark_used(self, sample_ids: list[str]) -> None:
        for s in sample_ids:
            m = self._samples.get(s)
            if m is not None:
                m.use_count += 1

    # ----------------------------------------------------------------- sampling
    def can_sample(self, strategy: str, batch_size: int, cluster: str | None = None) -> bool:
        need = max(1, math.ceil(batch_size * self.min_batch_fraction))
        if strategy == "focus_cluster":
            return cluster is not None and self.n_labeled(cluster) >= max(1, need // 2) and self.n_labeled() >= need
        return self.n_labeled() >= need

    def sample_batch(self, strategy: str, batch_size: int, rng: random.Random,
                     cluster: str | None = None) -> BatchSelection | None:
        if not self.can_sample(strategy, batch_size, cluster):
            return None
        chosen: list[str] = []
        taken: set[str] = set()
        fallback = False
        pool_all = self._labeled

        def take(pool: list[str], k: int) -> None:
            if k <= 0 or not pool:
                return
            avail = pool if not taken else [s for s in pool if s not in taken]
            pick = rng.sample(avail, min(k, len(avail)))
            chosen.extend(pick)
            taken.update(pick)

        if strategy == "uniform_replay":
            take(pool_all, batch_size)
        elif strategy == "recent_only":
            take(self.recent_ids(), batch_size)
        elif strategy == "balanced":
            recent = self.recent_ids()
            take(recent, round(batch_size * self.recent_ratio))
            cutoff = self._samples[recent[0]].label_seq if recent else math.inf
            hist = {c: lst[:bisect.bisect_left(lst, cutoff, key=lambda s: self._samples[s].label_seq)]
                    for c, lst in self._labeled_by_cluster.items()}
            quota = {c: 0 for c in self.clusters}
            remaining = batch_size - len(chosen)
            live = [c for c in self.clusters if hist[c]]
            i = 0
            while remaining > 0 and live:  # stratified round-robin over clusters
                c = live[i % len(live)]
                if quota[c] >= len(hist[c]):
                    live.remove(c)
                    continue
                quota[c] += 1
                remaining -= 1
                i += 1
            for c in self.clusters:  # historical ids are disjoint from the recent picks
                take(hist[c], quota[c])
        elif strategy == "focus_cluster":
            if cluster is None:
                raise ValueError("focus_cluster requires a cluster")
            n_other = math.ceil(batch_size * self.focus_min_replay)
            take(self._labeled_by_cluster[cluster], batch_size - n_other)
            if len(chosen) < batch_size - n_other:   # focus group underfilled: explicit fallback
                fallback = True
            others = [s for c in self.clusters if c != cluster for s in self._labeled_by_cluster[c]]
            take(others, batch_size - len(chosen))
        elif strategy == "error_priority":
            cand = [s for s in pool_all if self._samples[s].error is not None]
            cand.sort(key=lambda s: (-(self._samples[s].error or 0.0), self._samples[s].label_seq))
            chosen.extend(cand[:batch_size])
            taken.update(chosen)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")

        if len(chosen) < batch_size:  # explicit, logged fallback fill
            fallback = True
            take(pool_all, batch_size - len(chosen))
        if fallback:
            self.fallback_events += 1
        samples = [self._samples[s] for s in chosen]
        counts = Counter(m.cluster_id for m in samples)
        n = len(samples)
        return BatchSelection(
            sample_ids=chosen, samples=samples, requested_strategy=strategy,
            effective_distribution={c: counts.get(c, 0) / n for c in self.clusters} if n else {},
            fallback_used=fallback, underfilled=n < batch_size)
