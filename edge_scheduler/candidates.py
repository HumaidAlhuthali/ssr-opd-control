"""Generate a small discrete set of valid training-job candidates (spec Sec. 4, 5)."""
from __future__ import annotations

from .experiences import ExperienceIndex
from .types import CandidateTrainingJob


class CandidateGenerator:
    def __init__(self, clusters: list[str], strategies: list[str], batch_sizes: list[int],
                 steps: list[int], component: str, objective: str, max_candidates: int) -> None:
        self.clusters = list(clusters)
        self.strategies = list(strategies)
        self.batch_sizes = sorted(set(batch_sizes))
        self.steps = sorted(set(steps))
        self.component = component
        self.objective = objective
        self.max_candidates = max_candidates

    def sources(self, strategies: list[str] | None = None) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for s in (self.strategies if strategies is None else strategies):
            if s == "focus_cluster":
                out.extend((s, c) for c in self.clusters)
            else:
                out.append((s, "all"))
        return out

    def generate(self, index: ExperienceIndex, shadow_version: int,
                 strategies: list[str] | None = None) -> list[CandidateTrainingJob]:
        """Candidates carry placeholder ids (`cand-i`); the planner assigns a real id on selection.
        Pruned when the replay group cannot fill the batch. Capped round-robin across sources so
        truncation never removes a whole strategy."""
        per_source: list[list[CandidateTrainingJob]] = []
        for strategy, cluster in self.sources(strategies):
            group = []
            for b in self.batch_sizes:
                if not index.can_sample(strategy, b, None if cluster == "all" else cluster):
                    continue
                for k in self.steps:
                    group.append(CandidateTrainingJob(
                        job_id="cand", source_cluster=cluster, replay_strategy=strategy, batch_size=b,
                        requested_steps=k, component=self.component, planned_policy_version=shadow_version,
                        objective=self.objective))
            if group:
                per_source.append(group)
        out: list[CandidateTrainingJob] = []
        depth = 0
        while len(out) < self.max_candidates and any(depth < len(g) for g in per_source):
            for g in per_source:
                if depth < len(g) and len(out) < self.max_candidates:
                    out.append(g[depth])
            depth += 1
        return [CandidateTrainingJob(f"cand-{i}", *_fields(j)) for i, j in enumerate(out)]


def _fields(j: CandidateTrainingJob) -> tuple:
    return (j.source_cluster, j.replay_strategy, j.batch_size, j.requested_steps, j.component,
            j.planned_policy_version, j.objective)
