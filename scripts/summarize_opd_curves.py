#!/usr/bin/env python3
"""Summarize a frozen paired validation split; no training, tuning or teacher calls."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from simple_vlm_experiment import save

from ssr_opd.handoff import HandoffConfig, HandoffController, ValidationResult


def wilson(successes, n, z=1.959963984540054):
    p, z2 = successes/n, z*z
    center = (p+z2/(2*n))/(1+z2/n)
    radius = z*math.sqrt(p*(1-p)/n+z2/(4*n*n))/(1+z2/n)
    return [max(0., center-radius), min(1., center+radius)]


def mcnemar(candidate, reference):
    if set(candidate) != set(reference):
        raise ValueError("Paired comparisons require identical starts")
    gained = sum(candidate[k] and not reference[k] for k in candidate)
    lost = sum(reference[k] and not candidate[k] for k in candidate)
    discordant = gained+lost
    p = sum(math.comb(discordant, i) for i in range(gained, discordant+1))/2**discordant
    return dict(gained=gained, lost=lost, discordant=discordant,
                exact_one_sided_p=p, alternative="candidate success > reference success")


def holm(pvalues, planned_family=32):
    if len(pvalues) > planned_family:
        raise ValueError("More comparisons than the prespecified family")
    result, maximum = [None]*len(pvalues), 0.
    for rank, index in enumerate(sorted(range(len(pvalues)), key=lambda i:pvalues[i])):
        maximum = min(1., max(maximum, (planned_family-rank)*pvalues[index]))
        result[index] = maximum
    return result


def summarize(plan):
    task_id, validation_starts = plan["task_id"], plan["validation_starts"]
    if len(validation_starts) != 20 or len(set(validation_starts)) != 20:
        raise ValueError("Exactly 20 distinct prespecified held-out starts required")
    groups = {}
    for source in plan["evaluations"]:
        for episode in json.loads(Path(source["path"]).read_text()):
            arm = episode["arm"]["name"]
            meta = source["arms"][arm]
            key = (source["model"], meta["branch"], meta["objective"], meta["budget"])
            groups.setdefault(key, dict(meta=meta, episodes=[]))["episodes"].append(episode)
    rows, maps, promotions = [], {}, []
    for key, group in groups.items():
        episodes = group["episodes"]
        starts = [e["case"]["trial_id"] for e in episodes]
        if sorted(starts) != sorted(validation_starts) or any(
                e["case"]["task_id"] != task_id or e["teacher_calls"] != 0 or not e["complete"]
                or e["encoder_device"] != "cuda" for e in episodes):
            raise ValueError("Each curve point needs all 20 complete unassisted CUDA VAL cases")
        outcomes = {e["case"]["trial_id"]:e["success"] for e in episodes}
        maps[key] = outcomes
        successes = sum(outcomes.values())
        closes = [e["stage_metrics"]["first_close"] for e in episodes
                  if e["stage_metrics"]["first_close"] is not None]
        stage = dict(sustained_lift_count=sum(
            e["stage_metrics"]["sustained_lift_achieved"] for e in episodes),
            first_close_observed=len(closes),
            first_close_mean_xy_gap_cm=(sum(c["before_xy_gap_cm"] for c in closes)/len(closes)
                                        if closes else None),
            first_close_mean_abs_z_gap_cm=(sum(c["before_abs_z_gap_cm"] for c in closes)/len(closes)
                                           if closes else None))
        rows.append(dict(model=key[0], branch=key[1], objective=key[2], budget=key[3],
            unique_teacher_states=group["meta"]["states"], successes=successes, count=20,
            wilson95=wilson(successes, 20), outcomes=outcomes, stage_metrics=stage,
            checkpoint=episodes[0]["arm"]["checkpoint"]))
        controller = HandoffController(HandoffConfig(), teacher_success=1.0)
        controller.observe_validation_result(ValidationResult(policy_version=1,
            batch_id="/".join(map(str, key)),
            episode_ids=tuple(f"object{task_id}-start{i}" for i in starts),
            successes=successes, student_only=True, teacher_steps=0, hold_steps=0))
        promotions.append(dict(model=key[0], branch=key[1], objective=key[2], budget=key[3],
            phase=controller.phase.value, events=controller.events,
            teacher_reference="Conservative assumed 1.0; no held-out teacher evaluation performed",
            best_possible_wilson_lower_at_n20=wilson(20, 20)[0],
            limitation=("One batch per immutable checkpoint cannot establish Primary. With the "
                        "assumed 1.0 teacher reference, the Primary lower-bound threshold 0.85 "
                        "also exceeds the best possible 20/20 Wilson lower bound (~0.839). "
                        "Startup-to-Trial uses its separate 0.60 lower-bound threshold.")))
    comparisons = []
    for row in rows:
        if row["budget"] == "warm":
            continue
        key = (row["model"], row["branch"], row["objective"], row["budget"])
        references = {"warmstart":(row["model"], "off-policy", row["objective"], "warm")}
        if row["branch"] != "off-policy":
            references["matched_off_policy"] = (
                row["model"], "off-policy", row["objective"], row["budget"])
        row["comparisons"] = {}
        for name, reference in references.items():
            if reference not in maps:
                raise ValueError("Missing paired reference")
            reference_row = next(r for r in rows if (
                r["model"], r["branch"], r["objective"], r["budget"]) == reference)
            comparison = mcnemar(maps[key], maps[reference])
            comparison["equal_label_budget"] = (
                row["unique_teacher_states"] == reference_row["unique_teacher_states"])
            row["comparisons"][name] = comparison
            comparisons.append(comparison)
    for item, adjusted in zip(comparisons, holm([
            c["exact_one_sided_p"] for c in comparisons]), strict=True):
        item["holm_p_planned_family32"] = adjusted
    return dict(rows=rows, promotions=promotions, task_id=task_id,
        validation_starts=validation_starts, tuning_split="TRAIN2–9 only",
        statistical_unit="Paired initial states; one training seed, not independent training runs",
        multiple_comparisons="Holm correction with conservative prespecified family size 32",
        larger_model_corrections="Same 500M-collected states re-encoded; not 2.2B own-policy",
        teacher_queries_during_evaluation=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    save(args.output, summarize(json.loads(Path(args.plan).read_text())))
