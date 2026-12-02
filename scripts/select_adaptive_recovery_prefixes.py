"""Select the first causal handoff trigger in archived failing TRAIN rollouts.

The source student ran on CUDA. Exact replay later frees the same 4090 for PEAR;
this does not benchmark simultaneous local residency or end-to-end handoff delay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from simple_handoff import SimpleAdaptiveHandoff, SimpleHandoffConfig
from simple_opd_train import load_portable_checkpoint
from simple_vlm_experiment import save, teacher_sample_tensor


def select_prefixes(plan):
    head, payload = load_portable_checkpoint(Path(plan["checkpoint"]))
    data = torch.load(payload["training_features"], weights_only=True, map_location="cpu")
    reference = data["features"][payload["training_indices"]]
    selected, episodes = [], []
    for directory in map(Path, plan["trajectories"]):
        summary = json.loads((directory/"summary.json").read_text())
        case = summary["case"]
        if case["task_id"] != 1 or case["trial_id"] not in range(2, 10):
            raise ValueError("Recovery collection is restricted to Object1 TRAIN2–9")
        if summary["arm"]["checkpoint"] != plan["checkpoint"]:
            raise ValueError("Source rollout is not the designated 2.2B parent")
        if summary["encoder_device"] != "cuda" or summary["teacher_calls"] != 0:
            raise ValueError("Source must be an unassisted CUDA rollout")
        if not summary["complete"]:
            raise ValueError("Student baseline did not complete")
        if summary["success"]:
            episodes.append(dict(case=case, selected=False, reason="student_already_succeeded"))
            continue
        gate = SimpleAdaptiveHandoff(head, reference, SimpleHandoffConfig(
            max_teacher_calls_per_episode=40))
        trace, positions, selection = [], [], None
        for index, turn in enumerate(sorted(directory.glob("turn-*"))):
            context = json.loads((turn/"before.json").read_text())
            action = json.loads((turn/"action.json").read_text())
            assert action["owner"] == "student"
            features = torch.load(turn/"features.pt", weights_only=True, map_location="cpu")
            owner, reason, proposal, unc, ood, latency = gate.choose_actor(features, context)
            torch.testing.assert_close(proposal, teacher_sample_tensor([action["raw_macro"]])[0],
                                       atol=1e-6, rtol=1e-5)
            positions.append(torch.tensor([context["state"]["arm"][k] for k in ("x", "y", "z")]))
            stalled = len(positions) >= 4 and all(
                float((positions[-j]-positions[-j-1]).norm()) < .5 for j in (1, 2, 3))
            eligible = index >= 2 and context["native_steps"] <= 140
            trigger = eligible and (owner == "teacher" or stalled)
            trace.append(dict(turn=index, native_steps=context["native_steps"],
                proposed_owner=owner, reason=reason, uncertainty=unc, ood_ratio=ood,
                minimum_two_student_macros_met=index >= 2, stalled=stalled,
                student_latency_ms=action["inference_seconds"]*1000,
                teacher_queries_so_far=0, selected_boundary=trigger))
            if trigger:
                selection = dict(case=case, student_prefix=str(turn), student_macros=index,
                    reason=reason if owner == "teacher" else "three_transition_stall",
                    uncertainty=unc, ood_ratio=ood, source_checkpoint=plan["checkpoint"],
                    source_summary=str(directory/"summary.json"), telemetry=trace)
                selected.append(selection)
                break
            gate.record_step(native_steps_before=context["native_steps"], owner="student",
                reason="minimum_student_prefix" if index < 2 else reason,
                uncertainty=unc, ood_ratio=ood, student_ms=latency, teacher_ms=0,
                executed_gripper_sign=action["raw_macro"]["gripper"]["width"])
        episodes.append(dict(case=case, selected=selection is not None,
                             reason="triggered" if selection else "no_early_trigger", trace=trace))
    return dict(selected=selected, episodes=episodes,
        selection_rule=("First default handoff or 3-transition <0.5cm stall "
                        "after 2 student macros, by native140"),
        scope="Failing TRAIN starts only; teacher continuation states are recovery replay",
        student_device="cuda", teacher_queries=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(args.plan).read_text())
    save(output/"plan.json", plan)
    save(output/"selection.json", select_prefixes(plan))
