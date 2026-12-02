"""Conservative label eligibility checks for forced thinking-budget stops.

This is separate from action parsing: valid JSON and finish_reason=stop can
coexist with exhausted reasoning. A flag is not proof that an action is wrong.
"""
from __future__ import annotations

import re


def reasoning_quality(response, request, count_tokens, margin=50):
    budget = request.get("thinking_token_budget")
    choices = response.get("choices", [])
    reasons, rows = [], []
    if type(budget) is not int or budget <= margin:
        reasons.append("missing_or_invalid_thinking_budget")
    if len(choices) != request.get("n") or not choices:
        reasons.append("wrong_choice_count")
    for choice in choices:
        message = choice.get("message", {})
        aliases = [message[k] for k in ("reasoning", "reasoning_content")
                   if isinstance(message.get(k), str) and message[k].strip()]
        flags = []
        if len(set(aliases)) != 1:
            flags.append("missing_or_conflicting_reasoning")
        # Conservative screen from the parallel audit; punctuation alone is not
        # a proof of completion, and this flag is not a proof of hallucination.
        # A complete numeric action list can legitimately end in a digit.
        # Do not misclassify "Action: x:0, ... yaw:0, gripper:0" as cut prose.
        tail = aliases[0].rstrip().splitlines()[-1] if aliases else ""
        action_list = bool(tail and tail[-1].isdigit()) and all(
            re.search(r"\b"+name+r"\s*:\s*-?\d", tail)
            for name in ("x", "y", "z", "roll", "pitch", "yaw", "gripper"))
        if aliases and aliases[0].rstrip()[-1] not in ".!?)`}\"']" and not action_list:
            flags.append("possible_mid_sentence_cutoff")
        tokens = count_tokens(aliases[0]) if aliases else None
        if (tokens is not None and type(budget) is int and tokens >= budget-margin):
            flags.append("reasoning_near_budget")
        if choice.get("finish_reason") != "stop":
            flags.append("incomplete_completion")
        rows.append(dict(index=choice.get("index"), retokenized_reasoning_tokens=tokens,
                         flags=flags, eligible=not flags))
    usage = response.get("usage", {})
    reported = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if type(reported) is not int or reported < 0:
        reasons.append("missing_reasoning_token_telemetry")
    elif (type(budget) is int and choices and reported >= len(choices)*(budget-margin)):
        reasons.append("aggregate_reasoning_near_budget")
    return dict(eligible=not reasons and all(r["eligible"] for r in rows),
                flags=reasons, choices=rows, thinking_token_budget=budget,
                conservative_margin_tokens=margin, reported_reasoning_tokens=reported,
                interpretation="Eligibility screen, not a correctness or native-success guarantee")
