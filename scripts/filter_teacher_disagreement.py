"""Fixed TRAIN-specified screen for two PEAR action draws; no outcome input."""
from __future__ import annotations

import torch


def disagreement_screen(targets, valid, *, threshold_cm=5.0):
    """Return per-state decisions for codec-normalized actions (XYZ / 20 cm).

    Single-draw initialization demonstrations remain valid; a two-draw state is
    retained only if gripper signs agree and XYZ separation is at most 5 cm.
    This screens sample disagreement, not teacher correctness or success.
    """
    if targets.ndim != 3 or targets.shape[1:] != (2, 7):
        raise ValueError("Expected [states, two draws, seven actions]")
    if valid.shape != targets.shape[:2] or not valid[:, 0].all():
        raise ValueError("Every state needs its actual first teacher draw")
    if not torch.isfinite(targets[valid]).all():
        raise ValueError("Nonfinite teacher target")
    results = []
    for action, mask in zip(targets, valid, strict=True):
        paired = bool(mask[1])
        gap = float(((action[0, :3].double()-action[1, :3].double())*20).norm()) if paired else None
        mismatch = bool(action[0, 6].sign() != action[1, 6].sign()) if paired else False
        reasons = []
        if mismatch:
            reasons.append("gripper_sign_disagreement")
        if paired and gap > threshold_cm+1e-6:
            reasons.append("xyz_disagreement_over_5cm")
        results.append(dict(keep=not reasons, paired=paired, xyz_gap_cm=gap,
                            gripper_mismatch=mismatch, reasons=reasons))
    return results
