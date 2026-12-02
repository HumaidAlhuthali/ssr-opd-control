# Two-action prefix intervention

On the same 500M Object1 TRAIN2–9 starts, the warm NLL parent succeeds 4/8 and the corrected32 head 0/8. Using exactly two parent actions before switching to the fixed corrected head restores **one success (TRAIN3, 119 steps)** and still fails 7/8. The initial parent commands reproduce within 2.33e-10 normalized units. Every subsequent archived command also reproduces from its assigned head.

This intervention shows that the opening trajectory contributes to one failure, but preserving it is not a sufficient repair. It is a two-head diagnostic with no training or teacher queries, not a new learned OPD result. No held-out starts were used.

[Native outcomes](summary.json) · [Protocol](protocol.json) · [Command checks](checks.json).
