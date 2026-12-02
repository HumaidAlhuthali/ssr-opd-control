# Phase 5: fixed-filter ablation and adaptive rescue learning

**Phase 5A is complete on starts 30–49. Phase 5B collection is running; the additional 10–29 checks follow collection.** Local RTX4090 only; $0 Modal. **The filter did not improve this split:** 500M remains 0/20; 2.2B changes from 1/20 unfiltered to 0/20 filtered. The initialized students scored 4/20 and 5/20 respectively.

The fixed filter rejects two-draw correction pairs with different gripper signs or XYZ separation above 5 cm. It retains 42 of 59 unique pairs, drops 17, and preserves all 18 initial demonstration states. Both models receive the same selected inputs and the same frozen TRAIN-chosen recipe: fresh 400-update AdamW,seed 7,hidden dropout 0.1,jitter 0.02,batch 16,weight decay 0.01,semantic gain 0.3,XYZ floor 0.05,rotation std 0.1. Initial 18 states retain total weight 2 versus 1 for added states.

A newly fitted unfiltered 77-state control uses the identical full pool. The filtered fit uses 60 states. This avoids mistaking a different collection budget for a filtering effect. The original 53-state checkpoint remains an additional, unequal-budget reference. The screen changes the sample-conditioned training distribution; it does not certify teacher correctness or estimate unbiased forward KL to the unscreened teacher.

| Model | Warm18 | Unfiltered77 | Filtered60 | Filtered gained/lost vs unfiltered | One-sided paired p |
|---|---:|---:|---:|---|---:|
| 500m | 4/20 | 0/20 | 0/20 | 0 / 0 | 1 |
| 22b | 5/20 | 1/20 | 0/20 | 0 / 1 | 1 |

[Paired outcomes, Wilson intervals and conservative Holm adjustment](phase5a/results.json) · [Portable checkpoints/features](phase5a/manifest.json) · [Command verification](phase5a/checks.json).

[TRAIN-only failure diagnostics](diagnostics/README.md) independently verify the NLL gradients, locate approach/descent drift, measure effective gripper weighting, and show an unsuccessful intermediate grasp inside the successful PEAR rescue. These analyses do not alter the fixed Phase 5 comparison.

All 2,010 saved commands across 80 episodes reproduce. Evaluation is unassisted and CUDA-based. These are frozen visual-language encoders plus learned action heads; only 500M supplied the original query states. The 2.2B rows above are shared-state replay.

Phase 5B uses the actual 2.2B warm parent on TRAIN2–9. The first default adaptive trigger or three-transition stall after at least two student macros determines takeover. CUDA student prefixes are exactly replayed to free the 4090 for PEAR; this is not a simultaneous-residency latency benchmark. Only the takeover boundary is student-visited; subsequent closed-loop teacher states are recovery replay. Failed/incomplete attempts will be retained.

Both 30–49 and 10–29 are frozen for these fits. Starts 10–19 have prior project evaluations, so 10–29 is an additional evaluation split, not globally virgin. Reused 30–49 results are development evidence. One seed and paired initial states do not establish broad generalization. The fixed 5 cm threshold was specified before this run; the conservative 48-comparison statistical plan was recorded before inspecting Phase 5 outcome results.

## First verified 2.2B rescue — training evaluation pending

On Object1 TRAIN8, the CUDA 2.2B warm student fails at the 280-step native horizon with no teacher assistance. Its adaptive uncertainty trigger fires after two student actions, at native step 20. Exact replay of that prefix and both camera images is verified before PEAR takes control. PEAR then executes 11 uncapped actions and achieves native task success at step 179. Maximum reasoning length is 1,537 tokens per choice, below the 6,000-token cap.

[Native rescue video](demos/adaptive-train8-pear-rescue.mp4) · [Teacher-assisted outcome](demos/adaptive-train8-summary.json) · [Exact takeover proof](demos/adaptive-train8-prefix-proof.json) · [Student-only TRAIN2–9 outcomes](demos/2.2b-student-only-train2-9.json). The video plays simulator frames at 20 fps and omits teacher service waits. It demonstrates a PEAR-assisted rescue, **not an improvement in the trained student's unassisted success**.

The bounded collection is still in progress. At this snapshot, TRAIN5 and TRAIN6 ended cleanly but incompletely at their per-attempt wall limits; TRAIN7 failed at the full native horizon. Those attempts remain archived. An explicit continuation sidecar may replay a clean, time-limited episode's identical cached requests and actions before querying new states. Every reused pair must match the full teacher request and observed state/images; completed or unclean episodes cannot use this continuation path. Cached replays incur no new teacher queries. The original two-hour lease and hard deadline remain unchanged.
