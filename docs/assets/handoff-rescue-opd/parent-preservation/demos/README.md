# Three newly solved TRAIN cases

The same 2.2B warm parent fails each start at 280. After sampled PEAR NLL plus the parent joint-KL constraint, the student succeeds on TRAIN6 at 117, TRAIN7 at 122 and TRAIN8 at 137, with PEAR disabled. Teacher labels in this fit come only from starts 0,1,8; the parent-preservation observations come from starts 2,3,4. These are selected TRAIN examples, not held-out validation.

- [TRAIN6 before/after](train6-before-after.mp4)
- [TRAIN7 before/after](train7-before-after.mp4)
- [TRAIN8 before/after](train8-before-after.mp4)

The complete TRAIN2–9 comparison is 3/8 before and 4/8 after: three gains, two losses. The checkpoint fails the predefined preservation gate and is not promoted. The matched unanchored continuation scores 1/8. No statistically significant generalization gain is claimed.

All six re-recorded baseline trajectories reproduce their original commands and outcomes exactly; the three learned episodes are the original evaluation videos. [Reproduction record](baseline-reproduction.json) · [Video manifest](manifest.json) · [All candidate outcomes](../results.json).
