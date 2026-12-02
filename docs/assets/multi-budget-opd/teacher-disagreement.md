# An uncapped teacher disagreement on a real student state

This is an illustrative review of the first correction round, selected after collection for a large disagreement. It is not a new experiment, a representative error-rate estimate, or a reason to silently filter the completed comparison.

Source: `phase3/round1-labels/mse/object1-train2/turn-012`, native step 234. The current student has a nearly closed gripper (reported width 0.1 cm), and the cream-cheese box is visibly on the table at the lower left of the scene. The wrist view shows no object between the fingers. The earlier episode did achieve a sustained lift, so its history does not imply the object is still held at this later state.

![Agent camera at the queried state](teacher-disagreement-agent.png)
![Wrist camera at the queried state](teacher-disagreement-wrist.png)

Both PEAR samples passed the reasoning-cap screen, but they disagree about whether a grasp remains secure:

| Sample | XYZ macro delta (cm) | Gripper | Interpretation |
|---|---|---|---|
| First draw, used by MSE | (0, +15, +15) | Hold | Lift and transport toward the basket despite the object remaining on the table |
| Second draw | (0, 0, 0) | Open | Open before attempting to acquire the object again |

The arm targets differ by 21.21 cm. NLL receives both draws; MSE receives the first draw. Neither action was executed during label collection, so this review does not establish that the second action completes a recovery. It establishes a concrete teacher-state interpretation disagreement that the cap validator cannot detect; it does not isolate the cause of the aggregate student regressions. Good parsing and uncapped reasoning are necessary quality checks, not guarantees of useful control supervision.

Across all twenty first-round pairs per loss, median XYZ disagreement was 2.12 cm for MSE-collected states and 2.03 cm for NLL-collected states; maxima were 23.41 and 18.22 cm. Large differences can also reflect different valid macro decompositions, so disagreement alone is not an error label. The full accepted pairs and query scores remain in [teacher-collection.json](teacher-collection.json); no labels or outcomes were changed after this review.
