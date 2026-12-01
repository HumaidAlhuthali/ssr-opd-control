# Measured local diagnostic results

Measured in this workspace on macOS/ARM, CPU, Python 3.11. Each final evaluation uses 50 separate test starts. The grid split partitions actual initial arrangements across train/validation/test. Full runtime and latency measurements are in [diagnostic-results.json](diagnostic-results.json).

These experiments verify the software pipeline and handoff behavior. They do not measure PEAR, LIBERO, Jetson, or RTX hardware performance. Both grid methods solve this simple environment; these results do not show an OPD advantage. The teacher-trajectory method can learn this diagnostic sooner, which is a useful limitation of the task rather than a result to hide.

| Environment | Mode | Seed | Labels | Student success | Handoff success | Student moves / all |
|---|---|---:|---:|---:|---:|---:|
| pick_place | off_policy | 17 | 6144 | 100% | 100% | 404/440 (91.8%) |
| pick_place | off_policy | 27 | 6144 | 100% | 100% | 401/437 (91.8%) |
| pick_place | off_policy | 7 | 6144 | 100% | 100% | 421/459 (91.7%) |
| pick_place | opd | 17 | 6144 | 100% | 100% | 404/440 (91.8%) |
| pick_place | opd | 27 | 6144 | 100% | 100% | 401/437 (91.8%) |
| pick_place | opd | 7 | 6144 | 100% | 100% | 421/459 (91.7%) |
| reach | opd | 7 | 6144 | 100% | 100% | 208/226 (92.0%) |

![Diagnostic learning curves](assets/diagnostics.png)

The grid curves show mean and standard deviation across training seeds 7, 17 and 27. Continuous reach shows seed 7 only. Every run uses 6,144 newly labeled observations and 1,440 gradient steps. Replayed observations do not increase the label count. Continuous reach uses eight teacher samples per label; the grid teacher supplies its full categorical distribution.

Teacher-only final success is 100% in these diagnostics. The handoff reaches student-primary, with the remaining teacher moves largely due to the configured periodic audit. Pure OPD collection has zero teacher-executed training moves. Learning curves are validation metrics; final-test outcomes are in the table and JSON.

Handoff promotion, rollback after reliability loss, asynchronous state identity, mathematical KL direction, multi-mode preservation, independent evaluation splits, exact CPU checkpoint resume, PEAR transport contracts and exported inference are covered by the test suite. The simulator integration fixture is a protocol test, not a real LIBERO execution.

Reproduce:

```bash
uv run ssr-opd compare --config configs/pick_place.json --output runs/verified-comparison --seeds 7 17 27
uv run ssr-opd train --config configs/reach.json --output runs/reach
uv run python examples/summarize_diagnostics.py --comparison runs/verified-comparison --reach runs/reach
```

Fresh output directories are required. To connect the actual teacher and simulator, follow [PEAR integration](pear-integration.md). Real-model results, VLM-backbone validation and device benchmarks remain to be run on the GPU environment. Compute scheduling remains assigned to the separate owner.
