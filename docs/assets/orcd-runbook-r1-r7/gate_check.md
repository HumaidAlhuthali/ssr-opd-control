| arm | gate | reason | fresh t | retention t | new-task Δ successes | old-task Δ | native verdict |
|---|---|---|---|---|---|---|---|
| baseline | deploy | (counterfactual) fresh-label loss improved | 1.62 | -1.89 | -4/20 | +0/10 | regressed |
| fixed_gate | reject | old-task retention: child reliably worse (forgetting) | -1.89 | -1.89 | -4/20 | +0/10 | regressed |
| gate_upd1600 | reject | old-task retention: child reliably worse (forgetting) | -4.37 | -4.37 | +4/20 | +0/10 | improved |
| no_replay | deploy | (counterfactual) fresh-label loss not reliably worse | -0.61 | -3.05 | -5/20 | +0/10 | regressed |
| per_label16 | deploy | (counterfactual) fresh-label loss improved | 1.75 | -1.05 | -2/20 | — | regressed |
| per_label4 | deploy | (counterfactual) fresh-label loss improved | 1.46 | -1.93 | -4/20 | — | regressed |
| recent_half | reject | (counterfactual) fewer than 4 fresh labels | — | -4.11 | +7/20 | +0/10 | improved |
| upd100 | deploy | (counterfactual) fresh-label loss not reliably worse | -0.34 | -0.88 | +1/20 | — | no clear change |
| upd1600 | deploy | (counterfactual) fresh-label loss improved | 1.35 | -4.37 | +4/20 | — | improved |

Missed regressions (deployed but regressed): ['baseline', 'no_replay', 'per_label16', 'per_label4']
False alarms (rejected but improved): ['gate_upd1600', 'recent_half']
Spearman(fresh-label improvement, native Δ): 0.14
**gate UNSAFE: it deployed heads that regressed natively -- tighten t_min or add retention data**
