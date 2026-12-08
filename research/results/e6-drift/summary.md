# Suite summary

Sources: `research/results/e6-drift`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 10 | 3 | 0.674 | 0.476 to 1 | 1 | 0.0369 | 58.2 | 0 | 41.6 |
| vbd | 10 | 3 | 1.27 | 0.967 to 2.08 | 2.08 | 0.0079 | 84.7 | 0 | 37.2 |

### Residual ratio per scene, budget 10

| Scene | nedo:shipped | vbd |
|---|---:|---:|
| T3-long-cantilever | 0.641 | 2.08 |
| T3-long-freefall | 1 | 1.03 |
| T3-long-rest | 0.476 | 0.967 |

### Timesteps the initial guess already solves

Left out of every other table. The guess's residual is under 1e-6 of the residual at the previous position, so the solve has nothing to do. 'Residual put back' is the solver's final residual over the residual at the previous position: 1 means the solve undid the whole prediction, 1e-6 or less means it left the solution alone.

| Method | Budget | Timesteps | Residual put back (geomean) | Worst |
|---|---:|---:|---:|---:|
| nedo:shipped | 10 | 499 | 1.19 | 21.4 |
| vbd | 10 | 499 | 1.03 | 1.03 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 10 | 0.01 | 0% | - | - |
| nedo:shipped | 10 | 0.0001 | 0% | - | - |
| nedo:shipped | 10 | 1e-06 | 0% | - | - |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 10 | 15000 | 7.9% | 1.6% | 0.0% | 6.3% | - | - |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | T3 | 15000 | 7.9% | 1.6% | 0.0% | 6.3% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 01-05 | 7500 | 11.6% | 3.2% | 0.0% | 8.4% | - | - |
| nedo:shipped | 06-10 | 7500 | 4.2% | 0.0% | 0.0% | 4.2% | - | - |

### Drift over long rollouts

NeDO's smallest scale across bodies at the end of a timestep, and the residual ratio, early and late.

| Method | Budget | Scene | Steps | Scale, first 20 | Scale, last 20 | Ratio, first 20 | Ratio, last 20 |
|---|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 10 | T3-long-cantilever | 500 | 8.6e-05 | 1.17e-05 | 0.309 | 0.897 |
| nedo:shipped | 10 | T3-long-freefall | 500 | 0.0115 | 0.046 | 1.97e+07 | 4.71e+08 |
| nedo:shipped | 10 | T3-long-rest | 500 | 6.17e-06 | 2.65e-13 | 0.237 | 1 |
