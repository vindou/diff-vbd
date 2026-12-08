# Suite summary

Sources: `research/results/smoke`

Residual ratio is the RMS gradient after a timestep's solve over the RMS gradient at its start.
Energy gap left is (G after the solve - reference minimum) / (G at the step's start - reference minimum); it exists only for the forced protocol.
Timings include measurement overhead unless the trace ran at level 0.

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| nedo:shipped | 5 | 2 | 0.587 | 0.0646 to 5.33 | 5.33 | 0.0363 | 0 | 6.93 |
| nedo:shipped | 10 | 2 | 0.112 | 0.00975 to 1.29 | 1.29 | 0.00183 | 0 | 8.76 |
| vbd | 5 | 2 | 0.575 | 0.481 to 0.688 | 0.688 | 0.534 | 0 | 16.1 |
| vbd | 10 | 2 | 0.421 | 0.391 to 0.453 | 0.453 | 0.297 | 0 | 31.5 |

### Tier T1

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| nedo:shipped | 5 | 2 | 0.587 | 0.0646 to 5.33 | 5.33 | 0.0363 | - | 6.93 |
| nedo:shipped | 10 | 2 | 0.112 | 0.00975 to 1.29 | 1.29 | 0.00183 | - | 8.76 |
| vbd | 5 | 2 | 0.575 | 0.481 to 0.688 | 0.688 | 0.534 | - | 16.1 |
| vbd | 10 | 2 | 0.421 | 0.391 to 0.453 | 0.453 | 0.297 | - | 31.5 |

### Iterations and gradient-evaluation equivalents (GE) to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance. GE weights are placeholders.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 10 | 0.01 | 33% | 9 | 9 |
| nedo:shipped | 10 | 0.0001 | 0% | - | - |
| nedo:shipped | 10 | 1e-06 | 0% | - | - |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose.

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length |
|---|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 30 | 0.0% | 0.0% | 0.0% | 0.0% |
| nedo:shipped | 10 | 60 | 0.0% | 0.0% | 0.0% | 0.0% |
