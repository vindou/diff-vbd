# Suite summary

Sources: `research/results/o4-guess`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

Scenes excluded as invalid: T1-drop_on_sphere-1: starts inside a collider (signed distance -0.0111).

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 11 | 0.0822 | 0.0407 to 0.169 | 0.894 | 0.00706 | 29.1 | 0 | 8.07 |
| nedo:shipped | 10 | 11 | 0.00722 | 0.00173 to 0.0313 | 0.503 | 5.72e-05 | 58.2 | 0 | 11.1 |
| nedo:shipped | 20 | 11 | 0.000252 | 2.62e-05 to 0.00301 | 0.157 | 9.19e-08 | 116 | 0 | 16.3 |
| nedo:shipped[guess=acceleration] | 5 | 11 | 0.0444 | 0.0198 to 0.0974 | 0.557 | 0.00233 | 29.1 | 0 | 8.28 |
| nedo:shipped[guess=acceleration] | 10 | 11 | 0.00405 | 0.0008 to 0.0198 | 0.265 | 1.91e-05 | 58.2 | 0 | 11.2 |
| nedo:shipped[guess=acceleration] | 20 | 11 | 0.000141 | 1.25e-05 to 0.00164 | 0.0877 | 2.31e-08 | 116 | 0 | 16.2 |
| nedo:shipped[guess=inertial] | 5 | 11 | 0.217 | 0.0614 to 0.881 | 12.1 | 0.0409 | 29.1 | 0 | 7.94 |
| nedo:shipped[guess=inertial] | 10 | 11 | 0.0179 | 0.00243 to 0.139 | 4.05 | 0.000354 | 58.2 | 0 | 10.5 |
| nedo:shipped[guess=inertial] | 20 | 11 | 0.000589 | 3.43e-05 to 0.0111 | 1.05 | 3.95e-07 | 116 | 0 | 16.1 |
| nedo:shipped[guess=oracle:0.01] | 5 | 11 | 0.0174 | 0.000706 to 1.22 | 4.69e+05 | 0.000132 | 29.1 | 0 | 8.51 |
| nedo:shipped[guess=oracle:0.01] | 10 | 11 | 8.72e-05 | 1.9e-05 to 0.00037 | 0.00498 | 5.09e-09 | 58.2 | 0 | 11.1 |
| nedo:shipped[guess=oracle:0.01] | 20 | 11 | 2.79e-06 | 2.79e-07 to 3.29e-05 | 0.0017 | 2.39e-11 | 116 | 0 | 16.5 |
| nedo:shipped[guess=oracle:0.1] | 5 | 11 | 0.0086 | 0.00416 to 0.017 | 0.0827 | 7.64e-05 | 29.1 | 0 | 8.56 |
| nedo:shipped[guess=oracle:0.1] | 10 | 11 | 0.000718 | 0.000155 to 0.00335 | 0.0499 | 5.52e-07 | 58.2 | 0 | 11 |
| nedo:shipped[guess=oracle:0.1] | 20 | 11 | 2.48e-05 | 2.2e-06 to 0.000279 | 0.0156 | 8.26e-10 | 116 | 0 | 16.5 |
| nedo:shipped[guess=oracle:0.3] | 5 | 11 | 0.0245 | 0.0118 to 0.0516 | 0.26 | 0.000615 | 29.1 | 0 | 8.33 |
| nedo:shipped[guess=oracle:0.3] | 10 | 11 | 0.00215 | 0.000494 to 0.00962 | 0.151 | 4.99e-06 | 58.2 | 0 | 11.1 |
| nedo:shipped[guess=oracle:0.3] | 20 | 11 | 6.96e-05 | 5.68e-06 to 0.000757 | 0.0437 | 6.71e-09 | 116 | 0 | 16.5 |
| nedo:shipped[guess=previous] | 5 | 11 | 1.67 | 0.549 to 5.85 | 162 | 3.25 | 29.1 | 0 | 8.04 |
| nedo:shipped[guess=previous] | 10 | 11 | 0.147 | 0.0288 to 0.722 | 9.99 | 0.0258 | 58.2 | 0 | 10.7 |
| nedo:shipped[guess=previous] | 20 | 11 | 0.00433 | 0.000319 to 0.051 | 1.69 | 2.31e-05 | 116 | 0 | 16.2 |
| nedo:shipped[guess=velocity] | 5 | 11 | 0.482 | 0.0598 to 13 | 1.75e+06 | 0.0986 | 29.1 | 0 | 8.02 |
| nedo:shipped[guess=velocity] | 10 | 11 | 0.00943 | 0.00206 to 0.0399 | 0.432 | 0.000103 | 58.2 | 0 | 10.8 |
| nedo:shipped[guess=velocity] | 20 | 11 | 0.000372 | 3.94e-05 to 0.00348 | 0.136 | 1.69e-07 | 116 | 0 | 16.2 |

### Residual ratio per scene, budget 5

| Scene | nedo:shipped | nedo:shipped[guess=acceleration] | nedo:shipped[guess=inertial] | nedo:shipped[guess=oracle:0.01] | nedo:shipped[guess=oracle:0.1] | nedo:shipped[guess=oracle:0.3] | nedo:shipped[guess=previous] | nedo:shipped[guess=velocity] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.894 | 0.557 | 12.1 | 0.00924 | 0.0827 | 0.26 | 1.54 | 0.898 |
| T1-cantilever-1 | 0.155 | 0.0364 | 1.41 | 4.69e+05 | 0.0192 | 0.049 | 1.4 | 1.75e+06 |
| T1-drop_on_plane-0 | 0.169 | 0.205 | 0.152 | 0.00212 | 0.0168 | 0.0525 | 1.58 | 0.247 |
| T1-drop_on_plane-1 | 0.0116 | 0.00542 | 0.0109 | 0.000116 | 0.00119 | 0.00326 | 0.781 | 0.0158 |
| T1-drop_on_sphere-0 | 0.0118 | 0.00572 | 0.0125 | 0.000132 | 0.00112 | 0.00332 | 0.121 | 0.0126 |
| T1-pulled_bar-0 | 0.211 | 0.213 | 7.75 | 0.003 | 0.0228 | 0.0609 | 162 | 0.201 |
| T1-pulled_bar-1 | 0.0384 | 0.0231 | 0.0463 | 0.000323 | 0.00347 | 0.0108 | 0.116 | 0.0364 |
| T1-stacked_bodies-0 | 0.0469 | 0.0262 | 0.0393 | 0.000615 | 0.00473 | 0.0128 | 1.06 | 0.04 |
| T1-stacked_bodies-1 | 0.054 | 0.0384 | 0.0568 | 169 | 0.0071 | 0.0181 | 34.8 | 0.701 |
| T1-twisted_bar-0 | 0.121 | 0.0642 | 0.175 | 0.00211 | 0.0136 | 0.0381 | 0.993 | 0.148 |
| T1-twisted_bar-1 | 0.145 | 0.0326 | 1 | 0.00146 | 0.0148 | 0.0443 | 1.24 | 0.14 |

### Residual ratio per scene, budget 10

| Scene | nedo:shipped | nedo:shipped[guess=acceleration] | nedo:shipped[guess=inertial] | nedo:shipped[guess=oracle:0.01] | nedo:shipped[guess=oracle:0.1] | nedo:shipped[guess=oracle:0.3] | nedo:shipped[guess=previous] | nedo:shipped[guess=velocity] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.503 | 0.265 | 4.05 | 0.00498 | 0.0499 | 0.151 | 0.837 | 0.432 |
| T1-cantilever-1 | 0.0943 | 0.0344 | 0.469 | 0.00149 | 0.0113 | 0.0277 | 1.73 | 0.136 |
| T1-drop_on_plane-0 | 0.0262 | 0.0266 | 0.0245 | 0.000316 | 0.00273 | 0.00794 | 0.256 | 0.0338 |
| T1-drop_on_plane-1 | 0.000168 | 6.6e-05 | 0.000172 | 1.42e-06 | 1.31e-05 | 4.47e-05 | 0.0117 | 0.000246 |
| T1-drop_on_sphere-0 | 0.000165 | 7.28e-05 | 0.000154 | 1.67e-06 | 1.38e-05 | 4.58e-05 | 0.00178 | 0.000166 |
| T1-pulled_bar-0 | 0.0592 | 0.0557 | 1.92 | 0.000682 | 0.00547 | 0.0172 | 9.99 | 0.0565 |
| T1-pulled_bar-1 | 0.0009 | 0.000606 | 0.00118 | 8.68e-06 | 8.99e-05 | 0.000277 | 0.00236 | 0.000941 |
| T1-stacked_bodies-0 | 0.00201 | 0.00139 | 0.00245 | 2.48e-05 | 0.000187 | 0.000613 | 0.0385 | 0.00164 |
| T1-stacked_bodies-1 | 0.00241 | 0.00161 | 0.00251 | 5.39e-05 | 0.000314 | 0.000776 | 2.17 | 0.0179 |
| T1-twisted_bar-0 | 0.00565 | 0.00235 | 0.00747 | 8.56e-05 | 0.000582 | 0.0018 | 0.0638 | 0.00678 |
| T1-twisted_bar-1 | 0.0556 | 0.0235 | 0.486 | 0.00059 | 0.00559 | 0.0168 | 0.724 | 0.061 |

### Residual ratio per scene, budget 20

| Scene | nedo:shipped | nedo:shipped[guess=acceleration] | nedo:shipped[guess=inertial] | nedo:shipped[guess=oracle:0.01] | nedo:shipped[guess=oracle:0.1] | nedo:shipped[guess=oracle:0.3] | nedo:shipped[guess=previous] | nedo:shipped[guess=velocity] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.157 | 0.0877 | 1.05 | 0.0017 | 0.0156 | 0.0437 | 0.259 | 0.126 |
| T1-cantilever-1 | 0.0713 | 0.0399 | 0.317 | 0.000955 | 0.00777 | 0.0208 | 1.69 | 0.136 |
| T1-drop_on_plane-0 | 0.00123 | 0.00101 | 0.00113 | 1.4e-05 | 0.000125 | 0.000348 | 0.00811 | 0.00154 |
| T1-drop_on_plane-1 | 2.33e-06 | 4.56e-07 | 2.09e-06 | 1.73e-08 | 1.66e-07 | 4.48e-07 | 4.24e-05 | 2.9e-06 |
| T1-drop_on_sphere-0 | 1.43e-06 | 7.47e-07 | 1.35e-06 | 1.3e-08 | 1.33e-07 | 3.71e-07 | 4.85e-06 | 1.6e-06 |
| T1-pulled_bar-0 | 0.00328 | 0.00284 | 0.0946 | 3.81e-05 | 0.000308 | 0.000869 | 1.12 | 0.00292 |
| T1-pulled_bar-1 | 7.8e-06 | 4.23e-06 | 9.47e-06 | 6.53e-08 | 6.57e-07 | 2.02e-06 | 2.53e-05 | 7.08e-06 |
| T1-stacked_bodies-0 | 1.57e-05 | 1.37e-05 | 1.55e-05 | 2.07e-07 | 1.56e-06 | 4.5e-06 | 0.000778 | 1.44e-05 |
| T1-stacked_bodies-1 | 1.41e-05 | 1.07e-05 | 1.31e-05 | 2.04e-07 | 1.67e-06 | 4.59e-06 | 0.00383 | 0.000392 |
| T1-twisted_bar-0 | 5.75e-05 | 2.37e-05 | 6.52e-05 | 7.42e-07 | 6.05e-06 | 1.81e-05 | 0.000519 | 6.46e-05 |
| T1-twisted_bar-1 | 0.0178 | 0.00893 | 0.236 | 0.000205 | 0.00206 | 0.00542 | 0.311 | 0.0203 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 20 | 0.01 | 76% | 11 | 64 |
| nedo:shipped | 20 | 0.0001 | 50% | 17 | 98.9 |
| nedo:shipped | 20 | 1e-06 | 7% | 20 | 116 |
| nedo:shipped[guess=acceleration] | 20 | 0.01 | 78% | 10 | 58.2 |
| nedo:shipped[guess=acceleration] | 20 | 0.0001 | 53% | 16 | 93 |
| nedo:shipped[guess=acceleration] | 20 | 1e-06 | 16% | 19 | 110 |
| nedo:shipped[guess=inertial] | 20 | 0.01 | 67% | 11 | 64 |
| nedo:shipped[guess=inertial] | 20 | 0.0001 | 51% | 17 | 98.9 |
| nedo:shipped[guess=inertial] | 20 | 1e-06 | 8% | 20 | 116 |
| nedo:shipped[guess=oracle:0.01] | 20 | 0.01 | 100% | 1 | 5.82 |
| nedo:shipped[guess=oracle:0.01] | 20 | 0.0001 | 74% | 11 | 64 |
| nedo:shipped[guess=oracle:0.01] | 20 | 1e-06 | 50% | 17 | 98.9 |
| nedo:shipped[guess=oracle:0.1] | 20 | 0.01 | 90% | 8 | 46.5 |
| nedo:shipped[guess=oracle:0.1] | 20 | 0.0001 | 60% | 14 | 81.4 |
| nedo:shipped[guess=oracle:0.1] | 20 | 1e-06 | 29% | 18 | 105 |
| nedo:shipped[guess=oracle:0.3] | 20 | 0.01 | 81% | 10 | 58.2 |
| nedo:shipped[guess=oracle:0.3] | 20 | 0.0001 | 55% | 15 | 87.2 |
| nedo:shipped[guess=oracle:0.3] | 20 | 1e-06 | 16% | 19 | 110 |
| nedo:shipped[guess=previous] | 20 | 0.01 | 59% | 14 | 81.4 |
| nedo:shipped[guess=previous] | 20 | 0.0001 | 27% | 18 | 105 |
| nedo:shipped[guess=previous] | 20 | 1e-06 | 1% | 19 | 110 |
| nedo:shipped[guess=velocity] | 20 | 0.01 | 75% | 12 | 69.8 |
| nedo:shipped[guess=velocity] | 20 | 0.0001 | 42% | 17 | 98.9 |
| nedo:shipped[guess=velocity] | 20 | 1e-06 | 5% | 20 | 116 |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 1100 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| nedo:shipped | 10 | 2200 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| nedo:shipped | 20 | 4400 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| nedo:shipped[guess=acceleration] | 5 | 1100 | 3.0% | 0.0% | 0.0% | 3.0% | - | - |
| nedo:shipped[guess=acceleration] | 10 | 2200 | 1.6% | 0.0% | 0.0% | 1.6% | - | - |
| nedo:shipped[guess=acceleration] | 20 | 4400 | 2.3% | 0.0% | 0.0% | 2.3% | - | - |
| nedo:shipped[guess=inertial] | 5 | 1100 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| nedo:shipped[guess=inertial] | 10 | 2200 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| nedo:shipped[guess=inertial] | 20 | 4400 | 1.6% | 0.0% | 0.0% | 1.6% | - | - |
| nedo:shipped[guess=oracle:0.01] | 5 | 1100 | 6.5% | 1.4% | 0.3% | 4.8% | - | - |
| nedo:shipped[guess=oracle:0.01] | 10 | 2200 | 2.6% | 0.0% | 0.0% | 2.6% | - | - |
| nedo:shipped[guess=oracle:0.01] | 20 | 4400 | 5.2% | 0.0% | 0.0% | 5.2% | - | - |
| nedo:shipped[guess=oracle:0.1] | 5 | 1100 | 2.5% | 0.0% | 0.0% | 2.5% | - | - |
| nedo:shipped[guess=oracle:0.1] | 10 | 2200 | 1.3% | 0.0% | 0.0% | 1.3% | - | - |
| nedo:shipped[guess=oracle:0.1] | 20 | 4400 | 2.1% | 0.0% | 0.0% | 2.1% | - | - |
| nedo:shipped[guess=oracle:0.3] | 5 | 1100 | 1.5% | 0.0% | 0.0% | 1.5% | - | - |
| nedo:shipped[guess=oracle:0.3] | 10 | 2200 | 0.8% | 0.0% | 0.0% | 0.8% | - | - |
| nedo:shipped[guess=oracle:0.3] | 20 | 4400 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| nedo:shipped[guess=previous] | 5 | 1100 | 3.7% | 0.0% | 0.0% | 3.7% | - | - |
| nedo:shipped[guess=previous] | 10 | 2200 | 1.5% | 0.0% | 0.0% | 1.4% | - | - |
| nedo:shipped[guess=previous] | 20 | 4400 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| nedo:shipped[guess=velocity] | 5 | 1100 | 3.4% | 0.5% | 0.0% | 2.9% | - | - |
| nedo:shipped[guess=velocity] | 10 | 2200 | 1.3% | 0.0% | 0.0% | 1.3% | - | - |
| nedo:shipped[guess=velocity] | 20 | 4400 | 1.3% | 0.0% | 0.0% | 1.3% | - | - |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | T1 | 7700 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| nedo:shipped[guess=acceleration] | T1 | 7700 | 2.2% | 0.0% | 0.0% | 2.2% | - | - |
| nedo:shipped[guess=inertial] | T1 | 7700 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| nedo:shipped[guess=oracle:0.01] | T1 | 7700 | 4.6% | 0.2% | 0.0% | 4.4% | - | - |
| nedo:shipped[guess=oracle:0.1] | T1 | 7700 | 1.9% | 0.0% | 0.0% | 1.9% | - | - |
| nedo:shipped[guess=oracle:0.3] | T1 | 7700 | 1.2% | 0.0% | 0.0% | 1.2% | - | - |
| nedo:shipped[guess=previous] | T1 | 7700 | 1.6% | 0.0% | 0.0% | 1.6% | - | - |
| nedo:shipped[guess=velocity] | T1 | 7700 | 1.6% | 0.1% | 0.0% | 1.6% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 01-05 | 3300 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| nedo:shipped | 06-10 | 2200 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| nedo:shipped | 11-20 | 2200 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| nedo:shipped[guess=acceleration] | 01-05 | 3300 | 3.8% | 0.0% | 0.0% | 3.8% | - | - |
| nedo:shipped[guess=acceleration] | 06-10 | 2200 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| nedo:shipped[guess=acceleration] | 11-20 | 2200 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| nedo:shipped[guess=inertial] | 01-05 | 3300 | 2.1% | 0.0% | 0.0% | 2.1% | - | - |
| nedo:shipped[guess=inertial] | 06-10 | 2200 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| nedo:shipped[guess=inertial] | 11-20 | 2200 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| nedo:shipped[guess=oracle:0.01] | 01-05 | 3300 | 4.4% | 0.5% | 0.1% | 3.8% | - | - |
| nedo:shipped[guess=oracle:0.01] | 06-10 | 2200 | 1.6% | 0.0% | 0.0% | 1.6% | - | - |
| nedo:shipped[guess=oracle:0.01] | 11-20 | 2200 | 8.0% | 0.0% | 0.0% | 8.0% | - | - |
| nedo:shipped[guess=oracle:0.1] | 01-05 | 3300 | 2.5% | 0.0% | 0.0% | 2.5% | - | - |
| nedo:shipped[guess=oracle:0.1] | 06-10 | 2200 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| nedo:shipped[guess=oracle:0.1] | 11-20 | 2200 | 2.5% | 0.0% | 0.0% | 2.5% | - | - |
| nedo:shipped[guess=oracle:0.3] | 01-05 | 3300 | 1.7% | 0.0% | 0.0% | 1.7% | - | - |
| nedo:shipped[guess=oracle:0.3] | 06-10 | 2200 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| nedo:shipped[guess=oracle:0.3] | 11-20 | 2200 | 1.2% | 0.0% | 0.0% | 1.2% | - | - |
| nedo:shipped[guess=previous] | 01-05 | 3300 | 3.5% | 0.0% | 0.0% | 3.5% | - | - |
| nedo:shipped[guess=previous] | 06-10 | 2200 | 0.4% | 0.0% | 0.0% | 0.3% | - | - |
| nedo:shipped[guess=previous] | 11-20 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| nedo:shipped[guess=velocity] | 01-05 | 3300 | 3.2% | 0.2% | 0.0% | 3.1% | - | - |
| nedo:shipped[guess=velocity] | 06-10 | 2200 | 0.8% | 0.0% | 0.0% | 0.8% | - | - |
| nedo:shipped[guess=velocity] | 11-20 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
