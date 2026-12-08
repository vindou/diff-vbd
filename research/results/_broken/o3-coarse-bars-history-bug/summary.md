# Suite summary

Sources: `research/results/o3-coarse-bars`, `research/results/o3-coarse-drops`, `research/results/e5-scaling`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| anderson3 | 300 | 9 | 0.00188 | 0.000263 to 0.00931 | 0.0791 | 6.21e-05 | 3.05e+03 | 0 | 2.09e+03 |
| bb | 300 | 9 | 0.037 | 0.0141 to 0.112 | 0.676 | 0.0384 | 2.84e+03 | 0 | 2.17e+03 |
| cheb:0.95 | 300 | 9 | 1.3e+03 | 734 to 2.47e+03 | 6.16e+03 | 2.04e+04 | 2.84e+03 | 0 | 2.28e+03 |
| jacobi | 300 | 9 | 1.29e+03 | 727 to 2.41e+03 | 6.2e+03 | 2.14e+04 | 2.84e+03 | 0 | 2.26e+03 |
| nedo:shipped | 300 | 9 | 0.000612 | 5.9e-05 to 0.00735 | 0.583 | 4.05e-07 | 1.51e+03 | 0 | 1.96e+03 |
| newton | 300 | 9 | 5.16e-06 | 6.74e-07 to 5.19e-05 | 0.00282 | 2.36e-11 | 2.1e+03 | 0 | 286 |
| oracle-coarse16@nedo:shipped | 300 | 6 | 5.78e+03 | 0.000417 to 2.13e+11 | 5.12e+16 | 38 | 7.55e+04 | 0 | 1.09e+04 |
| oracle-coarse2@nedo:shipped | 300 | 3 | 0.00183 | 1.43e-05 to 0.0321 | 0.0321 | 1.77e-07 | 1.37e+04 | 0 | 3.85e+03 |
| oracle-coarse4@nedo:shipped | 300 | 9 | 13.9 | 0.000166 to 9.62e+06 | 1.35e+16 | 0.016 | 2.63e+04 | 0 | 3.09e+03 |
| oracle-coarse8@nedo:shipped | 300 | 6 | 1.65e+05 | 0.00862 to 3.04e+12 | 2.44e+16 | 4.73e+03 | 2.11e+04 | 0 | 3.89e+03 |
| plbfgs10 | 300 | 9 | 0.00125 | 0.000115 to 0.0109 | 0.086 | 2.03e-06 | 2.96e+03 | 0 | 2.54e+03 |
| pncg | 300 | 9 | 0.00071 | 8.5e-05 to 0.0047 | 0.0535 | 3.76e-07 | 2.81e+03 | 0 | 2.2e+03 |

### Residual ratio per scene, budget 300

| Scene | anderson3 | bb | cheb:0.95 | jacobi | nedo:shipped | newton | oracle-coarse16@nedo:shipped | oracle-coarse2@nedo:shipped | oracle-coarse4@nedo:shipped | oracle-coarse8@nedo:shipped | plbfgs10 | pncg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T2-cantilever-k16 | 0.0302 | 0.0666 | 6.16e+03 | 6.2e+03 | 0.0493 | 8.89e-06 | 5.12e+16 | - | 1.35e+16 | 2.44e+16 | 0.0719 | 0.0535 |
| T2-cantilever-k4 | 0.00055 | 0.035 | 3.08e+03 | 3.06e+03 | 3.63e-05 | 5.06e-06 | 3.03e-05 | - | 3.22e-05 | 3e-05 | 5e-05 | 3.47e-05 |
| T2-cantilever-k8 | 0.00939 | 0.0606 | 4.16e+03 | 4.18e+03 | 0.000786 | 2.29e-06 | 1.02e+15 | - | 2.05e+14 | 7.56e+14 | 0.00543 | 0.00293 |
| T2-drop-n10 | 1.8e-05 | 0.00577 | 640 | 619 | 1.79e-05 | 1.36e-06 | - | 1.43e-05 | 1.29e-05 | - | 1.73e-05 | 2.31e-05 |
| T2-drop-n20 | 0.00894 | 0.324 | 870 | 806 | 0.00263 | 0.000801 | - | 0.0134 | 0.0161 | - | 0.00459 | 0.00361 |
| T2-drop-n40 | 0.0791 | 0.676 | 1.64e+03 | 1.75e+03 | 0.583 | 0.00282 | - | 0.0321 | 4.39e+03 | - | 0.086 | 0.0105 |
| T2-twist-k16 | 0.00487 | 0.00961 | 584 | 585 | 0.00355 | 3.32e-07 | 5.05e+06 | - | 0.0406 | 7.53e+15 | 0.00954 | 0.00702 |
| T2-twist-k4 | 2.39e-05 | 0.00734 | 489 | 475 | 3.21e-06 | 1.39e-07 | 2.71e-06 | - | 2.86e-06 | 2.36e-06 | 5.93e-06 | 3.3e-06 |
| T2-twist-k8 | 0.00128 | 0.0103 | 520 | 521 | 2.72e-05 | 1.79e-07 | 1.71e-06 | - | 2.05e-06 | 2.05e-06 | 0.000986 | 0.000413 |

### Timesteps the initial guess already solves

Left out of every other table. The guess's residual is under 1e-6 of the residual at the previous position, so the solve has nothing to do. 'Residual put back' is the solver's final residual over the residual at the previous position: 1 means the solve undid the whole prediction, 1e-6 or less means it left the solution alone.

| Method | Budget | Timesteps | Residual put back (geomean) | Worst |
|---|---:|---:|---:|---:|
| anderson3 | 300 | 11 | 1.93e-08 | 5.81e-06 |
| bb | 300 | 11 | 6.7e-11 | 2.52e-09 |
| cheb:0.95 | 300 | 11 | 3.37e+03 | 1.16e+04 |
| jacobi | 300 | 11 | 3.31e+03 | 1.08e+04 |
| nedo:shipped | 300 | 11 | 6.11e-10 | 0.000273 |
| newton | 300 | 11 | 1.14e-09 | 2.86e-07 |
| oracle-coarse2@nedo:shipped | 300 | 11 | 1.34e-10 | 2.1e-09 |
| oracle-coarse4@nedo:shipped | 300 | 11 | 1.25e-10 | 2.3e-09 |
| plbfgs10 | 300 | 11 | 5.62e-11 | 1.52e-09 |
| pncg | 300 | 11 | 1.01e-11 | 6.86e-11 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| anderson3 | 300 | 0.01 | 67% | 114 | 1.19e+03 |
| anderson3 | 300 | 0.0001 | 24% | 217 | 2.28e+03 |
| anderson3 | 300 | 1e-06 | 0% | - | - |
| bb | 300 | 0.01 | 31% | 203 | 1.92e+03 |
| bb | 300 | 0.0001 | 0% | - | - |
| bb | 300 | 1e-06 | 0% | - | - |
| cheb:0.95 | 300 | 0.01 | 0% | - | - |
| cheb:0.95 | 300 | 0.0001 | 0% | - | - |
| cheb:0.95 | 300 | 1e-06 | 0% | - | - |
| jacobi | 300 | 0.01 | 0% | - | - |
| jacobi | 300 | 0.0001 | 0% | - | - |
| jacobi | 300 | 1e-06 | 0% | - | - |
| nedo:shipped | 300 | 0.01 | 70% | 86.5 | 503 |
| nedo:shipped | 300 | 0.0001 | 41% | 192 | 1.12e+03 |
| nedo:shipped | 300 | 1e-06 | 0% | - | - |
| newton | 300 | 0.01 | 76% | 2 | 398 |
| newton | 300 | 0.0001 | 76% | 3 | 641 |
| newton | 300 | 1e-06 | 46% | 3 | 813 |
| oracle-coarse16@nedo:shipped | 300 | 0.01 | 56% | 14.5 | 7.19e+03 |
| oracle-coarse16@nedo:shipped | 300 | 0.0001 | 56% | 23.5 | 1.17e+04 |
| oracle-coarse16@nedo:shipped | 300 | 1e-06 | 3% | 42 | 2.08e+04 |
| oracle-coarse2@nedo:shipped | 300 | 0.01 | 44% | 18 | 1.71e+03 |
| oracle-coarse2@nedo:shipped | 300 | 0.0001 | 28% | 29 | 2.74e+03 |
| oracle-coarse2@nedo:shipped | 300 | 1e-06 | 0% | - | - |
| oracle-coarse4@nedo:shipped | 300 | 0.01 | 57% | 26 | 2.67e+03 |
| oracle-coarse4@nedo:shipped | 300 | 0.0001 | 50% | 50 | 4.69e+03 |
| oracle-coarse4@nedo:shipped | 300 | 1e-06 | 2% | 126 | 9.09e+03 |
| oracle-coarse8@nedo:shipped | 300 | 0.01 | 50% | 17.5 | 2.15e+03 |
| oracle-coarse8@nedo:shipped | 300 | 0.0001 | 50% | 29 | 3.57e+03 |
| oracle-coarse8@nedo:shipped | 300 | 1e-06 | 3% | 64 | 7.88e+03 |
| plbfgs10 | 300 | 0.01 | 61% | 130 | 1.37e+03 |
| plbfgs10 | 300 | 0.0001 | 28% | 215 | 2.26e+03 |
| plbfgs10 | 300 | 1e-06 | 0% | - | - |
| pncg | 300 | 0.01 | 76% | 134 | 1.41e+03 |
| pncg | 300 | 0.0001 | 35% | 178 | 1.87e+03 |
| pncg | 300 | 1e-06 | 0% | - | - |

### Growth with mesh size (T2 ladders)

Median iterations to the tolerance at each mesh size, and the fitted exponent p in iterations ~ vertices^p. A mesh-independent method has p = 0; CG on elasticity has p near 1/3. A size where under half the timesteps reached the tolerance shows as '>budget' and is left out of the fit.

| Method | Family | Tolerance | Iterations by vertex count | Exponent |
|---|---|---:|---|---:|
| anderson3 | T2-cantilever | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| anderson3 | T2-cantilever | 0.01 | 825: 133; 5265: 251; 37281: >budget | - |
| anderson3 | T2-drop | 0.0001 | 1000: 196.5; 8000: >budget; 64000: >budget | - |
| anderson3 | T2-drop | 0.01 | 1000: 71.5; 8000: >budget; 64000: >budget | - |
| anderson3 | T2-twist | 0.0001 | 825: 260; 5265: >budget; 37281: >budget | - |
| anderson3 | T2-twist | 0.01 | 825: 72; 5265: 113.5; 37281: 150 | 0.19 |
| bb | T2-cantilever | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| bb | T2-cantilever | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |
| bb | T2-drop | 0.0001 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| bb | T2-drop | 0.01 | 1000: 50; 8000: >budget; 64000: >budget | - |
| bb | T2-twist | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| bb | T2-twist | 0.01 | 825: 161; 5265: 203; 37281: 240 | 0.1 |
| cheb:0.95 | T2-cantilever | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| cheb:0.95 | T2-cantilever | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |
| cheb:0.95 | T2-drop | 0.0001 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| cheb:0.95 | T2-drop | 0.01 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| cheb:0.95 | T2-twist | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| cheb:0.95 | T2-twist | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |
| jacobi | T2-cantilever | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| jacobi | T2-cantilever | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |
| jacobi | T2-drop | 0.0001 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| jacobi | T2-drop | 0.01 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| jacobi | T2-twist | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| jacobi | T2-twist | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |
| nedo:shipped | T2-cantilever | 0.0001 | 825: 203.5; 5265: >budget; 37281: >budget | - |
| nedo:shipped | T2-cantilever | 0.01 | 825: 72; 5265: 154.5; 37281: >budget | - |
| nedo:shipped | T2-drop | 0.0001 | 1000: 77; 8000: >budget; 64000: >budget | - |
| nedo:shipped | T2-drop | 0.01 | 1000: 32; 8000: >budget; 64000: >budget | - |
| nedo:shipped | T2-twist | 0.0001 | 825: 148.5; 5265: 254.5; 37281: >budget | - |
| nedo:shipped | T2-twist | 0.01 | 825: 51; 5265: 92; 37281: 202.5 | 0.36 |
| newton | T2-cantilever | 0.0001 | 825: 2; 5265: 2; 37281: 4 | 0.18 |
| newton | T2-cantilever | 0.01 | 825: 1.5; 5265: 1.5; 37281: 2 | 0.076 |
| newton | T2-drop | 0.0001 | 1000: 3; 8000: >budget; 64000: >budget | - |
| newton | T2-drop | 0.01 | 1000: 2; 8000: >budget; 64000: >budget | - |
| newton | T2-twist | 0.0001 | 825: 3; 5265: 3; 37281: 3 | -2.9e-17 |
| newton | T2-twist | 0.01 | 825: 1; 5265: 1.5; 37281: 2 | 0.18 |
| oracle-coarse16@nedo:shipped | T2-cantilever | 0.0001 | 825: 23; 5265: >budget; 37281: >budget | - |
| oracle-coarse16@nedo:shipped | T2-cantilever | 0.01 | 825: 15; 5265: >budget; 37281: >budget | - |
| oracle-coarse16@nedo:shipped | T2-twist | 0.0001 | 825: 20; 5265: 25.5; 37281: >budget | - |
| oracle-coarse16@nedo:shipped | T2-twist | 0.01 | 825: 12; 5265: 15.5; 37281: >budget | - |
| oracle-coarse2@nedo:shipped | T2-drop | 0.0001 | 1000: 25; 8000: >budget; 64000: >budget | - |
| oracle-coarse2@nedo:shipped | T2-drop | 0.01 | 1000: 17; 8000: >budget; 64000: >budget | - |
| oracle-coarse4@nedo:shipped | T2-cantilever | 0.0001 | 825: 49; 5265: >budget; 37281: >budget | - |
| oracle-coarse4@nedo:shipped | T2-cantilever | 0.01 | 825: 28.5; 5265: >budget; 37281: >budget | - |
| oracle-coarse4@nedo:shipped | T2-drop | 0.0001 | 1000: 21; 8000: >budget; 64000: >budget | - |
| oracle-coarse4@nedo:shipped | T2-drop | 0.01 | 1000: 14; 8000: >budget; 64000: >budget | - |
| oracle-coarse4@nedo:shipped | T2-twist | 0.0001 | 825: 35.5; 5265: 66; 37281: 195.5 | 0.45 |
| oracle-coarse4@nedo:shipped | T2-twist | 0.01 | 825: 16; 5265: 28; 37281: 66 | 0.37 |
| oracle-coarse8@nedo:shipped | T2-cantilever | 0.0001 | 825: 29; 5265: >budget; 37281: >budget | - |
| oracle-coarse8@nedo:shipped | T2-cantilever | 0.01 | 825: 18.5; 5265: >budget; 37281: >budget | - |
| oracle-coarse8@nedo:shipped | T2-twist | 0.0001 | 825: 24; 5265: 41.5; 37281: >budget | - |
| oracle-coarse8@nedo:shipped | T2-twist | 0.01 | 825: 13.5; 5265: 22; 37281: >budget | - |
| plbfgs10 | T2-cantilever | 0.0001 | 825: 261; 5265: >budget; 37281: >budget | - |
| plbfgs10 | T2-cantilever | 0.01 | 825: 119.5; 5265: 242; 37281: >budget | - |
| plbfgs10 | T2-drop | 0.0001 | 1000: 137; 8000: >budget; 64000: >budget | - |
| plbfgs10 | T2-drop | 0.01 | 1000: 69; 8000: >budget; 64000: >budget | - |
| plbfgs10 | T2-twist | 0.0001 | 825: 212; 5265: >budget; 37281: >budget | - |
| plbfgs10 | T2-twist | 0.01 | 825: 74; 5265: 150.5; 37281: 289 | 0.36 |
| pncg | T2-cantilever | 0.0001 | 825: 232; 5265: >budget; 37281: >budget | - |
| pncg | T2-cantilever | 0.01 | 825: 106.5; 5265: 216; 37281: >budget | - |
| pncg | T2-drop | 0.0001 | 1000: 95.5; 8000: >budget; 64000: >budget | - |
| pncg | T2-drop | 0.01 | 1000: 45.5; 8000: >budget; 64000: 192 | - |
| pncg | T2-twist | 0.0001 | 825: 163.5; 5265: >budget; 37281: >budget | - |
| pncg | T2-twist | 0.01 | 825: 68.5; 5265: 134; 37281: 263.5 | 0.35 |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| anderson3 | 300 | 15734 | 9.4% | 0.0% | 0.3% | 9.1% | - | - |
| bb | 300 | 16200 | 10.6% | 0.0% | 0.0% | 10.5% | - | - |
| cheb:0.95 | 300 | 16200 | 54.4% | 0.0% | 0.0% | 54.3% | - | - |
| jacobi | 300 | 16200 | 58.5% | 0.0% | 0.0% | 58.5% | - | - |
| nedo:shipped | 300 | 14643 | 2.1% | 0.0% | 0.0% | 2.1% | - | - |
| newton | 300 | 4039 | 10.3% | 0.0% | 5.2% | 5.1% | - | - |
| oracle-coarse16@nedo:shipped | 300 | 5467 | 42.2% | 0.3% | 0.0% | 41.9% | - | - |
| oracle-coarse2@nedo:shipped | 300 | 4199 | 14.4% | 0.0% | 10.1% | 4.3% | - | - |
| oracle-coarse4@nedo:shipped | 300 | 10769 | 22.5% | 0.1% | 3.0% | 19.4% | - | - |
| oracle-coarse8@nedo:shipped | 300 | 6140 | 42.8% | 0.3% | 0.0% | 42.5% | - | - |
| plbfgs10 | 300 | 15650 | 9.3% | 0.0% | 0.5% | 8.8% | - | - |
| pncg | 300 | 14410 | 9.8% | 0.0% | 0.0% | 9.8% | - | - |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| anderson3 | T2 | 15734 | 9.4% | 0.0% | 0.3% | 9.1% | - | - |
| bb | T2 | 16200 | 10.6% | 0.0% | 0.0% | 10.5% | - | - |
| cheb:0.95 | T2 | 16200 | 54.4% | 0.0% | 0.0% | 54.3% | - | - |
| jacobi | T2 | 16200 | 58.5% | 0.0% | 0.0% | 58.5% | - | - |
| nedo:shipped | T2 | 14643 | 2.1% | 0.0% | 0.0% | 2.1% | - | - |
| newton | T2 | 4039 | 10.3% | 0.0% | 5.2% | 5.1% | - | - |
| oracle-coarse16@nedo:shipped | T2 | 5467 | 42.2% | 0.3% | 0.0% | 41.9% | - | - |
| oracle-coarse2@nedo:shipped | T2 | 4199 | 14.4% | 0.0% | 10.1% | 4.3% | - | - |
| oracle-coarse4@nedo:shipped | T2 | 10769 | 22.5% | 0.1% | 3.0% | 19.4% | - | - |
| oracle-coarse8@nedo:shipped | T2 | 6140 | 42.8% | 0.3% | 0.0% | 42.5% | - | - |
| plbfgs10 | T2 | 15650 | 9.3% | 0.0% | 0.5% | 8.8% | - | - |
| pncg | T2 | 14410 | 9.8% | 0.0% | 0.0% | 9.8% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| anderson3 | 21+ | 14654 | 9.6% | 0.0% | 0.3% | 9.2% | - | - |
| anderson3 | 01-05 | 270 | 14.1% | 0.0% | 0.0% | 14.1% | - | - |
| anderson3 | 06-10 | 270 | 6.3% | 0.0% | 0.0% | 6.3% | - | - |
| anderson3 | 11-20 | 540 | 4.4% | 0.0% | 0.7% | 3.7% | - | - |
| bb | 21+ | 15120 | 10.1% | 0.0% | 0.0% | 10.1% | - | - |
| bb | 01-05 | 270 | 18.1% | 0.0% | 0.0% | 18.1% | - | - |
| bb | 06-10 | 270 | 23.0% | 0.0% | 0.0% | 23.0% | - | - |
| bb | 11-20 | 540 | 13.3% | 0.0% | 0.2% | 13.1% | - | - |
| cheb:0.95 | 21+ | 15120 | 55.3% | 0.0% | 0.0% | 55.3% | - | - |
| cheb:0.95 | 01-05 | 270 | 14.8% | 0.4% | 0.0% | 14.4% | - | - |
| cheb:0.95 | 06-10 | 270 | 13.7% | 0.0% | 0.0% | 13.7% | - | - |
| cheb:0.95 | 11-20 | 540 | 68.1% | 0.0% | 0.0% | 68.1% | - | - |
| jacobi | 21+ | 15120 | 61.8% | 0.0% | 0.0% | 61.8% | - | - |
| jacobi | 01-05 | 270 | 14.1% | 0.0% | 0.0% | 14.1% | - | - |
| jacobi | 06-10 | 270 | 6.3% | 0.0% | 0.0% | 6.3% | - | - |
| jacobi | 11-20 | 540 | 13.5% | 0.0% | 0.0% | 13.5% | - | - |
| nedo:shipped | 21+ | 13563 | 1.7% | 0.0% | 0.0% | 1.7% | - | - |
| nedo:shipped | 01-05 | 270 | 11.9% | 0.4% | 0.0% | 11.5% | - | - |
| nedo:shipped | 06-10 | 270 | 9.6% | 0.0% | 0.0% | 9.6% | - | - |
| nedo:shipped | 11-20 | 540 | 4.4% | 0.0% | 0.0% | 4.4% | - | - |
| newton | 21+ | 3640 | 10.3% | 0.0% | 5.1% | 5.2% | - | - |
| newton | 01-05 | 201 | 3.0% | 0.0% | 1.5% | 1.5% | - | - |
| newton | 06-10 | 68 | 14.7% | 0.0% | 10.3% | 4.4% | - | - |
| newton | 11-20 | 130 | 20.0% | 0.0% | 12.3% | 7.7% | - | - |
| oracle-coarse16@nedo:shipped | 21+ | 4747 | 44.0% | 0.0% | 0.0% | 44.0% | - | - |
| oracle-coarse16@nedo:shipped | 01-05 | 180 | 52.2% | 7.8% | 0.0% | 44.4% | - | - |
| oracle-coarse16@nedo:shipped | 06-10 | 180 | 26.7% | 0.0% | 0.0% | 26.7% | - | - |
| oracle-coarse16@nedo:shipped | 11-20 | 360 | 21.1% | 0.0% | 0.0% | 21.1% | - | - |
| oracle-coarse2@nedo:shipped | 21+ | 3839 | 12.9% | 0.0% | 10.5% | 2.4% | - | - |
| oracle-coarse2@nedo:shipped | 01-05 | 90 | 35.6% | 1.1% | 6.7% | 27.8% | - | - |
| oracle-coarse2@nedo:shipped | 06-10 | 90 | 22.2% | 0.0% | 1.1% | 21.1% | - | - |
| oracle-coarse2@nedo:shipped | 11-20 | 180 | 31.7% | 0.0% | 7.2% | 24.4% | - | - |
| oracle-coarse4@nedo:shipped | 21+ | 9689 | 22.0% | 0.0% | 3.2% | 18.8% | - | - |
| oracle-coarse4@nedo:shipped | 01-05 | 270 | 46.7% | 2.6% | 2.2% | 41.9% | - | - |
| oracle-coarse4@nedo:shipped | 06-10 | 270 | 24.4% | 0.0% | 0.4% | 24.1% | - | - |
| oracle-coarse4@nedo:shipped | 11-20 | 540 | 19.1% | 0.0% | 1.9% | 17.2% | - | - |
| oracle-coarse8@nedo:shipped | 21+ | 5420 | 44.2% | 0.0% | 0.0% | 44.2% | - | - |
| oracle-coarse8@nedo:shipped | 01-05 | 180 | 56.1% | 10.0% | 0.0% | 46.1% | - | - |
| oracle-coarse8@nedo:shipped | 06-10 | 180 | 27.8% | 0.0% | 0.0% | 27.8% | - | - |
| oracle-coarse8@nedo:shipped | 11-20 | 360 | 23.6% | 0.0% | 0.0% | 23.6% | - | - |
| plbfgs10 | 21+ | 14570 | 9.2% | 0.0% | 0.5% | 8.7% | - | - |
| plbfgs10 | 01-05 | 270 | 9.3% | 0.0% | 0.0% | 9.3% | - | - |
| plbfgs10 | 06-10 | 270 | 11.9% | 0.0% | 0.0% | 11.9% | - | - |
| plbfgs10 | 11-20 | 540 | 9.1% | 0.0% | 0.0% | 9.1% | - | - |
| pncg | 21+ | 13330 | 9.6% | 0.0% | 0.0% | 9.6% | - | - |
| pncg | 01-05 | 270 | 18.1% | 0.0% | 0.0% | 18.1% | - | - |
| pncg | 06-10 | 270 | 12.6% | 0.0% | 0.0% | 12.6% | - | - |
| pncg | 11-20 | 540 | 7.4% | 0.0% | 0.0% | 7.4% | - | - |
