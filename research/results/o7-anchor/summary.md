# Suite summary

Sources: `research/results/o7-anchor`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

Scenes excluded as invalid: T1-drop_on_sphere-1: starts inside a collider (signed distance -0.0111).

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 15 | 0.15 | 0.0722 to 0.317 | 1.16 | 0.022 | 29.1 | 0 | 8.95 |
| nedo:shipped | 10 | 15 | 0.0212 | 0.0049 to 0.084 | 0.611 | 0.00044 | 58.2 | 0 | 11.7 |
| nedo:shipped | 20 | 15 | 0.00132 | 0.00013 to 0.0125 | 0.203 | 2.07e-06 | 116 | 0 | 17.1 |
| nedo:shipped | 30 | 15 | 8.99e-05 | 3.88e-06 to 0.00201 | 0.119 | 2.47e-08 | 174 | 0 | 23.2 |
| nedo:shipped[anchor=always] | 5 | 15 | 0.149 | 0.0681 to 0.307 | 1.1 | 0.0233 | 29.1 | 0 | 8.5 |
| nedo:shipped[anchor=always] | 10 | 15 | 0.0213 | 0.00476 to 0.0852 | 0.598 | 0.000443 | 58.2 | 0 | 11.7 |
| nedo:shipped[anchor=always] | 20 | 15 | 0.0013 | 0.000132 to 0.0118 | 0.193 | 2.02e-06 | 116 | 0 | 17.2 |
| nedo:shipped[anchor=always] | 30 | 15 | 8.59e-05 | 3.26e-06 to 0.00219 | 0.0968 | 1.6e-08 | 174 | 0 | 22.7 |
| pncg | 5 | 15 | 0.0492 | 0.00465 to 0.248 | 1.02 | 0.00308 | 52.6 | 0 | 11.5 |
| pncg | 10 | 15 | 0.00352 | 4.92e-05 to 0.0826 | 0.584 | 8.1e-05 | 105 | 0 | 14.9 |
| pncg | 20 | 15 | 0.000161 | 8.2e-07 to 0.0119 | 0.468 | 1.43e-06 | 211 | 0 | 22.2 |
| pncg | 30 | 15 | 1.82e-05 | 8.84e-08 to 0.00244 | 0.299 | 1.09e-07 | 316 | 0 | 29.5 |
| pncg[anchor=always] | 5 | 15 | 0.0489 | 0.00501 to 0.254 | 1.02 | 0.00306 | 52.6 | 0 | 11.2 |
| pncg[anchor=always] | 10 | 15 | 0.00349 | 4.59e-05 to 0.0922 | 0.584 | 8.06e-05 | 105 | 0 | 14.5 |
| pncg[anchor=always] | 20 | 15 | 0.000161 | 8.23e-07 to 0.0105 | 0.424 | 1.27e-06 | 211 | 0 | 22.2 |
| pncg[anchor=always] | 30 | 15 | 1.77e-05 | 1.21e-07 to 0.00227 | 0.249 | 1.11e-07 | 316 | 0 | 30 |

### Tier T1

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 11 | 0.0822 | 0.0398 to 0.172 | 0.894 | 0.00706 | 29.1 | - | 8.95 |
| nedo:shipped | 10 | 11 | 0.00722 | 0.00153 to 0.0321 | 0.506 | 5.72e-05 | 58.2 | - | 11.7 |
| nedo:shipped | 20 | 11 | 0.000248 | 2.36e-05 to 0.00308 | 0.151 | 8.23e-08 | 116 | - | 17.1 |
| nedo:shipped | 30 | 11 | 8.77e-06 | 2.8e-07 to 0.000344 | 0.062 | 3.45e-10 | 174 | - | 23.2 |
| nedo:shipped[anchor=always] | 5 | 11 | 0.0822 | 0.0394 to 0.167 | 0.894 | 0.00706 | 29.1 | - | 8.5 |
| nedo:shipped[anchor=always] | 10 | 11 | 0.00722 | 0.00161 to 0.0322 | 0.5 | 5.72e-05 | 58.2 | - | 11.7 |
| nedo:shipped[anchor=always] | 20 | 11 | 0.000246 | 2.31e-05 to 0.0027 | 0.152 | 8.09e-08 | 116 | - | 17.2 |
| nedo:shipped[anchor=always] | 30 | 11 | 8.6e-06 | 2.44e-07 to 0.000298 | 0.0619 | 2.44e-10 | 174 | - | 22.7 |
| pncg | 5 | 11 | 0.0204 | 0.00125 to 0.163 | 1.02 | 0.000439 | 52.6 | - | 11.5 |
| pncg | 10 | 11 | 0.000623 | 2.94e-06 to 0.0335 | 0.584 | 3.57e-06 | 105 | - | 14.9 |
| pncg | 20 | 11 | 1.05e-05 | 1.94e-08 to 0.00238 | 0.31 | 1.95e-08 | 211 | - | 22.2 |
| pncg | 30 | 11 | 6.44e-07 | 1.42e-09 to 0.000211 | 0.117 | 8.19e-10 | 316 | - | 29.5 |
| pncg[anchor=always] | 5 | 11 | 0.0204 | 0.00131 to 0.161 | 1.02 | 0.000438 | 52.6 | - | 11.2 |
| pncg[anchor=always] | 10 | 11 | 0.000623 | 3.1e-06 to 0.0397 | 0.584 | 3.6e-06 | 105 | - | 14.5 |
| pncg[anchor=always] | 20 | 11 | 1.05e-05 | 2.35e-08 to 0.00218 | 0.31 | 1.7e-08 | 211 | - | 22.2 |
| pncg[anchor=always] | 30 | 11 | 6.44e-07 | 1.26e-09 to 0.000176 | 0.117 | 9.04e-10 | 316 | - | 30 |

### Tier T4

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 4 | 0.788 | 0.547 to 1.1 | 1.16 | 0.496 | 29.1 | - | 8.95 |
| nedo:shipped | 10 | 4 | 0.407 | 0.265 to 0.562 | 0.611 | 0.12 | 58.2 | - | 11.7 |
| nedo:shipped | 20 | 4 | 0.131 | 0.094 to 0.19 | 0.203 | 0.0147 | 116 | - | 17.1 |
| nedo:shipped | 30 | 4 | 0.0542 | 0.0377 to 0.0929 | 0.119 | 0.00309 | 174 | - | 23.2 |
| nedo:shipped[anchor=always] | 5 | 4 | 0.774 | 0.563 to 1.02 | 1.1 | 0.625 | 29.1 | - | 8.5 |
| nedo:shipped[anchor=always] | 10 | 4 | 0.42 | 0.253 to 0.593 | 0.598 | 0.123 | 58.2 | - | 11.7 |
| nedo:shipped[anchor=always] | 20 | 4 | 0.125 | 0.0876 to 0.178 | 0.193 | 0.014 | 116 | - | 17.2 |
| nedo:shipped[anchor=always] | 30 | 4 | 0.0482 | 0.0302 to 0.0777 | 0.0968 | 0.00158 | 174 | - | 22.7 |
| pncg | 5 | 4 | 0.549 | 0.442 to 0.644 | 0.676 | 0.658 | 52.6 | - | 11.5 |
| pncg | 10 | 4 | 0.41 | 0.331 to 0.461 | 0.465 | 0.432 | 105 | - | 14.9 |
| pncg | 20 | 4 | 0.292 | 0.209 to 0.404 | 0.468 | 0.194 | 211 | - | 22.2 |
| pncg | 30 | 4 | 0.179 | 0.111 to 0.289 | 0.299 | 0.0758 | 316 | - | 29.5 |
| pncg[anchor=always] | 5 | 4 | 0.536 | 0.405 to 0.705 | 0.768 | 0.643 | 52.6 | - | 11.2 |
| pncg[anchor=always] | 10 | 4 | 0.4 | 0.301 to 0.498 | 0.51 | 0.416 | 105 | - | 14.5 |
| pncg[anchor=always] | 20 | 4 | 0.292 | 0.205 to 0.412 | 0.424 | 0.178 | 211 | - | 22.2 |
| pncg[anchor=always] | 30 | 4 | 0.161 | 0.0958 to 0.242 | 0.249 | 0.0621 | 316 | - | 30 |

### Residual ratio per scene, budget 5

| Scene | nedo:shipped | nedo:shipped[anchor=always] | pncg | pncg[anchor=always] |
|---|---:|---:|---:|---:|
| T1-cantilever-0 | 0.894 | 0.894 | 1.02 | 1.02 |
| T1-cantilever-1 | 0.155 | 0.155 | 0.147 | 0.147 |
| T1-drop_on_plane-0 | 0.169 | 0.169 | 0.205 | 0.205 |
| T1-drop_on_plane-1 | 0.0116 | 0.0116 | 2.21e-07 | 2.21e-07 |
| T1-drop_on_sphere-0 | 0.0118 | 0.0118 | 0.000153 | 0.000153 |
| T1-pulled_bar-0 | 0.211 | 0.211 | 0.308 | 0.308 |
| T1-pulled_bar-1 | 0.0384 | 0.0384 | 0.027 | 0.027 |
| T1-stacked_bodies-0 | 0.0469 | 0.0469 | 0.025 | 0.025 |
| T1-stacked_bodies-1 | 0.054 | 0.054 | 0.0482 | 0.0482 |
| T1-twisted_bar-0 | 0.121 | 0.121 | 0.131 | 0.131 |
| T1-twisted_bar-1 | 0.145 | 0.145 | 0.191 | 0.191 |
| T4-bowl | 1.16 | 1.1 | 0.555 | 0.481 |
| T4-pile20 | 0.44 | 0.475 | 0.398 | 0.346 |
| T4-stack10 | 1.05 | 0.939 | 0.676 | 0.768 |
| T4-stack3 | 0.718 | 0.73 | 0.606 | 0.647 |

### Residual ratio per scene, budget 10

| Scene | nedo:shipped | nedo:shipped[anchor=always] | pncg | pncg[anchor=always] |
|---|---:|---:|---:|---:|
| T1-cantilever-0 | 0.506 | 0.5 | 0.584 | 0.584 |
| T1-cantilever-1 | 0.0939 | 0.0945 | 0.104 | 0.104 |
| T1-drop_on_plane-0 | 0.0262 | 0.0262 | 0.0559 | 0.0559 |
| T1-drop_on_plane-1 | 0.000168 | 0.000168 | 1.41e-13 | 1.41e-13 |
| T1-drop_on_sphere-0 | 0.000165 | 0.000165 | 3.07e-08 | 3.07e-08 |
| T1-pulled_bar-0 | 0.0592 | 0.0592 | 0.136 | 0.136 |
| T1-pulled_bar-1 | 0.0009 | 0.0009 | 0.000912 | 0.000912 |
| T1-stacked_bodies-0 | 0.00201 | 0.00202 | 0.00105 | 0.00105 |
| T1-stacked_bodies-1 | 0.0024 | 0.00241 | 0.00259 | 0.00259 |
| T1-twisted_bar-0 | 0.00565 | 0.00564 | 0.0118 | 0.0118 |
| T1-twisted_bar-1 | 0.0556 | 0.0556 | 0.0935 | 0.0935 |
| T4-bowl | 0.611 | 0.598 | 0.465 | 0.404 |
| T4-pile20 | 0.22 | 0.216 | 0.297 | 0.257 |
| T4-stack10 | 0.468 | 0.589 | 0.451 | 0.51 |
| T4-stack3 | 0.439 | 0.411 | 0.455 | 0.486 |

### Residual ratio per scene, budget 20

| Scene | nedo:shipped | nedo:shipped[anchor=always] | pncg | pncg[anchor=always] |
|---|---:|---:|---:|---:|
| T1-cantilever-0 | 0.151 | 0.152 | 0.31 | 0.31 |
| T1-cantilever-1 | 0.0717 | 0.0718 | 0.0707 | 0.0707 |
| T1-drop_on_plane-0 | 0.00123 | 0.00122 | 0.00303 | 0.00303 |
| T1-drop_on_plane-1 | 2.25e-06 | 1.85e-06 | 7.17e-14 | 7.17e-14 |
| T1-drop_on_sphere-0 | 1.41e-06 | 1.39e-06 | 3.96e-14 | 3.98e-14 |
| T1-pulled_bar-0 | 0.00331 | 0.00314 | 0.0222 | 0.0222 |
| T1-pulled_bar-1 | 7.32e-06 | 7.53e-06 | 1.01e-06 | 1.01e-06 |
| T1-stacked_bodies-0 | 1.45e-05 | 1.59e-05 | 1.89e-06 | 1.89e-06 |
| T1-stacked_bodies-1 | 1.36e-05 | 1.39e-05 | 5.16e-06 | 5.16e-06 |
| T1-twisted_bar-0 | 5.87e-05 | 5.95e-05 | 0.000141 | 0.000141 |
| T1-twisted_bar-1 | 0.0183 | 0.0186 | 0.0299 | 0.0299 |
| T4-bowl | 0.203 | 0.193 | 0.468 | 0.424 |
| T4-pile20 | 0.0794 | 0.071 | 0.176 | 0.164 |
| T4-stack10 | 0.156 | 0.164 | 0.349 | 0.4 |
| T4-stack3 | 0.116 | 0.11 | 0.251 | 0.261 |

### Residual ratio per scene, budget 30

| Scene | nedo:shipped | nedo:shipped[anchor=always] | pncg | pncg[anchor=always] |
|---|---:|---:|---:|---:|
| T1-cantilever-0 | 0.0533 | 0.0535 | 0.117 | 0.117 |
| T1-cantilever-1 | 0.062 | 0.0619 | 0.0592 | 0.0592 |
| T1-drop_on_plane-0 | 9.19e-05 | 9.18e-05 | 0.000151 | 0.000151 |
| T1-drop_on_plane-1 | 9.83e-09 | 1.05e-08 | 7.17e-14 | 7.17e-14 |
| T1-drop_on_sphere-0 | 5.15e-09 | 5.11e-09 | 3.78e-14 | 3.79e-14 |
| T1-pulled_bar-0 | 0.000221 | 0.000236 | 0.00321 | 0.00321 |
| T1-pulled_bar-1 | 4.19e-08 | 3.73e-08 | 7.78e-10 | 7.78e-10 |
| T1-stacked_bodies-0 | 2.41e-07 | 1.8e-07 | 3.83e-09 | 3.83e-09 |
| T1-stacked_bodies-1 | 1.05e-07 | 1.05e-07 | 1.06e-08 | 1.06e-08 |
| T1-twisted_bar-0 | 7.92e-07 | 7.96e-07 | 1.69e-06 | 1.69e-06 |
| T1-twisted_bar-1 | 0.0083 | 0.0087 | 0.0163 | 0.0163 |
| T4-bowl | 0.119 | 0.0968 | 0.299 | 0.249 |
| T4-pile20 | 0.035 | 0.0244 | 0.0925 | 0.0862 |
| T4-stack10 | 0.0469 | 0.0568 | 0.278 | 0.236 |
| T4-stack3 | 0.0439 | 0.0403 | 0.134 | 0.131 |

### Timesteps the initial guess already solves

Left out of every other table. The guess's residual is under 1e-6 of the residual at the previous position, so the solve has nothing to do. 'Residual put back' is the solver's final residual over the residual at the previous position: 1 means the solve undid the whole prediction, 1e-6 or less means it left the solution alone.

| Method | Budget | Timesteps | Residual put back (geomean) | Worst |
|---|---:|---:|---:|---:|
| nedo:shipped | 5 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped | 10 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped | 20 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped | 30 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped[anchor=always] | 5 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped[anchor=always] | 10 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped[anchor=always] | 20 | 5 | 3.4e-12 | 1.02e-11 |
| nedo:shipped[anchor=always] | 30 | 5 | 3.4e-12 | 1.02e-11 |
| pncg | 5 | 5 | 1.26e-12 | 4.74e-12 |
| pncg | 10 | 5 | 1.15e-12 | 4.48e-12 |
| pncg | 20 | 5 | 1.12e-12 | 4.44e-12 |
| pncg | 30 | 5 | 1.12e-12 | 4.45e-12 |
| pncg[anchor=always] | 5 | 5 | 1.26e-12 | 4.74e-12 |
| pncg[anchor=always] | 10 | 5 | 1.15e-12 | 4.48e-12 |
| pncg[anchor=always] | 20 | 5 | 1.12e-12 | 4.44e-12 |
| pncg[anchor=always] | 30 | 5 | 1.12e-12 | 4.45e-12 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 30 | 0.01 | 63% | 14 | 81.4 |
| nedo:shipped | 30 | 0.0001 | 46% | 20 | 116 |
| nedo:shipped | 30 | 1e-06 | 33% | 26 | 151 |
| nedo:shipped[anchor=always] | 30 | 0.01 | 62% | 14 | 81.4 |
| nedo:shipped[anchor=always] | 30 | 0.0001 | 45% | 20 | 116 |
| nedo:shipped[anchor=always] | 30 | 1e-06 | 34% | 26 | 151 |
| pncg | 30 | 0.01 | 58% | 8 | 84.2 |
| pncg | 30 | 0.0001 | 42% | 14 | 147 |
| pncg | 30 | 1e-06 | 34% | 20 | 211 |
| pncg[anchor=always] | 30 | 0.01 | 58% | 8 | 84.2 |
| pncg[anchor=always] | 30 | 0.0001 | 42% | 14 | 147 |
| pncg[anchor=always] | 30 | 1e-06 | 34% | 20 | 211 |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 1500 | 3.1% | 0.1% | 0.1% | 3.0% | - | - |
| nedo:shipped | 10 | 3000 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| nedo:shipped | 20 | 6000 | 1.2% | 0.0% | 0.0% | 1.2% | - | - |
| nedo:shipped | 30 | 9000 | 2.6% | 0.0% | 0.0% | 2.6% | - | - |
| nedo:shipped[anchor=always] | 5 | 1500 | 3.2% | 0.0% | 0.1% | 3.1% | - | - |
| nedo:shipped[anchor=always] | 10 | 3000 | 1.3% | 0.0% | 0.0% | 1.3% | - | - |
| nedo:shipped[anchor=always] | 20 | 6000 | 1.2% | 0.0% | 0.0% | 1.2% | - | - |
| nedo:shipped[anchor=always] | 30 | 9000 | 2.8% | 0.0% | 0.0% | 2.8% | - | - |
| pncg | 5 | 1500 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| pncg | 10 | 3000 | 1.9% | 0.0% | 0.0% | 1.8% | - | - |
| pncg | 20 | 6000 | 4.1% | 0.0% | 0.2% | 3.9% | - | - |
| pncg | 30 | 9000 | 6.7% | 0.0% | 0.2% | 6.5% | - | - |
| pncg[anchor=always] | 5 | 1500 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| pncg[anchor=always] | 10 | 3000 | 1.9% | 0.0% | 0.0% | 1.9% | - | - |
| pncg[anchor=always] | 20 | 6000 | 4.0% | 0.0% | 0.1% | 3.9% | - | - |
| pncg[anchor=always] | 30 | 9000 | 6.7% | 0.0% | 0.1% | 6.6% | - | - |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | T1 | 14300 | 2.0% | 0.0% | 0.0% | 2.0% | - | - |
| nedo:shipped | T4 | 5200 | 2.2% | 0.1% | 0.1% | 2.0% | - | - |
| nedo:shipped[anchor=always] | T1 | 14300 | 2.1% | 0.0% | 0.0% | 2.1% | - | - |
| nedo:shipped[anchor=always] | T4 | 5200 | 2.2% | 0.0% | 0.1% | 2.1% | - | - |
| pncg | T1 | 14300 | 4.9% | 0.0% | 0.0% | 4.9% | - | - |
| pncg | T4 | 5200 | 4.2% | 0.0% | 0.6% | 3.5% | - | - |
| pncg[anchor=always] | T1 | 14300 | 4.9% | 0.0% | 0.0% | 4.9% | - | - |
| pncg[anchor=always] | T4 | 5200 | 4.2% | 0.0% | 0.4% | 3.8% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 21+ | 3000 | 5.7% | 0.0% | 0.1% | 5.7% | - | - |
| nedo:shipped | 01-05 | 6000 | 2.7% | 0.1% | 0.1% | 2.6% | - | - |
| nedo:shipped | 06-10 | 4500 | 0.8% | 0.0% | 0.0% | 0.8% | - | - |
| nedo:shipped | 11-20 | 6000 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
| nedo:shipped[anchor=always] | 21+ | 3000 | 6.0% | 0.0% | 0.0% | 6.0% | - | - |
| nedo:shipped[anchor=always] | 01-05 | 6000 | 2.8% | 0.0% | 0.1% | 2.7% | - | - |
| nedo:shipped[anchor=always] | 06-10 | 4500 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| nedo:shipped[anchor=always] | 11-20 | 6000 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| pncg | 21+ | 3000 | 11.7% | 0.0% | 0.2% | 11.5% | - | - |
| pncg | 01-05 | 6000 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| pncg | 06-10 | 4500 | 2.7% | 0.0% | 0.1% | 2.6% | - | - |
| pncg | 11-20 | 6000 | 6.4% | 0.0% | 0.4% | 6.0% | - | - |
| pncg[anchor=always] | 21+ | 3000 | 11.8% | 0.0% | 0.1% | 11.7% | - | - |
| pncg[anchor=always] | 01-05 | 6000 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| pncg[anchor=always] | 06-10 | 4500 | 2.7% | 0.0% | 0.1% | 2.6% | - | - |
| pncg[anchor=always] | 11-20 | 6000 | 6.3% | 0.0% | 0.3% | 6.0% | - | - |
