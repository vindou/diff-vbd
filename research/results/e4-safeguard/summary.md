# Suite summary

Sources: `research/results/e4-safeguard`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

Scenes excluded as invalid: T1-drop_on_sphere-1: starts inside a collider (signed distance -0.0111).

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 11 | 0.0822 | 0.0407 to 0.169 | 0.894 | 0.00706 | 29.1 | 0 | 8.24 |
| nedo:shipped | 10 | 11 | 0.00722 | 0.00173 to 0.0312 | 0.503 | 5.7e-05 | 58.2 | 0 | 11.1 |
| nedo:shipped | 20 | 11 | 0.000246 | 2.54e-05 to 0.00298 | 0.152 | 7.6e-08 | 116 | 0 | 16.2 |
| nedo:shipped | 30 | 11 | 8.37e-06 | 2.13e-07 to 0.000282 | 0.0608 | 3.2e-10 | 174 | 0 | 21.5 |
| safe-halve1@nedo:shipped | 5 | 11 | 0.0794 | 0.0367 to 0.168 | 0.886 | 0.00662 | 34.4 | 0 | 10.2 |
| safe-halve1@nedo:shipped | 10 | 11 | 0.00701 | 0.00157 to 0.0308 | 0.538 | 5.28e-05 | 68.7 | 0 | 15.1 |
| safe-halve1@nedo:shipped | 20 | 11 | 0.00025 | 2.4e-05 to 0.0025 | 0.155 | 7.33e-08 | 137 | 0 | 24.6 |
| safe-halve1@nedo:shipped | 30 | 11 | 1.69e-05 | 7.45e-07 to 0.000388 | 0.0593 | 2.46e-10 | 207 | 0 | 34 |
| safe-halve2@nedo:shipped | 5 | 11 | 0.0815 | 0.0386 to 0.172 | 0.907 | 0.00692 | 31.7 | 0 | 10.4 |
| safe-halve2@nedo:shipped | 10 | 11 | 0.00693 | 0.00154 to 0.0298 | 0.482 | 5.28e-05 | 63.4 | 0 | 15.4 |
| safe-halve2@nedo:shipped | 20 | 11 | 0.000252 | 2.34e-05 to 0.0026 | 0.149 | 7.47e-08 | 127 | 0 | 25.6 |
| safe-halve2@nedo:shipped | 30 | 11 | 1.09e-05 | 4.22e-07 to 0.000353 | 0.0601 | 2.31e-10 | 191 | 0 | 34.8 |
| safe-halve4@nedo:shipped | 5 | 11 | 0.0813 | 0.0395 to 0.162 | 0.894 | 0.00693 | 30.4 | 0 | 9.93 |
| safe-halve4@nedo:shipped | 10 | 11 | 0.00705 | 0.00157 to 0.032 | 0.505 | 5.43e-05 | 60.8 | 0 | 14.4 |
| safe-halve4@nedo:shipped | 20 | 11 | 0.000242 | 2.19e-05 to 0.00265 | 0.157 | 8e-08 | 122 | 0 | 23.9 |
| safe-halve4@nedo:shipped | 30 | 11 | 9.15e-06 | 3.16e-07 to 0.000371 | 0.0599 | 2.25e-10 | 183 | 0 | 33.1 |
| safe-jacobi1@nedo:shipped | 5 | 11 | 0.0749 | 0.0349 to 0.16 | 0.765 | 0.00606 | 35.1 | 0 | 10.4 |
| safe-jacobi1@nedo:shipped | 10 | 11 | 0.00717 | 0.00145 to 0.0316 | 0.583 | 5.58e-05 | 69.5 | 0 | 14.5 |
| safe-jacobi1@nedo:shipped | 20 | 11 | 0.000168 | 9.43e-06 to 0.00215 | 0.157 | 4.77e-08 | 142 | 0 | 23.3 |
| safe-jacobi1@nedo:shipped | 30 | 11 | 6.68e-06 | 1.52e-07 to 0.000296 | 0.0596 | 2.48e-10 | 221 | 0 | 32.3 |
| safe-jacobi2@nedo:shipped | 5 | 11 | 0.0815 | 0.0384 to 0.167 | 0.85 | 0.00707 | 32 | 0 | 10.3 |
| safe-jacobi2@nedo:shipped | 10 | 11 | 0.00713 | 0.00169 to 0.0312 | 0.547 | 5.5e-05 | 64 | 0 | 15.5 |
| safe-jacobi2@nedo:shipped | 20 | 11 | 0.000243 | 2.22e-05 to 0.00281 | 0.151 | 7.17e-08 | 128 | 0 | 25.5 |
| safe-jacobi2@nedo:shipped | 30 | 11 | 8.43e-06 | 2.88e-07 to 0.000252 | 0.0582 | 2.69e-10 | 193 | 0 | 35.2 |
| safe-jacobi4@nedo:shipped | 5 | 11 | 0.0811 | 0.0378 to 0.172 | 0.894 | 0.00687 | 30.5 | 0 | 10.4 |
| safe-jacobi4@nedo:shipped | 10 | 11 | 0.00709 | 0.00158 to 0.0335 | 0.501 | 5.43e-05 | 61 | 0 | 15.3 |
| safe-jacobi4@nedo:shipped | 20 | 11 | 0.00024 | 2.04e-05 to 0.00286 | 0.159 | 7.73e-08 | 122 | 0 | 24.5 |
| safe-jacobi4@nedo:shipped | 30 | 11 | 8.35e-06 | 2.27e-07 to 0.000308 | 0.0605 | 3.66e-10 | 184 | 0 | 33.7 |

### Residual ratio per scene, budget 5

| Scene | nedo:shipped | safe-halve1@nedo:shipped | safe-halve2@nedo:shipped | safe-halve4@nedo:shipped | safe-jacobi1@nedo:shipped | safe-jacobi2@nedo:shipped | safe-jacobi4@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.894 | 0.886 | 0.907 | 0.894 | 0.765 | 0.85 | 0.894 |
| T1-cantilever-1 | 0.155 | 0.151 | 0.151 | 0.151 | 0.155 | 0.155 | 0.155 |
| T1-drop_on_plane-0 | 0.169 | 0.169 | 0.169 | 0.169 | 0.169 | 0.169 | 0.169 |
| T1-drop_on_plane-1 | 0.0116 | 0.0116 | 0.0116 | 0.0116 | 0.0116 | 0.0116 | 0.0116 |
| T1-drop_on_sphere-0 | 0.0118 | 0.0109 | 0.0115 | 0.011 | 0.00723 | 0.0107 | 0.0108 |
| T1-pulled_bar-0 | 0.211 | 0.211 | 0.211 | 0.211 | 0.211 | 0.211 | 0.211 |
| T1-pulled_bar-1 | 0.0384 | 0.0341 | 0.0384 | 0.0384 | 0.0343 | 0.0384 | 0.0384 |
| T1-stacked_bodies-0 | 0.0469 | 0.0417 | 0.0455 | 0.0469 | 0.0379 | 0.0527 | 0.0469 |
| T1-stacked_bodies-1 | 0.054 | 0.0526 | 0.0526 | 0.0526 | 0.051 | 0.051 | 0.051 |
| T1-twisted_bar-0 | 0.121 | 0.121 | 0.121 | 0.121 | 0.121 | 0.121 | 0.121 |
| T1-twisted_bar-1 | 0.145 | 0.145 | 0.145 | 0.145 | 0.145 | 0.145 | 0.145 |

### Residual ratio per scene, budget 10

| Scene | nedo:shipped | safe-halve1@nedo:shipped | safe-halve2@nedo:shipped | safe-halve4@nedo:shipped | safe-jacobi1@nedo:shipped | safe-jacobi2@nedo:shipped | safe-jacobi4@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.503 | 0.538 | 0.482 | 0.505 | 0.583 | 0.547 | 0.501 |
| T1-cantilever-1 | 0.0944 | 0.0925 | 0.0931 | 0.0929 | 0.095 | 0.0954 | 0.0938 |
| T1-drop_on_plane-0 | 0.0262 | 0.0244 | 0.0244 | 0.0257 | 0.0258 | 0.0258 | 0.0261 |
| T1-drop_on_plane-1 | 0.000168 | 0.000168 | 0.000168 | 0.000168 | 0.000168 | 0.000168 | 0.000168 |
| T1-drop_on_sphere-0 | 0.000165 | 0.000165 | 0.000165 | 0.000165 | 0.000165 | 0.000165 | 0.000165 |
| T1-pulled_bar-0 | 0.0592 | 0.0592 | 0.0592 | 0.0592 | 0.0592 | 0.0592 | 0.0592 |
| T1-pulled_bar-1 | 0.0009 | 0.0009 | 0.0009 | 0.0009 | 0.0009 | 0.0009 | 0.0009 |
| T1-stacked_bodies-0 | 0.00201 | 0.00161 | 0.0016 | 0.00159 | 0.00159 | 0.0016 | 0.0016 |
| T1-stacked_bodies-1 | 0.00241 | 0.00232 | 0.00232 | 0.00232 | 0.00243 | 0.00243 | 0.00243 |
| T1-twisted_bar-0 | 0.00563 | 0.00567 | 0.00565 | 0.00565 | 0.00566 | 0.00564 | 0.00565 |
| T1-twisted_bar-1 | 0.0556 | 0.0527 | 0.0527 | 0.0572 | 0.0556 | 0.0556 | 0.0571 |

### Residual ratio per scene, budget 20

| Scene | nedo:shipped | safe-halve1@nedo:shipped | safe-halve2@nedo:shipped | safe-halve4@nedo:shipped | safe-jacobi1@nedo:shipped | safe-jacobi2@nedo:shipped | safe-jacobi4@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.152 | 0.155 | 0.149 | 0.157 | 0.157 | 0.151 | 0.159 |
| T1-cantilever-1 | 0.0733 | 0.0732 | 0.071 | 0.0719 | 0.0789 | 0.0796 | 0.0793 |
| T1-drop_on_plane-0 | 0.00121 | 0.0012 | 0.00121 | 0.00121 | 0.00123 | 0.00125 | 0.0012 |
| T1-drop_on_plane-1 | 2.06e-06 | 1.81e-06 | 2.26e-06 | 2.26e-06 | 5.85e-08 | 2.06e-06 | 1.93e-06 |
| T1-drop_on_sphere-0 | 1.29e-06 | 1.19e-06 | 1.15e-06 | 1.11e-06 | 5.73e-07 | 9.62e-07 | 1.05e-06 |
| T1-pulled_bar-0 | 0.0032 | 0.00346 | 0.00341 | 0.00319 | 0.00322 | 0.00322 | 0.00319 |
| T1-pulled_bar-1 | 7.33e-06 | 7.39e-06 | 7.43e-06 | 7.21e-06 | 7.27e-06 | 7.56e-06 | 7.75e-06 |
| T1-stacked_bodies-0 | 1.67e-05 | 1.57e-05 | 1.58e-05 | 1.45e-05 | 1.53e-05 | 1.61e-05 | 1.52e-05 |
| T1-stacked_bodies-1 | 1.42e-05 | 1.76e-05 | 1.7e-05 | 1.4e-05 | 1.51e-05 | 1.39e-05 | 1.3e-05 |
| T1-twisted_bar-0 | 5.77e-05 | 6.42e-05 | 6.04e-05 | 5.95e-05 | 6.04e-05 | 5.95e-05 | 5.88e-05 |
| T1-twisted_bar-1 | 0.0171 | 0.0181 | 0.0188 | 0.0177 | 0.0177 | 0.0177 | 0.0174 |

### Residual ratio per scene, budget 30

| Scene | nedo:shipped | safe-halve1@nedo:shipped | safe-halve2@nedo:shipped | safe-halve4@nedo:shipped | safe-jacobi1@nedo:shipped | safe-jacobi2@nedo:shipped | safe-jacobi4@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.0534 | 0.0514 | 0.0501 | 0.0486 | 0.0503 | 0.0513 | 0.0567 |
| T1-cantilever-1 | 0.0608 | 0.0593 | 0.0601 | 0.0599 | 0.0596 | 0.0582 | 0.0605 |
| T1-drop_on_plane-0 | 8.65e-05 | 8.52e-05 | 8.99e-05 | 8.9e-05 | 8.81e-05 | 9.42e-05 | 8.92e-05 |
| T1-drop_on_plane-1 | 8.96e-09 | 1.88e-08 | 1.31e-08 | 8.31e-09 | 8.44e-10 | 7.16e-09 | 6.81e-09 |
| T1-drop_on_sphere-0 | 5.31e-09 | 1.42e-08 | 6.22e-09 | 5.61e-09 | 6.31e-10 | 3.37e-09 | 3.75e-09 |
| T1-pulled_bar-0 | 0.000227 | 0.000337 | 0.000269 | 0.000277 | 0.000313 | 0.000268 | 0.000254 |
| T1-pulled_bar-1 | 4.12e-08 | 4.55e-08 | 4.34e-08 | 3.95e-08 | 4.26e-08 | 3.91e-08 | 3.89e-08 |
| T1-stacked_bodies-0 | 1.67e-07 | 1.12e-06 | 3.59e-07 | 2.36e-07 | 3.04e-07 | 2.36e-07 | 2.21e-07 |
| T1-stacked_bodies-1 | 9.69e-08 | 2.29e-06 | 3.79e-07 | 1.76e-07 | 2.87e-07 | 1.44e-07 | 1.29e-07 |
| T1-twisted_bar-0 | 8.29e-07 | 1.32e-06 | 8.59e-07 | 7.97e-07 | 8.48e-07 | 7.38e-07 | 7.35e-07 |
| T1-twisted_bar-1 | 0.00843 | 0.00885 | 0.00853 | 0.0086 | 0.00851 | 0.00861 | 0.00848 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 30 | 0.01 | 80% | 14 | 81.4 |
| nedo:shipped | 30 | 0.0001 | 61% | 20 | 116 |
| nedo:shipped | 30 | 1e-06 | 48% | 26 | 151 |
| safe-halve1@nedo:shipped | 30 | 0.01 | 80% | 14 | 96.7 |
| safe-halve1@nedo:shipped | 30 | 0.0001 | 61% | 21 | 144 |
| safe-halve1@nedo:shipped | 30 | 1e-06 | 37% | 25 | 172 |
| safe-halve2@nedo:shipped | 30 | 0.01 | 80% | 14 | 88.8 |
| safe-halve2@nedo:shipped | 30 | 0.0001 | 61% | 20 | 127 |
| safe-halve2@nedo:shipped | 30 | 1e-06 | 42% | 26 | 165 |
| safe-halve4@nedo:shipped | 30 | 0.01 | 80% | 14 | 85.6 |
| safe-halve4@nedo:shipped | 30 | 0.0001 | 62% | 20 | 122 |
| safe-halve4@nedo:shipped | 30 | 1e-06 | 45% | 26 | 158 |
| safe-jacobi1@nedo:shipped | 30 | 0.01 | 80% | 14 | 96.1 |
| safe-jacobi1@nedo:shipped | 30 | 0.0001 | 60% | 20 | 137 |
| safe-jacobi1@nedo:shipped | 30 | 1e-06 | 45% | 26 | 179 |
| safe-jacobi2@nedo:shipped | 30 | 0.01 | 80% | 14 | 88.8 |
| safe-jacobi2@nedo:shipped | 30 | 0.0001 | 61% | 20 | 127 |
| safe-jacobi2@nedo:shipped | 30 | 1e-06 | 45% | 26 | 165 |
| safe-jacobi4@nedo:shipped | 30 | 0.01 | 80% | 14 | 85.6 |
| safe-jacobi4@nedo:shipped | 30 | 0.0001 | 61% | 20 | 122 |
| safe-jacobi4@nedo:shipped | 30 | 1e-06 | 46% | 26 | 159 |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 1100 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| nedo:shipped | 10 | 2200 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| nedo:shipped | 20 | 4400 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| nedo:shipped | 30 | 6600 | 3.3% | 0.0% | 0.0% | 3.3% | - | - |
| safe-halve1@nedo:shipped | 5 | 1100 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-halve1@nedo:shipped | 10 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-halve1@nedo:shipped | 20 | 4400 | 0.1% | 0.0% | 0.0% | 0.1% | - | - |
| safe-halve1@nedo:shipped | 30 | 6600 | 1.2% | 0.0% | 0.0% | 1.2% | - | - |
| safe-halve2@nedo:shipped | 5 | 1100 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| safe-halve2@nedo:shipped | 10 | 2200 | 0.2% | 0.0% | 0.0% | 0.2% | - | - |
| safe-halve2@nedo:shipped | 20 | 4400 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| safe-halve2@nedo:shipped | 30 | 6600 | 2.5% | 0.0% | 0.0% | 2.5% | - | - |
| safe-halve4@nedo:shipped | 5 | 1100 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| safe-halve4@nedo:shipped | 10 | 2200 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
| safe-halve4@nedo:shipped | 20 | 4400 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| safe-halve4@nedo:shipped | 30 | 6600 | 2.8% | 0.0% | 0.0% | 2.8% | - | - |
| safe-jacobi1@nedo:shipped | 5 | 1100 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-jacobi1@nedo:shipped | 10 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-jacobi1@nedo:shipped | 20 | 4400 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
| safe-jacobi1@nedo:shipped | 30 | 6600 | 2.2% | 0.0% | 0.0% | 2.2% | - | - |
| safe-jacobi2@nedo:shipped | 5 | 1100 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| safe-jacobi2@nedo:shipped | 10 | 2200 | 0.2% | 0.0% | 0.0% | 0.2% | - | - |
| safe-jacobi2@nedo:shipped | 20 | 4400 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| safe-jacobi2@nedo:shipped | 30 | 6600 | 3.0% | 0.0% | 0.0% | 3.0% | - | - |
| safe-jacobi4@nedo:shipped | 5 | 1100 | 0.8% | 0.0% | 0.0% | 0.8% | - | - |
| safe-jacobi4@nedo:shipped | 10 | 2200 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| safe-jacobi4@nedo:shipped | 20 | 4400 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| safe-jacobi4@nedo:shipped | 30 | 6600 | 3.1% | 0.0% | 0.0% | 3.1% | - | - |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | T1 | 14300 | 2.1% | 0.0% | 0.0% | 2.1% | - | - |
| safe-halve1@nedo:shipped | T1 | 14300 | 0.6% | 0.0% | 0.0% | 0.6% | - | - |
| safe-halve2@nedo:shipped | T1 | 14300 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| safe-halve4@nedo:shipped | T1 | 14300 | 1.6% | 0.0% | 0.0% | 1.6% | - | - |
| safe-jacobi1@nedo:shipped | T1 | 14300 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| safe-jacobi2@nedo:shipped | T1 | 14300 | 1.7% | 0.0% | 0.0% | 1.7% | - | - |
| safe-jacobi4@nedo:shipped | T1 | 14300 | 1.9% | 0.0% | 0.0% | 1.9% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 21+ | 2200 | 7.9% | 0.0% | 0.0% | 7.9% | - | - |
| nedo:shipped | 01-05 | 4400 | 1.6% | 0.0% | 0.0% | 1.6% | - | - |
| nedo:shipped | 06-10 | 3300 | 1.2% | 0.0% | 0.0% | 1.2% | - | - |
| nedo:shipped | 11-20 | 4400 | 0.3% | 0.0% | 0.0% | 0.3% | - | - |
| safe-halve1@nedo:shipped | 21+ | 2200 | 3.5% | 0.0% | 0.0% | 3.5% | - | - |
| safe-halve1@nedo:shipped | 01-05 | 4400 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-halve1@nedo:shipped | 06-10 | 3300 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-halve1@nedo:shipped | 11-20 | 4400 | 0.1% | 0.0% | 0.0% | 0.1% | - | - |
| safe-halve2@nedo:shipped | 21+ | 2200 | 6.3% | 0.0% | 0.0% | 6.3% | - | - |
| safe-halve2@nedo:shipped | 01-05 | 4400 | 0.6% | 0.0% | 0.0% | 0.6% | - | - |
| safe-halve2@nedo:shipped | 06-10 | 3300 | 0.8% | 0.0% | 0.0% | 0.8% | - | - |
| safe-halve2@nedo:shipped | 11-20 | 4400 | 0.3% | 0.0% | 0.0% | 0.3% | - | - |
| safe-halve4@nedo:shipped | 21+ | 2200 | 6.9% | 0.0% | 0.0% | 6.9% | - | - |
| safe-halve4@nedo:shipped | 01-05 | 4400 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| safe-halve4@nedo:shipped | 06-10 | 3300 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| safe-halve4@nedo:shipped | 11-20 | 4400 | 0.3% | 0.0% | 0.0% | 0.3% | - | - |
| safe-jacobi1@nedo:shipped | 21+ | 2200 | 6.3% | 0.0% | 0.0% | 6.3% | - | - |
| safe-jacobi1@nedo:shipped | 01-05 | 4400 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-jacobi1@nedo:shipped | 06-10 | 3300 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| safe-jacobi1@nedo:shipped | 11-20 | 4400 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| safe-jacobi2@nedo:shipped | 21+ | 2200 | 7.0% | 0.0% | 0.0% | 7.0% | - | - |
| safe-jacobi2@nedo:shipped | 01-05 | 4400 | 0.6% | 0.0% | 0.0% | 0.6% | - | - |
| safe-jacobi2@nedo:shipped | 06-10 | 3300 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| safe-jacobi2@nedo:shipped | 11-20 | 4400 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
| safe-jacobi4@nedo:shipped | 21+ | 2200 | 7.4% | 0.0% | 0.0% | 7.4% | - | - |
| safe-jacobi4@nedo:shipped | 01-05 | 4400 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| safe-jacobi4@nedo:shipped | 06-10 | 3300 | 1.5% | 0.0% | 0.0% | 1.5% | - | - |
| safe-jacobi4@nedo:shipped | 11-20 | 4400 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
