# Suite summary

Sources: `research/results/e2-anatomy`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

Scenes excluded as invalid: T1-drop_on_sphere-1: starts inside a collider (signed distance -0.0111).

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 49 | 0.767 | 0.315 to 2.75 | 3.32e+08 | 0.463 | 29.1 | 0 | 29.7 |
| nedo:shipped | 10 | 49 | 0.136 | 0.0719 to 0.237 | 2.48 | 0.023 | 58.2 | 0 | 33.7 |
| nedo:shipped | 20 | 49 | 0.0379 | 0.0133 to 0.0935 | 2.55 | 0.00153 | 116 | 0 | 53.2 |
| nedo:shipped | 30 | 49 | 0.00983 | 0.00213 to 0.0354 | 2.46 | 0.00016 | 174 | 0 | 54.2 |

### Tier T1

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 11 | 0.0822 | 0.0395 to 0.161 | 0.894 | 0.00706 | 29.1 | - | 29.7 |
| nedo:shipped | 10 | 11 | 0.0073 | 0.00173 to 0.0338 | 0.525 | 5.69e-05 | 58.2 | - | 33.7 |
| nedo:shipped | 20 | 11 | 0.000246 | 2.31e-05 to 0.00283 | 0.16 | 6.36e-08 | 116 | - | 53.2 |
| nedo:shipped | 30 | 11 | 8.53e-06 | 2.87e-07 to 0.000318 | 0.0633 | 2.62e-10 | 174 | - | 54.2 |

### Tier T2

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 9 | 17.1 | 0.423 to 2.96e+03 | 3.32e+08 | 29.7 | 29.1 | - | 29.7 |
| nedo:shipped | 10 | 9 | 0.361 | 0.193 to 0.675 | 2.48 | 0.138 | 58.2 | - | 33.7 |
| nedo:shipped | 20 | 9 | 0.208 | 0.0938 to 0.463 | 2.55 | 0.0453 | 116 | - | 53.2 |
| nedo:shipped | 30 | 9 | 0.124 | 0.0453 to 0.342 | 2.46 | 0.0188 | 174 | - | 54.2 |

### Tier T3

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 25 | 0.667 | 0.324 to 2.08 | 1.97e+05 | 0.644 | 29.1 | - | 29.7 |
| nedo:shipped | 10 | 25 | 0.291 | 0.225 to 0.366 | 1 | 0.129 | 58.2 | - | 33.7 |
| nedo:shipped | 20 | 25 | 0.156 | 0.102 to 0.217 | 0.541 | 0.0269 | 116 | - | 53.2 |
| nedo:shipped | 30 | 25 | 0.0663 | 0.0374 to 0.105 | 0.368 | 0.00628 | 174 | - | 54.2 |

### Tier T4

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 4 | 0.786 | 0.546 to 1.1 | 1.16 | 0.498 | 29.1 | - | 29.7 |
| nedo:shipped | 10 | 4 | 0.417 | 0.274 to 0.554 | 0.595 | 0.124 | 58.2 | - | 33.7 |
| nedo:shipped | 20 | 4 | 0.124 | 0.0876 to 0.176 | 0.213 | 0.0142 | 116 | - | 53.2 |
| nedo:shipped | 30 | 4 | 0.0562 | 0.0383 to 0.092 | 0.115 | 0.0032 | 174 | - | 54.2 |

### Residual ratio per scene, budget 5

| Scene | nedo:shipped |
|---|---:|
| T1-cantilever-0 | 0.894 |
| T1-cantilever-1 | 0.155 |
| T1-drop_on_plane-0 | 0.169 |
| T1-drop_on_plane-1 | 0.0116 |
| T1-drop_on_sphere-0 | 0.0118 |
| T1-pulled_bar-0 | 0.211 |
| T1-pulled_bar-1 | 0.0384 |
| T1-stacked_bodies-0 | 0.0469 |
| T1-stacked_bodies-1 | 0.054 |
| T1-twisted_bar-0 | 0.121 |
| T1-twisted_bar-1 | 0.145 |
| T2-cantilever-k16 | 1.03 |
| T2-cantilever-k4 | 0.342 |
| T2-cantilever-k8 | 0.628 |
| T2-drop-n10 | 3.46e+04 |
| T2-drop-n20 | 1.43 |
| T2-drop-n40 | 3.32e+08 |
| T2-twist-k16 | 0.689 |
| T2-twist-k4 | 0.153 |
| T2-twist-k8 | 0.331 |
| T3-cantilever-dt30 | 0.317 |
| T3-cantilever-graded10 | 0.378 |
| T3-cantilever-mass100 | 0.352 |
| T3-cantilever-poisson0.45 | 0.197 |
| T3-cantilever-poisson0.49 | 0.105 |
| T3-cantilever-poisson0.499 | 0.0722 |
| T3-cantilever-rot-none | 0.325 |
| T3-cantilever-rot0 | 0.396 |
| T3-cantilever-rot1 | 0.377 |
| T3-cantilever-rot2 | 0.389 |
| T3-cantilever-rot3 | 0.468 |
| T3-cantilever-rot4 | 0.355 |
| T3-cantilever-rot5 | 0.369 |
| T3-cantilever-rot6 | 0.36 |
| T3-cantilever-rot7 | 0.423 |
| T3-cantilever-rot8 | 0.37 |
| T3-cantilever-rot9 | 0.411 |
| T3-cantilever-units | 0.325 |
| T3-drop-dt30 | 0.631 |
| T3-drop-poisson0.45 | 1.13 |
| T3-drop-poisson0.49 | 1.97e+05 |
| T3-drop-poisson0.499 | 1.24 |
| T3-long-cantilever | 0.422 |
| T3-long-freefall | 1.46 |
| T3-long-rest | 0.679 |
| T4-bowl | 1.16 |
| T4-pile20 | 0.44 |
| T4-stack10 | 1.04 |
| T4-stack3 | 0.718 |

### Residual ratio per scene, budget 10

| Scene | nedo:shipped |
|---|---:|
| T1-cantilever-0 | 0.525 |
| T1-cantilever-1 | 0.097 |
| T1-drop_on_plane-0 | 0.0262 |
| T1-drop_on_plane-1 | 0.000168 |
| T1-drop_on_sphere-0 | 0.000165 |
| T1-pulled_bar-0 | 0.0592 |
| T1-pulled_bar-1 | 0.0009 |
| T1-stacked_bodies-0 | 0.00213 |
| T1-stacked_bodies-1 | 0.00238 |
| T1-twisted_bar-0 | 0.00562 |
| T1-twisted_bar-1 | 0.0556 |
| T2-cantilever-k16 | 0.564 |
| T2-cantilever-k4 | 0.309 |
| T2-cantilever-k8 | 0.371 |
| T2-drop-n10 | 0.322 |
| T2-drop-n20 | 0.929 |
| T2-drop-n40 | 2.48 |
| T2-twist-k16 | 0.281 |
| T2-twist-k4 | 0.0888 |
| T2-twist-k8 | 0.0876 |
| T3-cantilever-dt30 | 0.301 |
| T3-cantilever-graded10 | 0.329 |
| T3-cantilever-mass100 | 0.0562 |
| T3-cantilever-poisson0.45 | 0.161 |
| T3-cantilever-poisson0.49 | 0.107 |
| T3-cantilever-poisson0.499 | 0.0665 |
| T3-cantilever-rot-none | 0.308 |
| T3-cantilever-rot0 | 0.284 |
| T3-cantilever-rot1 | 0.33 |
| T3-cantilever-rot2 | 0.3 |
| T3-cantilever-rot3 | 0.318 |
| T3-cantilever-rot4 | 0.337 |
| T3-cantilever-rot5 | 0.287 |
| T3-cantilever-rot6 | 0.293 |
| T3-cantilever-rot7 | 0.329 |
| T3-cantilever-rot8 | 0.33 |
| T3-cantilever-rot9 | 0.318 |
| T3-cantilever-units | 0.308 |
| T3-drop-dt30 | 0.3 |
| T3-drop-poisson0.45 | 0.6 |
| T3-drop-poisson0.49 | 0.883 |
| T3-drop-poisson0.499 | 0.432 |
| T3-long-cantilever | 0.428 |
| T3-long-freefall | 1 |
| T3-long-rest | 0.245 |
| T4-bowl | 0.595 |
| T4-pile20 | 0.223 |
| T4-stack10 | 0.511 |
| T4-stack3 | 0.446 |

### Residual ratio per scene, budget 20

| Scene | nedo:shipped |
|---|---:|
| T1-cantilever-0 | 0.16 |
| T1-cantilever-1 | 0.071 |
| T1-drop_on_plane-0 | 0.00121 |
| T1-drop_on_plane-1 | 2.09e-06 |
| T1-drop_on_sphere-0 | 1.44e-06 |
| T1-pulled_bar-0 | 0.00328 |
| T1-pulled_bar-1 | 7.33e-06 |
| T1-stacked_bodies-0 | 1.45e-05 |
| T1-stacked_bodies-1 | 1.39e-05 |
| T1-twisted_bar-0 | 5.94e-05 |
| T1-twisted_bar-1 | 0.0167 |
| T2-cantilever-k16 | 0.415 |
| T2-cantilever-k4 | 0.212 |
| T2-cantilever-k8 | 0.385 |
| T2-drop-n10 | 0.0637 |
| T2-drop-n20 | 0.571 |
| T2-drop-n40 | 2.55 |
| T2-twist-k16 | 0.0956 |
| T2-twist-k4 | 0.0361 |
| T2-twist-k8 | 0.068 |
| T3-cantilever-dt30 | 0.282 |
| T3-cantilever-graded10 | 0.206 |
| T3-cantilever-mass100 | 0.00399 |
| T3-cantilever-poisson0.45 | 0.155 |
| T3-cantilever-poisson0.49 | 0.0655 |
| T3-cantilever-poisson0.499 | 0.0836 |
| T3-cantilever-rot-none | 0.2 |
| T3-cantilever-rot0 | 0.232 |
| T3-cantilever-rot1 | 0.227 |
| T3-cantilever-rot2 | 0.22 |
| T3-cantilever-rot3 | 0.205 |
| T3-cantilever-rot4 | 0.217 |
| T3-cantilever-rot5 | 0.213 |
| T3-cantilever-rot6 | 0.21 |
| T3-cantilever-rot7 | 0.205 |
| T3-cantilever-rot8 | 0.207 |
| T3-cantilever-rot9 | 0.225 |
| T3-cantilever-units | 0.197 |
| T3-drop-dt30 | 0.112 |
| T3-drop-poisson0.45 | 0.183 |
| T3-drop-poisson0.49 | 0.541 |
| T3-drop-poisson0.499 | 0.451 |
| T3-long-cantilever | 0.325 |
| T3-long-freefall | 0.072 |
| T3-long-rest | 0.0336 |
| T4-bowl | 0.213 |
| T4-pile20 | 0.0777 |
| T4-stack10 | 0.146 |
| T4-stack3 | 0.0988 |

### Residual ratio per scene, budget 30

| Scene | nedo:shipped |
|---|---:|
| T1-cantilever-0 | 0.054 |
| T1-cantilever-1 | 0.0633 |
| T1-drop_on_plane-0 | 9.54e-05 |
| T1-drop_on_plane-1 | 8.79e-09 |
| T1-drop_on_sphere-0 | 5.11e-09 |
| T1-pulled_bar-0 | 0.000248 |
| T1-pulled_bar-1 | 4.07e-08 |
| T1-stacked_bodies-0 | 1.81e-07 |
| T1-stacked_bodies-1 | 1.05e-07 |
| T1-twisted_bar-0 | 7.06e-07 |
| T1-twisted_bar-1 | 0.00882 |
| T2-cantilever-k16 | 0.411 |
| T2-cantilever-k4 | 0.0775 |
| T2-cantilever-k8 | 0.274 |
| T2-drop-n10 | 0.0209 |
| T2-drop-n20 | 0.35 |
| T2-drop-n40 | 2.46 |
| T2-twist-k16 | 0.0654 |
| T2-twist-k4 | 0.014 |
| T2-twist-k8 | 0.0493 |
| T3-cantilever-dt30 | 0.206 |
| T3-cantilever-graded10 | 0.0999 |
| T3-cantilever-mass100 | 0.000407 |
| T3-cantilever-poisson0.45 | 0.109 |
| T3-cantilever-poisson0.49 | 0.063 |
| T3-cantilever-poisson0.499 | 0.0979 |
| T3-cantilever-rot-none | 0.0745 |
| T3-cantilever-rot0 | 0.0938 |
| T3-cantilever-rot1 | 0.0935 |
| T3-cantilever-rot2 | 0.0875 |
| T3-cantilever-rot3 | 0.094 |
| T3-cantilever-rot4 | 0.0956 |
| T3-cantilever-rot5 | 0.0845 |
| T3-cantilever-rot6 | 0.0868 |
| T3-cantilever-rot7 | 0.0855 |
| T3-cantilever-rot8 | 0.0989 |
| T3-cantilever-rot9 | 0.106 |
| T3-cantilever-units | 0.0754 |
| T3-drop-dt30 | 0.0521 |
| T3-drop-poisson0.45 | 0.0626 |
| T3-drop-poisson0.49 | 0.273 |
| T3-drop-poisson0.499 | 0.368 |
| T3-long-cantilever | 0.138 |
| T3-long-freefall | 0.00793 |
| T3-long-rest | 0.0066 |
| T4-bowl | 0.115 |
| T4-pile20 | 0.0343 |
| T4-stack10 | 0.0534 |
| T4-stack3 | 0.0475 |

### Timesteps the initial guess already solves

Left out of every other table. The guess's residual is under 1e-6 of the residual at the previous position, so the solve has nothing to do. 'Residual put back' is the solver's final residual over the residual at the previous position: 1 means the solve undid the whole prediction, 1e-6 or less means it left the solution alone.

| Method | Budget | Timesteps | Residual put back (geomean) | Worst |
|---|---:|---:|---:|---:|
| nedo:shipped | 5 | 65 | 0.282 | 1.42e+08 |
| nedo:shipped | 10 | 65 | 0.00724 | 22.4 |
| nedo:shipped | 20 | 65 | 6.4e-09 | 4.86 |
| nedo:shipped | 30 | 65 | 8.27e-10 | 1.41 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 30 | 0.01 | 28% | 16 | 93 |
| nedo:shipped | 30 | 0.0001 | 13% | 20 | 116 |
| nedo:shipped | 30 | 1e-06 | 10% | 26 | 151 |

### Growth with mesh size (T2 ladders)

Median iterations to the tolerance at each mesh size, and the fitted exponent p in iterations ~ vertices^p. A mesh-independent method has p = 0; CG on elasticity has p near 1/3. A size where under half the timesteps reached the tolerance shows as '>budget' and is left out of the fit.

| Method | Family | Tolerance | Iterations by vertex count | Exponent |
|---|---|---:|---|---:|
| nedo:shipped | T2-cantilever | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| nedo:shipped | T2-cantilever | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |
| nedo:shipped | T2-drop | 0.0001 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| nedo:shipped | T2-drop | 0.01 | 1000: >budget; 8000: >budget; 64000: >budget | - |
| nedo:shipped | T2-twist | 0.0001 | 825: >budget; 5265: >budget; 37281: >budget | - |
| nedo:shipped | T2-twist | 0.01 | 825: >budget; 5265: >budget; 37281: >budget | - |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 5200 | 4.4% | 0.9% | 0.3% | 3.1% | 11.3% | 20.7% |
| nedo:shipped | 10 | 10400 | 1.8% | 0.2% | 0.2% | 1.4% | 7.3% | 9.4% |
| nedo:shipped | 20 | 20800 | 2.7% | 0.0% | 0.1% | 2.6% | 5.7% | 10.1% |
| nedo:shipped | 30 | 31200 | 3.1% | 0.0% | 0.1% | 2.9% | 6.0% | 10.7% |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | T1 | 14300 | 2.0% | 0.0% | 0.0% | 2.0% | 6.0% | 14.6% |
| nedo:shipped | T2 | 11700 | 1.9% | 0.2% | 0.7% | 0.9% | 5.9% | 13.1% |
| nedo:shipped | T3 | 36400 | 3.7% | 0.2% | 0.0% | 3.5% | 5.8% | 9.3% |
| nedo:shipped | T4 | 5200 | 2.0% | 0.1% | 0.1% | 1.9% | 14.6% | 9.4% |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 21+ | 10400 | 3.3% | 0.0% | 0.2% | 3.2% | 7.0% | 6.8% |
| nedo:shipped | 01-05 | 20800 | 4.4% | 0.4% | 0.3% | 3.7% | 11.2% | 21.5% |
| nedo:shipped | 06-10 | 15600 | 1.6% | 0.0% | 0.1% | 1.5% | 4.1% | 7.6% |
| nedo:shipped | 11-20 | 20800 | 2.1% | 0.0% | 0.0% | 2.0% | 3.4% | 5.5% |
