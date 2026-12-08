# Suite summary

Sources: `research/results/oracles`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

Scenes excluded as invalid: T1-drop_on_sphere-1: starts inside a collider (signed distance -0.0111).

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 11 | 0.0822 | 0.0407 to 0.169 | 0.894 | 0.00706 | 29.1 | 0 | 8.2 |
| nedo:shipped | 10 | 11 | 0.00722 | 0.00173 to 0.0312 | 0.501 | 5.71e-05 | 58.2 | 0 | 10.8 |
| nedo:shipped | 20 | 11 | 0.000243 | 2.46e-05 to 0.00298 | 0.146 | 7.43e-08 | 116 | 0 | 16 |
| oracle-affine@nedo:shipped | 5 | 11 | 0.149 | 0.0428 to 0.618 | 34.1 | 0.0126 | 295 | 0 | 27.4 |
| oracle-affine@nedo:shipped | 10 | 11 | 0.00683 | 0.00162 to 0.0306 | 0.416 | 3.77e-05 | 593 | 0 | 47.9 |
| oracle-affine@nedo:shipped | 20 | 11 | 0.000111 | 8.36e-06 to 0.0015 | 0.0646 | 7.66e-09 | 1.19e+03 | 0 | 91.3 |
| oracle-ls@nedo:shipped | 5 | 11 | 0.0867 | 0.04 to 0.184 | 0.878 | 0.00747 | 89.2 | 0 | 16.8 |
| oracle-ls@nedo:shipped | 10 | 11 | 0.0071 | 0.0017 to 0.0299 | 0.602 | 5.67e-05 | 180 | 0 | 27.9 |
| oracle-ls@nedo:shipped | 20 | 11 | 0.000126 | 7.08e-06 to 0.00239 | 0.306 | 1.57e-08 | 365 | 0 | 49.4 |
| oracle-qn+@nedo:shipped | 5 | 11 | 0.00866 | 0.000423 to 0.0939 | 0.644 | 6.84e-05 | 308 | 0 | 29.9 |
| oracle-qn+@nedo:shipped | 10 | 11 | 0.000441 | 3.49e-06 to 0.0206 | 0.516 | 7.4e-07 | 624 | 0 | 55.4 |
| oracle-qn+@nedo:shipped | 20 | 11 | 7.77e-05 | 6.47e-07 to 0.00562 | 0.486 | 1.86e-08 | 1.28e+03 | 0 | 113 |
| oracle-qn@nedo:shipped | 5 | 11 | 0.00893 | 0.000446 to 0.085 | 0.709 | 7.96e-05 | 290 | 0 | 28.8 |
| oracle-qn@nedo:shipped | 10 | 11 | 0.000558 | 5.45e-06 to 0.0264 | 0.561 | 1.05e-06 | 588 | 0 | 52.1 |
| oracle-qn@nedo:shipped | 20 | 11 | 7.93e-05 | 6.75e-07 to 0.00686 | 0.512 | 2.53e-08 | 1.2e+03 | 0 | 101 |
| pncg | 5 | 11 | 0.0204 | 0.00132 to 0.161 | 1.02 | 0.000439 | 52.6 | 0 | 10.5 |
| pncg | 10 | 11 | 0.000623 | 2.81e-06 to 0.0384 | 0.584 | 3.65e-06 | 105 | 0 | 14 |
| pncg | 20 | 11 | 1.05e-05 | 1.77e-08 to 0.00216 | 0.31 | 1.91e-08 | 211 | 0 | 20 |
| swap-jlen@nedo:shipped | 5 | 11 | 0.14 | 0.0484 to 0.33 | 0.945 | 0.0273 | 71.4 | 0 | 9.72 |
| swap-jlen@nedo:shipped | 10 | 11 | 0.0446 | 0.00424 to 0.355 | 11 | 0.00267 | 143 | 0 | 13.8 |
| swap-jlen@nedo:shipped | 20 | 11 | 0.0115 | 0.000134 to 0.543 | 260 | 0.000162 | 286 | 0 | 22.8 |
| swap-nlen@nedo:shipped | 5 | 11 | 0.168 | 0.0626 to 0.409 | 1.44 | 0.016 | 71.4 | 0 | 9.79 |
| swap-nlen@nedo:shipped | 10 | 11 | 0.0326 | 0.00471 to 0.175 | 1.32 | 0.000709 | 143 | 0 | 14.1 |
| swap-nlen@nedo:shipped | 20 | 11 | 0.00297 | 0.000128 to 0.0441 | 0.875 | 7.87e-06 | 286 | 0 | 22.8 |

### Residual ratio per scene, budget 5

| Scene | nedo:shipped | oracle-affine@nedo:shipped | oracle-ls@nedo:shipped | oracle-qn+@nedo:shipped | oracle-qn@nedo:shipped | pncg | swap-jlen@nedo:shipped | swap-nlen@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.894 | 34.1 | 0.878 | 0.634 | 0.61 | 1.02 | 0.564 | 1.44 |
| T1-cantilever-1 | 0.155 | 1.23 | 0.162 | 0.11 | 0.112 | 0.147 | 0.311 | 0.415 |
| T1-drop_on_plane-0 | 0.169 | 0.221 | 0.195 | 0.0848 | 0.094 | 0.205 | 0.441 | 0.431 |
| T1-drop_on_plane-1 | 0.0116 | 0.00981 | 0.0125 | 4.75e-08 | 4.87e-08 | 2.21e-07 | 0.00727 | 0.00694 |
| T1-drop_on_sphere-0 | 0.0118 | 0.0124 | 0.0104 | 4.96e-05 | 4.93e-05 | 0.000153 | 0.00475 | 0.00918 |
| T1-pulled_bar-0 | 0.211 | 0.273 | 0.224 | 0.644 | 0.709 | 0.308 | 0.359 | 0.865 |
| T1-pulled_bar-1 | 0.0384 | 0.0348 | 0.0392 | 0.0162 | 0.0167 | 0.027 | 0.119 | 0.0847 |
| T1-stacked_bodies-0 | 0.0469 | 0.0279 | 0.0343 | 0.00416 | 0.00453 | 0.025 | 0.0814 | 0.0849 |
| T1-stacked_bodies-1 | 0.054 | 0.1 | 0.0549 | 0.0117 | 0.0126 | 0.0482 | 0.138 | 0.195 |
| T1-twisted_bar-0 | 0.121 | 0.146 | 0.189 | 0.0316 | 0.0312 | 0.131 | 0.327 | 0.366 |
| T1-twisted_bar-1 | 0.145 | 0.185 | 0.187 | 0.0922 | 0.0885 | 0.191 | 0.945 | 0.421 |

### Residual ratio per scene, budget 10

| Scene | nedo:shipped | oracle-affine@nedo:shipped | oracle-ls@nedo:shipped | oracle-qn+@nedo:shipped | oracle-qn@nedo:shipped | pncg | swap-jlen@nedo:shipped | swap-nlen@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.501 | 0.416 | 0.602 | 0.303 | 0.342 | 0.584 | 0.462 | 1.32 |
| T1-cantilever-1 | 0.0938 | 0.196 | 0.0911 | 0.09 | 0.0891 | 0.104 | 0.281 | 0.195 |
| T1-drop_on_plane-0 | 0.0262 | 0.0232 | 0.0274 | 0.00873 | 0.0121 | 0.0559 | 0.852 | 0.239 |
| T1-drop_on_plane-1 | 0.000168 | 0.00031 | 0.000301 | 1.92e-11 | 2.95e-11 | 1.41e-13 | 6.07e-05 | 8.91e-05 |
| T1-drop_on_sphere-0 | 0.000165 | 0.000256 | 0.000214 | 5.99e-09 | 7.03e-09 | 3.07e-08 | 2.6e-05 | 7.99e-05 |
| T1-pulled_bar-0 | 0.0592 | 0.0175 | 0.0598 | 0.516 | 0.561 | 0.136 | 0.219 | 0.524 |
| T1-pulled_bar-1 | 0.0009 | 0.000938 | 0.000759 | 0.00361 | 0.00523 | 0.000912 | 0.0275 | 0.00986 |
| T1-stacked_bodies-0 | 0.00202 | 0.00123 | 0.00133 | 6.46e-05 | 8.12e-05 | 0.00105 | 0.0233 | 0.0154 |
| T1-stacked_bodies-1 | 0.00241 | 0.00252 | 0.0016 | 0.000172 | 0.000212 | 0.00259 | 0.034 | 0.0433 |
| T1-twisted_bar-0 | 0.00565 | 0.00526 | 0.00499 | 0.00403 | 0.0058 | 0.0118 | 0.153 | 0.128 |
| T1-twisted_bar-1 | 0.0556 | 0.0372 | 0.0493 | 0.0537 | 0.0729 | 0.0935 | 11 | 0.232 |

### Residual ratio per scene, budget 20

| Scene | nedo:shipped | oracle-affine@nedo:shipped | oracle-ls@nedo:shipped | oracle-qn+@nedo:shipped | oracle-qn@nedo:shipped | pncg | swap-jlen@nedo:shipped | swap-nlen@nedo:shipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-cantilever-0 | 0.146 | 0.0646 | 0.306 | 0.114 | 0.133 | 0.31 | 0.339 | 0.875 |
| T1-cantilever-1 | 0.0726 | 0.0606 | 0.0729 | 0.0652 | 0.0652 | 0.0707 | 0.579 | 0.136 |
| T1-drop_on_plane-0 | 0.0012 | 0.00145 | 0.00109 | 0.00012 | 0.000222 | 0.00303 | 25 | 0.0774 |
| T1-drop_on_plane-1 | 1.93e-06 | 4.31e-07 | 1.42e-07 | 7.58e-12 | 2.41e-12 | 7.17e-14 | 5.72e-08 | 2.42e-07 |
| T1-drop_on_sphere-0 | 1.32e-06 | 1.74e-07 | 8.77e-08 | 1.26e-09 | 9.27e-10 | 3.95e-14 | 2.35e-08 | 5.11e-07 |
| T1-pulled_bar-0 | 0.00331 | 0.000864 | 0.00486 | 0.486 | 0.512 | 0.0222 | 0.12 | 0.262 |
| T1-pulled_bar-1 | 7.33e-06 | 3.02e-06 | 1.62e-06 | 0.00394 | 0.00527 | 1.01e-06 | 0.00233 | 0.00015 |
| T1-stacked_bodies-0 | 1.45e-05 | 6.8e-06 | 4.78e-06 | 1.41e-07 | 1.37e-07 | 1.89e-06 | 0.0042 | 0.000599 |
| T1-stacked_bodies-1 | 1.43e-05 | 8.53e-06 | 7.63e-06 | 5.19e-06 | 4.73e-06 | 5.16e-06 | 0.0037 | 0.00182 |
| T1-twisted_bar-0 | 5.68e-05 | 4.7e-05 | 6.34e-05 | 0.00132 | 0.00223 | 0.000141 | 0.0653 | 0.0202 |
| T1-twisted_bar-1 | 0.019 | 0.0101 | 0.0234 | 0.0398 | 0.0461 | 0.0299 | 260 | 0.16 |

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 20 | 0.01 | 76% | 11 | 64 |
| nedo:shipped | 20 | 0.0001 | 50% | 17 | 98.9 |
| nedo:shipped | 20 | 1e-06 | 8% | 20 | 116 |
| oracle-affine@nedo:shipped | 20 | 0.01 | 79% | 11 | 685 |
| oracle-affine@nedo:shipped | 20 | 0.0001 | 54% | 16 | 888 |
| oracle-affine@nedo:shipped | 20 | 1e-06 | 18% | 19 | 986 |
| oracle-ls@nedo:shipped | 20 | 0.01 | 73% | 10 | 190 |
| oracle-ls@nedo:shipped | 20 | 0.0001 | 50% | 15 | 255 |
| oracle-ls@nedo:shipped | 20 | 1e-06 | 20% | 18 | 311 |
| oracle-qn+@nedo:shipped | 20 | 0.01 | 57% | 5 | 410 |
| oracle-qn+@nedo:shipped | 20 | 0.0001 | 42% | 9.5 | 741 |
| oracle-qn+@nedo:shipped | 20 | 1e-06 | 28% | 8 | 434 |
| oracle-qn@nedo:shipped | 20 | 0.01 | 58% | 6 | 398 |
| oracle-qn@nedo:shipped | 20 | 0.0001 | 39% | 8.5 | 648 |
| oracle-qn@nedo:shipped | 20 | 1e-06 | 29% | 8 | 408 |
| pncg | 20 | 0.01 | 65% | 7 | 73.7 |
| pncg | 20 | 0.0001 | 47% | 14 | 147 |
| pncg | 20 | 1e-06 | 26% | 8 | 84.2 |
| swap-jlen@nedo:shipped | 20 | 0.01 | 41% | 11 | 157 |
| swap-jlen@nedo:shipped | 20 | 0.0001 | 18% | 13 | 186 |
| swap-jlen@nedo:shipped | 20 | 1e-06 | 17% | 17 | 243 |
| swap-nlen@nedo:shipped | 20 | 0.01 | 49% | 11 | 157 |
| swap-nlen@nedo:shipped | 20 | 0.0001 | 22% | 15 | 214 |
| swap-nlen@nedo:shipped | 20 | 1e-06 | 17% | 19 | 271 |

### Energy-increasing iterations

Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces only): the energy-minimising multiple of the applied update was at most a half, or at least two.


By budget:

| Method | Budget | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 1100 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| nedo:shipped | 10 | 2200 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| nedo:shipped | 20 | 4400 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| oracle-affine@nedo:shipped | 5 | 1100 | 7.1% | 0.5% | 0.0% | 6.6% | - | - |
| oracle-affine@nedo:shipped | 10 | 2200 | 2.4% | 0.1% | 0.0% | 2.3% | - | - |
| oracle-affine@nedo:shipped | 20 | 4400 | 3.9% | 0.4% | 0.0% | 3.5% | - | - |
| oracle-ls@nedo:shipped | 5 | 1100 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-ls@nedo:shipped | 10 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-ls@nedo:shipped | 20 | 4400 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
| oracle-qn+@nedo:shipped | 5 | 1100 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-qn+@nedo:shipped | 10 | 2200 | 0.1% | 0.0% | 0.0% | 0.1% | - | - |
| oracle-qn+@nedo:shipped | 20 | 4400 | 0.2% | 0.1% | 0.0% | 0.0% | - | - |
| oracle-qn@nedo:shipped | 5 | 1100 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-qn@nedo:shipped | 10 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-qn@nedo:shipped | 20 | 4400 | 0.3% | 0.2% | 0.0% | 0.1% | - | - |
| pncg | 5 | 1100 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| pncg | 10 | 2200 | 1.4% | 0.0% | 0.0% | 1.4% | - | - |
| pncg | 20 | 4400 | 4.2% | 0.0% | 0.0% | 4.2% | - | - |
| swap-jlen@nedo:shipped | 5 | 1100 | 4.9% | 0.1% | 0.0% | 4.8% | - | - |
| swap-jlen@nedo:shipped | 10 | 2200 | 13.4% | 0.7% | 0.0% | 12.7% | - | - |
| swap-jlen@nedo:shipped | 20 | 4400 | 22.8% | 2.7% | 0.0% | 20.1% | - | - |
| swap-nlen@nedo:shipped | 5 | 1100 | 7.5% | 0.0% | 0.0% | 7.5% | - | - |
| swap-nlen@nedo:shipped | 10 | 2200 | 7.9% | 0.0% | 0.0% | 7.9% | - | - |
| swap-nlen@nedo:shipped | 20 | 4400 | 12.7% | 0.0% | 0.0% | 12.7% | - | - |

By tier:

| Method | Tier | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | T1 | 7700 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| oracle-affine@nedo:shipped | T1 | 7700 | 3.9% | 0.3% | 0.0% | 3.6% | - | - |
| oracle-ls@nedo:shipped | T1 | 7700 | 0.2% | 0.0% | 0.0% | 0.2% | - | - |
| oracle-qn+@nedo:shipped | T1 | 7700 | 0.1% | 0.1% | 0.0% | 0.1% | - | - |
| oracle-qn@nedo:shipped | T1 | 7700 | 0.2% | 0.1% | 0.0% | 0.1% | - | - |
| pncg | T1 | 7700 | 2.8% | 0.0% | 0.0% | 2.8% | - | - |
| swap-jlen@nedo:shipped | T1 | 7700 | 17.5% | 1.7% | 0.0% | 15.8% | - | - |
| swap-nlen@nedo:shipped | T1 | 7700 | 10.6% | 0.0% | 0.0% | 10.6% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 01-05 | 3300 | 1.5% | 0.0% | 0.0% | 1.5% | - | - |
| nedo:shipped | 06-10 | 2200 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| nedo:shipped | 11-20 | 2200 | 0.4% | 0.0% | 0.0% | 0.4% | - | - |
| oracle-affine@nedo:shipped | 01-05 | 3300 | 8.6% | 0.7% | 0.0% | 7.9% | - | - |
| oracle-affine@nedo:shipped | 06-10 | 2200 | 0.1% | 0.0% | 0.0% | 0.1% | - | - |
| oracle-affine@nedo:shipped | 11-20 | 2200 | 0.6% | 0.0% | 0.0% | 0.6% | - | - |
| oracle-ls@nedo:shipped | 01-05 | 3300 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-ls@nedo:shipped | 06-10 | 2200 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-ls@nedo:shipped | 11-20 | 2200 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| oracle-qn+@nedo:shipped | 01-05 | 3300 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-qn+@nedo:shipped | 06-10 | 2200 | 0.2% | 0.1% | 0.0% | 0.1% | - | - |
| oracle-qn+@nedo:shipped | 11-20 | 2200 | 0.2% | 0.2% | 0.0% | 0.0% | - | - |
| oracle-qn@nedo:shipped | 01-05 | 3300 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| oracle-qn@nedo:shipped | 06-10 | 2200 | 0.1% | 0.0% | 0.0% | 0.1% | - | - |
| oracle-qn@nedo:shipped | 11-20 | 2200 | 0.5% | 0.4% | 0.0% | 0.2% | - | - |
| pncg | 01-05 | 3300 | 0.0% | 0.0% | 0.0% | 0.0% | - | - |
| pncg | 06-10 | 2200 | 2.7% | 0.0% | 0.0% | 2.7% | - | - |
| pncg | 11-20 | 2200 | 7.1% | 0.0% | 0.0% | 7.1% | - | - |
| swap-jlen@nedo:shipped | 01-05 | 3300 | 12.8% | 2.9% | 0.0% | 9.9% | - | - |
| swap-jlen@nedo:shipped | 06-10 | 2200 | 18.0% | 0.7% | 0.0% | 17.4% | - | - |
| swap-jlen@nedo:shipped | 11-20 | 2200 | 24.0% | 1.0% | 0.0% | 23.0% | - | - |
| swap-nlen@nedo:shipped | 01-05 | 3300 | 7.8% | 0.0% | 0.0% | 7.8% | - | - |
| swap-nlen@nedo:shipped | 06-10 | 2200 | 8.9% | 0.0% | 0.0% | 8.9% | - | - |
| swap-nlen@nedo:shipped | 11-20 | 2200 | 16.5% | 0.0% | 0.0% | 16.5% | - | - |
