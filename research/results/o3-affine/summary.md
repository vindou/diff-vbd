# Suite summary

Sources: `research/results/o3-affine`, `research/results/oracles`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

Scenes excluded as invalid: T1-drop_on_sphere-1: starts inside a collider (signed distance -0.0111).

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 5 | 11 | 0.0822 | 0.0407 to 0.169 | 0.894 | 0.00706 | 58.2 | 0 | 25.7 |
| nedo:shipped | 10 | 11 | 0.00726 | 0.00174 to 0.0314 | 0.511 | 5.7e-05 | 116 | 0 | 29.7 |
| nedo:shipped | 20 | 11 | 0.000242 | 2.45e-05 to 0.00297 | 0.148 | 7.28e-08 | 233 | 0 | 37.6 |
| oracle-affine@nedo:shipped | 5 | 11 | 0.102 | 0.0399 to 0.269 | 3.51 | 0.00673 | 591 | 0 | 48.9 |
| oracle-affine@nedo:shipped | 10 | 11 | 0.00585 | 0.00148 to 0.0233 | 0.209 | 2.89e-05 | 1.19e+03 | 0 | 74.9 |
| oracle-affine@nedo:shipped | 20 | 11 | 0.000127 | 1.29e-05 to 0.0013 | 0.0345 | 9.32e-09 | 2.39e+03 | 0 | 129 |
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

### Iterations and cost to a residual ratio

From each method's largest budget. 'Reached' is the share of timesteps that got there within it.
Medians are over the timesteps that reached the tolerance.

| Method | Budget | Tolerance | Reached | Median iterations | Median GE |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 20 | 0.01 | 77% | 21 | 122 |
| nedo:shipped | 20 | 0.0001 | 51% | 33 | 192 |
| nedo:shipped | 20 | 1e-06 | 9% | 39 | 227 |
| oracle-affine@nedo:shipped | 20 | 0.01 | 84% | 21 | 1.31e+03 |
| oracle-affine@nedo:shipped | 20 | 0.0001 | 55% | 32 | 1.75e+03 |
| oracle-affine@nedo:shipped | 20 | 1e-06 | 19% | 38 | 1.98e+03 |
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
| nedo:shipped | 5 | 2200 | 1.1% | 0.0% | 0.0% | 1.1% | - | - |
| nedo:shipped | 10 | 4400 | 0.7% | 0.0% | 0.0% | 0.7% | - | - |
| nedo:shipped | 20 | 8800 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| oracle-affine@nedo:shipped | 5 | 2200 | 3.8% | 0.2% | 0.0% | 3.6% | - | - |
| oracle-affine@nedo:shipped | 10 | 4400 | 1.3% | 0.0% | 0.0% | 1.2% | - | - |
| oracle-affine@nedo:shipped | 20 | 8800 | 2.7% | 0.2% | 0.0% | 2.5% | - | - |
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
| nedo:shipped | T1 | 15400 | 0.9% | 0.0% | 0.0% | 0.9% | - | - |
| oracle-affine@nedo:shipped | T1 | 15400 | 2.5% | 0.2% | 0.0% | 2.3% | - | - |
| oracle-ls@nedo:shipped | T1 | 7700 | 0.2% | 0.0% | 0.0% | 0.2% | - | - |
| oracle-qn+@nedo:shipped | T1 | 7700 | 0.1% | 0.1% | 0.0% | 0.1% | - | - |
| oracle-qn@nedo:shipped | T1 | 7700 | 0.2% | 0.1% | 0.0% | 0.1% | - | - |
| pncg | T1 | 7700 | 2.8% | 0.0% | 0.0% | 2.8% | - | - |
| swap-jlen@nedo:shipped | T1 | 7700 | 17.5% | 1.7% | 0.0% | 15.8% | - | - |
| swap-nlen@nedo:shipped | T1 | 7700 | 10.6% | 0.0% | 0.0% | 10.6% | - | - |

By iteration index:

| Method | Iteration index | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nedo:shipped | 01-05 | 6600 | 1.5% | 0.0% | 0.0% | 1.5% | - | - |
| nedo:shipped | 06-10 | 4400 | 0.6% | 0.0% | 0.0% | 0.6% | - | - |
| nedo:shipped | 11-20 | 4400 | 0.5% | 0.0% | 0.0% | 0.5% | - | - |
| oracle-affine@nedo:shipped | 01-05 | 6600 | 4.7% | 0.4% | 0.0% | 4.3% | - | - |
| oracle-affine@nedo:shipped | 06-10 | 4400 | 1.0% | 0.0% | 0.0% | 1.0% | - | - |
| oracle-affine@nedo:shipped | 11-20 | 4400 | 0.6% | 0.0% | 0.0% | 0.6% | - | - |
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
