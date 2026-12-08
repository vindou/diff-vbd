# Suite summary

Sources: `research/results/e3-safe`, `research/results/e4-free`

Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.
Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference minimum); it exists only for the forced protocol.
GE is cost in gradient-evaluation equivalents; weights are measured on T2-drop-n40 (64000 vertices): gradient 1, energy 0.526, hvp 1.06, network 4.82, block 8.47.
Timings include measurement overhead unless the trace ran at level 0.

### All scenes

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 3 | 7 | 0.347 | 0.327 to 0.369 | 0.398 | - | 17.4 | 0 | 7.06 |
| nedo:shipped | 5 | 7 | 0.316 | 0.292 to 0.34 | 0.357 | - | 29.1 | 0 | 8.12 |
| nedo:shipped | 10 | 7 | 0.197 | 0.16 to 0.235 | 0.251 | - | 58.2 | 0 | 10.6 |
| nedo:shipped | 20 | 7 | 0.0661 | 0.0356 to 0.115 | 0.181 | - | 116 | 0 | 15.7 |
| plbfgs10 | 3 | 7 | 0.4 | 0.365 to 0.454 | 0.566 | - | 31.7 | 0 | 11.2 |
| plbfgs10 | 5 | 7 | 0.348 | 0.31 to 0.379 | 0.406 | - | 52.8 | 0 | 13.7 |
| plbfgs10 | 10 | 7 | 0.244 | 0.216 to 0.273 | 0.304 | - | 105 | 0 | 19.4 |
| plbfgs10 | 20 | 7 | 0.13 | 0.103 to 0.163 | 0.214 | - | 211 | 0 | 29.8 |
| pncg | 3 | 7 | 0.432 | 0.382 to 0.49 | 0.555 | - | 31.6 | 0 | 9.25 |
| pncg | 5 | 7 | 0.38 | 0.332 to 0.438 | 0.498 | - | 52.6 | 0 | 10.9 |
| pncg | 10 | 7 | 0.292 | 0.248 to 0.348 | 0.439 | - | 105 | 0 | 13.9 |
| pncg | 20 | 7 | 0.146 | 0.111 to 0.195 | 0.304 | - | 211 | 0 | 20.2 |
| safe-halve1@nedo:shipped | 3 | 7 | 0.353 | 0.329 to 0.373 | 0.392 | - | 20.6 | 0 | 8.59 |
| safe-halve1@nedo:shipped | 5 | 7 | 0.351 | 0.33 to 0.38 | 0.432 | - | 34.3 | 0 | 10.7 |
| safe-halve1@nedo:shipped | 10 | 7 | 0.314 | 0.252 to 0.41 | 0.62 | - | 68.7 | 0 | 16.2 |
| safe-jacobi1@nedo:shipped | 3 | 7 | 0.355 | 0.333 to 0.376 | 0.403 | - | 20.7 | 0 | 8.79 |
| safe-jacobi1@nedo:shipped | 5 | 7 | 0.349 | 0.33 to 0.376 | 0.427 | - | 34.4 | 0 | 10.4 |
| safe-jacobi1@nedo:shipped | 10 | 7 | 0.31 | 0.253 to 0.394 | 0.581 | - | 69 | 0 | 14.7 |
| vbd | 3 | 7 | 0.987 | 0.969 to 0.997 | 0.997 | - | 25.4 | 1 | 11 |
| vbd | 5 | 7 | 0.983 | 0.96 to 0.996 | 0.997 | - | 42.3 | 1 | 17.6 |
| vbd | 10 | 7 | 0.977 | 0.944 to 0.995 | 0.997 | - | 84.7 | 1 | 34.2 |
| vbd | 20 | 7 | 0.938 | 0.879 to 0.987 | 1.01 | - | 169 | 1 | 67 |

### Tier T2

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 3 | 3 | 0.337 | 0.316 to 0.355 | 0.355 | - | 17.4 | - | 7.06 |
| nedo:shipped | 5 | 3 | 0.309 | 0.267 to 0.335 | 0.335 | - | 29.1 | - | 8.12 |
| nedo:shipped | 10 | 3 | 0.169 | 0.119 to 0.251 | 0.251 | - | 58.2 | - | 10.6 |
| nedo:shipped | 20 | 3 | 0.035 | 0.0179 to 0.0945 | 0.0945 | - | 116 | - | 15.7 |
| plbfgs10 | 3 | 3 | 0.356 | 0.353 to 0.36 | 0.36 | - | 31.6 | - | 11.2 |
| plbfgs10 | 5 | 3 | 0.368 | 0.357 to 0.384 | 0.384 | - | 52.6 | - | 13.7 |
| plbfgs10 | 10 | 3 | 0.235 | 0.224 to 0.258 | 0.258 | - | 105 | - | 19.4 |
| plbfgs10 | 20 | 3 | 0.108 | 0.0746 to 0.168 | 0.168 | - | 211 | - | 29.8 |
| pncg | 3 | 3 | 0.392 | 0.362 to 0.437 | 0.437 | - | 31.6 | - | 9.25 |
| pncg | 5 | 3 | 0.355 | 0.33 to 0.379 | 0.379 | - | 52.6 | - | 10.9 |
| pncg | 10 | 3 | 0.266 | 0.247 to 0.296 | 0.296 | - | 105 | - | 13.9 |
| pncg | 20 | 3 | 0.114 | 0.0816 to 0.182 | 0.182 | - | 211 | - | 20.2 |
| safe-halve1@nedo:shipped | 3 | 3 | 0.333 | 0.294 to 0.357 | 0.357 | - | 20.6 | - | 8.59 |
| safe-halve1@nedo:shipped | 5 | 3 | 0.325 | 0.32 to 0.334 | 0.334 | - | 34.3 | - | 10.7 |
| safe-halve1@nedo:shipped | 10 | 3 | 0.266 | 0.213 to 0.312 | 0.312 | - | 68.7 | - | 16.2 |
| safe-jacobi1@nedo:shipped | 3 | 3 | 0.337 | 0.299 to 0.363 | 0.363 | - | 20.7 | - | 8.79 |
| safe-jacobi1@nedo:shipped | 5 | 3 | 0.325 | 0.322 to 0.331 | 0.331 | - | 34.4 | - | 10.4 |
| safe-jacobi1@nedo:shipped | 10 | 3 | 0.263 | 0.213 to 0.302 | 0.302 | - | 68.8 | - | 14.7 |
| vbd | 3 | 3 | 0.975 | 0.932 to 0.997 | 0.997 | - | 25.4 | - | 11 |
| vbd | 5 | 3 | 0.969 | 0.915 to 0.997 | 0.997 | - | 42.3 | - | 17.6 |
| vbd | 10 | 3 | 0.957 | 0.883 to 0.996 | 0.996 | - | 84.7 | - | 34.2 |
| vbd | 20 | 3 | 0.885 | 0.79 to 0.996 | 0.996 | - | 169 | - | 67 |

### Tier T3

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 3 | 2 | 0.388 | 0.378 to 0.398 | 0.398 | - | 17.4 | - | 7.06 |
| nedo:shipped | 5 | 2 | 0.35 | 0.344 to 0.357 | 0.357 | - | 29.1 | - | 8.12 |
| nedo:shipped | 10 | 2 | 0.244 | 0.24 to 0.248 | 0.248 | - | 58.2 | - | 10.6 |
| nedo:shipped | 20 | 2 | 0.18 | 0.179 to 0.181 | 0.181 | - | 116 | - | 15.7 |
| plbfgs10 | 3 | 2 | 0.482 | 0.411 to 0.566 | 0.566 | - | 31.8 | - | 11.2 |
| plbfgs10 | 5 | 2 | 0.292 | 0.255 to 0.333 | 0.333 | - | 52.8 | - | 13.7 |
| plbfgs10 | 10 | 2 | 0.231 | 0.183 to 0.292 | 0.292 | - | 105 | - | 19.4 |
| plbfgs10 | 20 | 2 | 0.162 | 0.122 to 0.214 | 0.214 | - | 211 | - | 29.8 |
| pncg | 3 | 2 | 0.443 | 0.353 to 0.555 | 0.555 | - | 31.6 | - | 9.25 |
| pncg | 5 | 2 | 0.375 | 0.282 to 0.498 | 0.498 | - | 52.6 | - | 10.9 |
| pncg | 10 | 2 | 0.297 | 0.201 to 0.439 | 0.439 | - | 105 | - | 13.9 |
| pncg | 20 | 2 | 0.207 | 0.141 to 0.304 | 0.304 | - | 211 | - | 20.2 |
| safe-halve1@nedo:shipped | 3 | 2 | 0.384 | 0.376 to 0.392 | 0.392 | - | 20.6 | - | 8.59 |
| safe-halve1@nedo:shipped | 5 | 2 | 0.356 | 0.344 to 0.368 | 0.368 | - | 34.4 | - | 10.7 |
| safe-halve1@nedo:shipped | 10 | 2 | 0.258 | 0.242 to 0.277 | 0.277 | - | 68.7 | - | 16.2 |
| safe-jacobi1@nedo:shipped | 3 | 2 | 0.379 | 0.356 to 0.403 | 0.403 | - | 20.7 | - | 8.79 |
| safe-jacobi1@nedo:shipped | 5 | 2 | 0.351 | 0.347 to 0.356 | 0.356 | - | 34.5 | - | 10.4 |
| safe-jacobi1@nedo:shipped | 10 | 2 | 0.257 | 0.243 to 0.272 | 0.272 | - | 69.4 | - | 14.7 |
| vbd | 3 | 2 | 0.997 | 0.997 to 0.997 | 0.997 | - | 25.4 | - | 11 |
| vbd | 5 | 2 | 0.993 | 0.992 to 0.994 | 0.994 | - | 42.3 | - | 17.6 |
| vbd | 10 | 2 | 0.988 | 0.985 to 0.99 | 0.99 | - | 84.7 | - | 34.2 |
| vbd | 20 | 2 | 0.985 | 0.981 to 0.988 | 0.988 | - | 169 | - | 67 |

### Tier T4

| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | Energy gap left (geomean) | GE per step | Failures | ms/step |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 3 | 2 | 0.323 | 0.317 to 0.328 | 0.328 | - | 17.4 | - | 7.06 |
| nedo:shipped | 5 | 2 | 0.294 | 0.267 to 0.324 | 0.324 | - | 29.1 | - | 8.12 |
| nedo:shipped | 10 | 2 | 0.201 | 0.175 to 0.231 | 0.231 | - | 58.2 | - | 10.6 |
| nedo:shipped | 20 | 2 | 0.063 | 0.0538 to 0.0737 | 0.0737 | - | 116 | - | 15.7 |
| plbfgs10 | 3 | 2 | 0.394 | 0.387 to 0.401 | 0.401 | - | 31.9 | - | 11.2 |
| plbfgs10 | 5 | 2 | 0.382 | 0.359 to 0.406 | 0.406 | - | 53.1 | - | 13.7 |
| plbfgs10 | 10 | 2 | 0.27 | 0.24 to 0.304 | 0.304 | - | 106 | - | 19.4 |
| plbfgs10 | 20 | 2 | 0.139 | 0.129 to 0.151 | 0.151 | - | 211 | - | 29.8 |
| pncg | 3 | 2 | 0.49 | 0.44 to 0.545 | 0.545 | - | 31.6 | - | 9.25 |
| pncg | 5 | 2 | 0.427 | 0.381 to 0.479 | 0.479 | - | 52.6 | - | 10.9 |
| pncg | 10 | 2 | 0.332 | 0.32 to 0.344 | 0.344 | - | 105 | - | 13.9 |
| pncg | 20 | 2 | 0.15 | 0.145 to 0.155 | 0.155 | - | 211 | - | 20.2 |
| safe-halve1@nedo:shipped | 3 | 2 | 0.356 | 0.349 to 0.363 | 0.363 | - | 20.6 | - | 8.59 |
| safe-halve1@nedo:shipped | 5 | 2 | 0.387 | 0.347 to 0.432 | 0.432 | - | 34.3 | - | 10.7 |
| safe-halve1@nedo:shipped | 10 | 2 | 0.487 | 0.383 to 0.62 | 0.62 | - | 68.7 | - | 16.2 |
| safe-jacobi1@nedo:shipped | 3 | 2 | 0.358 | 0.358 to 0.359 | 0.359 | - | 20.7 | - | 8.79 |
| safe-jacobi1@nedo:shipped | 5 | 2 | 0.385 | 0.347 to 0.427 | 0.427 | - | 34.4 | - | 10.4 |
| safe-jacobi1@nedo:shipped | 10 | 2 | 0.477 | 0.391 to 0.581 | 0.581 | - | 68.8 | - | 14.7 |
| vbd | 3 | 2 | 0.997 | 0.996 to 0.997 | 0.997 | - | 25.4 | - | 11 |
| vbd | 5 | 2 | 0.996 | 0.996 to 0.997 | 0.997 | - | 42.3 | - | 17.6 |
| vbd | 10 | 2 | 0.996 | 0.996 to 0.997 | 0.997 | - | 84.7 | - | 34.2 |
| vbd | 20 | 2 | 0.976 | 0.948 to 1.01 | 1.01 | - | 169 | - | 67 |

### Timesteps the initial guess already solves

Left out of every other table. The guess's residual is under 1e-6 of the residual at the previous position, so the solve has nothing to do. 'Residual put back' is the solver's final residual over the residual at the previous position: 1 means the solve undid the whole prediction, 1e-6 or less means it left the solution alone.

| Method | Budget | Timesteps | Residual put back (geomean) | Worst |
|---|---:|---:|---:|---:|
| nedo:shipped | 20 | 30 | 1.72e-10 | 1.46e-09 |
| plbfgs10 | 20 | 12 | 1.05e-08 | 2.33e-08 |
| pncg | 20 | 19 | 1.83e-09 | 1.26e-08 |

### Failures

- vbd, budget 3: T4-stack3 at step 0: ValueError: contact incidence overflow: vertex 184 is touched by 310 contact pairs but max_per_vertex is 256. Raise contact.max_per_vertex to at least 310 (note that it is 
- vbd, budget 5: T4-stack3 at step 0: ValueError: contact incidence overflow: vertex 184 is touched by 310 contact pairs but max_per_vertex is 256. Raise contact.max_per_vertex to at least 310 (note that it is 
- vbd, budget 10: T4-stack3 at step 0: ValueError: contact incidence overflow: vertex 184 is touched by 310 contact pairs but max_per_vertex is 256. Raise contact.max_per_vertex to at least 310 (note that it is 
- vbd, budget 20: T4-stack3 at step 0: ValueError: contact incidence overflow: vertex 184 is touched by 310 contact pairs but max_per_vertex is 256. Raise contact.max_per_vertex to at least 310 (note that it is 

### Safe range of free rollouts

A rollout is unsafe if it failed (non-finite or refused state) or if any timestep ended with more energy than its initial guess. Cells are unsafe scenes / scenes, with failures in brackets.

| Method | Budget | 1/30 s | 1/60 s | 1/120 s | 1/300 s |
|---|---:|---:|---:|---:|---:|
| nedo:shipped | 3 | 5/7 (0) | 4/7 (0) | 2/7 (0) | 1/7 (0) |
| nedo:shipped | 5 | 2/7 (0) | 0/7 (0) | 0/7 (0) | 0/7 (0) |
| nedo:shipped | 10 | 2/7 (0) | 0/7 (0) | 0/7 (0) | 0/7 (0) |
| nedo:shipped | 20 | 2/7 (0) | 1/7 (0) | 0/7 (0) | 2/7 (0) |
| plbfgs10 | 3 | 3/7 (0) | 1/7 (0) | 0/7 (0) | 0/7 (0) |
| plbfgs10 | 5 | 3/7 (0) | 1/7 (0) | 0/7 (0) | 0/7 (0) |
| plbfgs10 | 10 | 2/7 (0) | 0/7 (0) | 0/7 (0) | 0/7 (0) |
| plbfgs10 | 20 | 2/7 (0) | 0/7 (0) | 0/7 (0) | 0/7 (0) |
| pncg | 3 | 4/7 (0) | 2/7 (0) | 1/7 (0) | 0/7 (0) |
| pncg | 5 | 4/7 (0) | 2/7 (0) | 0/7 (0) | 1/7 (0) |
| pncg | 10 | 4/7 (0) | 1/7 (0) | 0/7 (0) | 1/7 (0) |
| pncg | 20 | 4/7 (0) | 1/7 (0) | 0/7 (0) | 1/7 (0) |
| safe-halve1@nedo:shipped | 3 | 4/7 (0) | 0/7 (0) | - | - |
| safe-halve1@nedo:shipped | 5 | 3/7 (0) | 0/7 (0) | - | - |
| safe-halve1@nedo:shipped | 10 | 2/7 (0) | 0/7 (0) | - | - |
| safe-jacobi1@nedo:shipped | 3 | 4/7 (0) | 0/7 (0) | - | - |
| safe-jacobi1@nedo:shipped | 5 | 3/7 (0) | 0/7 (0) | - | - |
| safe-jacobi1@nedo:shipped | 10 | 1/7 (0) | 1/7 (0) | - | - |
| vbd | 3 | 6/7 (1) | 7/7 (0) | 6/7 (0) | 6/7 (0) |
| vbd | 5 | 6/7 (1) | 7/7 (0) | 6/7 (0) | 6/7 (0) |
| vbd | 10 | 7/7 (1) | 6/7 (0) | 6/7 (0) | 6/7 (0) |
| vbd | 20 | 7/7 (1) | 6/7 (0) | 6/7 (0) | 6/7 (0) |

### Growth with mesh size (T2 ladders)

Median iterations to the tolerance at each mesh size, and the fitted exponent p in iterations ~ vertices^p. A mesh-independent method has p = 0; CG on elasticity has p near 1/3. A size where under half the timesteps reached the tolerance shows as '>budget' and is left out of the fit.

| Method | Family | Tolerance | Iterations by vertex count | Exponent |
|---|---|---:|---|---:|
| nedo:shipped | T2-cantilever | 0.0001 | 825: >budget | - |
| nedo:shipped | T2-cantilever | 0.01 | 825: >budget | - |
| nedo:shipped | T2-drop | 0.0001 | 1000: >budget | - |
| nedo:shipped | T2-drop | 0.01 | 1000: >budget | - |
| nedo:shipped | T2-twist | 0.0001 | 825: >budget | - |
| nedo:shipped | T2-twist | 0.01 | 825: >budget | - |
| plbfgs10 | T2-cantilever | 0.0001 | 825: >budget | - |
| plbfgs10 | T2-cantilever | 0.01 | 825: >budget | - |
| plbfgs10 | T2-drop | 0.0001 | 1000: >budget | - |
| plbfgs10 | T2-drop | 0.01 | 1000: >budget | - |
| plbfgs10 | T2-twist | 0.0001 | 825: >budget | - |
| plbfgs10 | T2-twist | 0.01 | 825: >budget | - |
| pncg | T2-cantilever | 0.0001 | 825: >budget | - |
| pncg | T2-cantilever | 0.01 | 825: >budget | - |
| pncg | T2-drop | 0.0001 | 1000: >budget | - |
| pncg | T2-drop | 0.01 | 1000: >budget | - |
| pncg | T2-twist | 0.0001 | 825: >budget | - |
| pncg | T2-twist | 0.01 | 825: >budget | - |
| safe-halve1@nedo:shipped | T2-cantilever | 0.0001 | 825: >budget | - |
| safe-halve1@nedo:shipped | T2-cantilever | 0.01 | 825: >budget | - |
| safe-halve1@nedo:shipped | T2-drop | 0.0001 | 1000: >budget | - |
| safe-halve1@nedo:shipped | T2-drop | 0.01 | 1000: >budget | - |
| safe-halve1@nedo:shipped | T2-twist | 0.0001 | 825: >budget | - |
| safe-halve1@nedo:shipped | T2-twist | 0.01 | 825: >budget | - |
| safe-jacobi1@nedo:shipped | T2-cantilever | 0.0001 | 825: >budget | - |
| safe-jacobi1@nedo:shipped | T2-cantilever | 0.01 | 825: >budget | - |
| safe-jacobi1@nedo:shipped | T2-drop | 0.0001 | 1000: >budget | - |
| safe-jacobi1@nedo:shipped | T2-drop | 0.01 | 1000: >budget | - |
| safe-jacobi1@nedo:shipped | T2-twist | 0.0001 | 825: >budget | - |
| safe-jacobi1@nedo:shipped | T2-twist | 0.01 | 825: >budget | - |

### Drift over long rollouts

NeDO's smallest scale across bodies at the end of a timestep, and the residual ratio, early and late.

| Method | Budget | Scene | Steps | Scale, first 20 | Scale, last 20 | Ratio, first 20 | Ratio, last 20 |
|---|---:|---|---:|---:|---:|---:|---:|
| nedo:shipped | 3 | T2-cantilever-k4 | 100 | 2.11e-05 | 2.92e-05 | 0.326 | 0.345 |
| nedo:shipped | 3 | T2-drop-n10 | 100 | 1.3e-06 | 1.49e-05 | 0.242 | 0.323 |
| nedo:shipped | 3 | T2-twist-k4 | 100 | 7.6e-05 | 1.32e-05 | 0.337 | 0.347 |
| nedo:shipped | 3 | T3-cantilever-poisson0.49 | 100 | 3.32e-05 | 0.000156 | 0.385 | 0.398 |
| nedo:shipped | 3 | T3-drop-poisson0.49 | 100 | 1.65e-05 | 0.000151 | 0.357 | 0.419 |
| nedo:shipped | 3 | T4-bowl | 100 | 6.81e-06 | 1.01e-05 | 0.265 | 0.281 |
| nedo:shipped | 3 | T4-stack3 | 100 | 1.87e-06 | 1.16e-06 | 0.26 | 0.31 |
| nedo:shipped | 5 | T2-cantilever-k4 | 100 | 3.97e-06 | 7.23e-06 | 0.284 | 0.346 |
| nedo:shipped | 5 | T2-drop-n10 | 100 | 6.44e-08 | 4.04e-06 | 0.159 | 0.154 |
| nedo:shipped | 5 | T2-twist-k4 | 100 | 1.28e-05 | 4.75e-06 | 0.257 | 0.312 |
| nedo:shipped | 5 | T3-cantilever-poisson0.49 | 100 | 2.12e-05 | 5.46e-05 | 0.364 | 0.361 |
| nedo:shipped | 5 | T3-drop-poisson0.49 | 100 | 5.05e-06 | 4.43e-05 | 0.322 | 0.374 |
| nedo:shipped | 5 | T4-bowl | 100 | 4.6e-07 | 2.04e-06 | 0.165 | 0.221 |
| nedo:shipped | 5 | T4-stack3 | 100 | 3.46e-08 | 6.06e-08 | 0.133 | 0.191 |
| nedo:shipped | 10 | T2-cantilever-k4 | 100 | 1.08e-06 | 2.51e-06 | 0.0925 | 0.144 |
| nedo:shipped | 10 | T2-drop-n10 | 100 | 2.36e-09 | 7.39e-07 | 0.0166 | 0.0141 |
| nedo:shipped | 10 | T2-twist-k4 | 100 | 4.97e-06 | 1.67e-06 | 0.0961 | 0.122 |
| nedo:shipped | 10 | T3-cantilever-poisson0.49 | 100 | 5.97e-06 | 7.73e-06 | 0.246 | 0.328 |
| nedo:shipped | 10 | T3-drop-poisson0.49 | 100 | 4.12e-07 | 6.65e-06 | 0.19 | 0.202 |
| nedo:shipped | 10 | T4-bowl | 100 | 2.89e-08 | 4.76e-07 | 0.0285 | 0.0383 |
| nedo:shipped | 10 | T4-stack3 | 100 | 2.8e-10 | 1.59e-07 | 0.0226 | 0.0426 |
| nedo:shipped | 20 | T2-cantilever-k4 | 100 | 6.24e-08 | 1.84e-07 | 0.00655 | 0.0117 |
| nedo:shipped | 20 | T2-drop-n10 | 100 | 6.28e-13 | 2.05e-08 | 0.000314 | 0.00029 |
| nedo:shipped | 20 | T2-twist-k4 | 100 | 3.34e-07 | 1.31e-07 | 0.00771 | 0.00935 |
| nedo:shipped | 20 | T3-cantilever-poisson0.49 | 100 | 1.16e-06 | 1.56e-06 | 0.18 | 0.111 |
| nedo:shipped | 20 | T3-drop-poisson0.49 | 100 | 1.3e-08 | 1.26e-06 | 0.0689 | 0.0817 |
| nedo:shipped | 20 | T4-bowl | 100 | 3.66e-11 | 1.83e-08 | 0.00108 | 0.00123 |
| nedo:shipped | 20 | T4-stack3 | 100 | 6.98e-13 | 6.33e-08 | 0.000778 | 0.00187 |
