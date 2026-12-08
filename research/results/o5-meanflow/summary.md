# Suite summary

Sources: `research/results/o5-meanflow`


### Mean-flow bound

Horizon is the stride in units of preconditioned gradient-flow time (a Jacobi step is a stride of 1). Ring k is the neighbourhood a local map may read. Each cell is the relative error of the best such map against the true average velocity, then the share of the timestep's energy gap that one stride with the fitted velocity closes. 'Exact flow' is the share the true flow closes. Medians over recorded states.

| Horizon | Exact flow | ring 0 | ring 1 | ring 2 | ring 4 | ring 8 |
|---:|---:|---|---|---|---|---|
| 1 | 0.5 | 0.12, 0.48 | 0.012, 0.5 | 0.00071, 0.5 | 6.5e-05, 0.5 | 6.3e-05, 0.5 |
| 2 | 0.7 | 0.21, 0.57 | 0.045, 0.69 | 0.0083, 0.7 | 0.00026, 0.7 | 0.00014, 0.7 |
| 4 | 0.89 | 0.32, 0.61 | 0.11, 0.83 | 0.041, 0.88 | 0.0029, 0.89 | 0.00021, 0.89 |
| 8 | 0.97 | 0.38, 0.59 | 0.18, 0.82 | 0.094, 0.91 | 0.021, 0.97 | 0.00072, 0.97 |
| 16 | 0.99 | 0.42, 0.56 | 0.23, 0.83 | 0.13, 0.92 | 0.049, 0.98 | 0.0059, 0.99 |
| 32 | 1 | 0.43, 0.54 | 0.25, 0.81 | 0.16, 0.91 | 0.066, 0.99 | 0.016, 1 |
| 64 | 1 | 0.44, 0.53 | 0.26, 0.81 | 0.19, 0.9 | 0.067, 0.99 | 0.019, 1 |
