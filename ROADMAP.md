# Development roadmap

Each phase requires executable verification, a README update, and documentation of the model, observed results, and concepts to explain independently.

| Phase | Deliverable | Validation criterion |
| --- | --- | --- |
| 1 | Repository, nominal formulation, synthetic instances | Seed reproducibility, dimension checks, executable sample |
| 2 | Single-period Pyomo/HiGHS MILP | Hand-computed optima and explicit infeasibility |
| 3 | Multi-period MILP | One-period equivalence and verified switching costs |
| 4 | Greedy and LP relaxation | Independent feasibility checks and valid upper bound |
| 5 | Box robustness | Monotone robust counterpart and zero-uncertainty equivalence |
| 6 | Budgeted robustness | Coupled uncertain row, dual reformulation, nominal/full protection limits |
| 7 | Stochastic and rolling horizon | Non-anticipativity and prefix invariance |
| 8 | Security, resilience, bandwidth, elasticity and local search | Independent checks of each extension and feasible neighborhood moves |
| 9 | Benchmarks and sensitivity | Shared held-out scenarios, multiple seeds, reproducible figures and tables |
| 10 | Optional forecasting | Chronological evaluation and comparison of forecast and decision quality |
| 11 | Scientific report, learning guide, interview and portfolio | Reproduce results from documented commands and compile the LaTeX report |

Phases 1–11 are implemented and validated on the documented synthetic workflow. The project includes the scientific report, the guide, the interview material and the portfolio summaries. Large neighborhood search and decision-focused training are optional research extensions.
