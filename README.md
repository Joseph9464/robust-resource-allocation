# Robust Multi-Period Many-to-Many Resource Allocation under Uncertainty

Personal research project developed in the context of the Master 2 in
Mathematics and Applications, ACSYON track, at the University of Limoges.

Several resources may serve the same request, and each resource may serve several
requests. The research goal is to quantify the trade-off between service value,
reconfiguration cost and protection against uncertain demand. The current
implementation generates synthetic instances and solves the nominal
model on one selected period using Pyomo and HiGHS.

## Quick start

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python main.py --instance small --seed 42 --uncertainty 0.2
python main.py --model deterministic --instance small --period 0
python -m pytest -v
ruff check .
```

The CLI reports aggregate capacity and demand by period. Run
`python main.py --help` for supported options. Instance generation is seeded
and covers four sizes, from 5 resources and 10 requests to 100 resources and
500 requests. Fixed seeds reproduce inputs with the same NumPy version.

## Phase 1 validation

On Python 3.12 with NumPy 2.5.5, all 10 Pytest cases passed and Ruff reported
no violations. In the documented small example, first-period capacity was
75.52 units against 95.39 units of nominal demand. The aggregate capacity
alone implies at least 19.87 units of shortfall in that period, before
considering compatible assignments. This is an input diagnostic.

## Deterministic single-period results

For the small example with seed 42, HiGHS reported an optimal net value
of 174.42 in synthetic currency units in period 0. The solver bound matched
the objective and the relative gap was zero. The solution served 75.52 units
and left 19.87 units unmet. The same instance was infeasible with
`--require-full-service`. A separate hand-computed example gives an optimum
of 9, also verified by the tests.

The CLI returns the solver termination condition, incumbent allocation and
shortage, incumbent objective, best bound, relative gap and solve time.
Use `--time-limit` to bound solver runtime. The JSON uses `null` for
unavailable values. A feasible incumbent returned at the time limit
does not establish optimality.

## Project structure

- `src/resource_allocation/instance.py` defines and validates input arrays.
- `src/resource_allocation/data_generator.py` generates capacity and demand,
  correlated synthetic shocks, costs, compatibility, priorities, uncertainty
  amplitudes and failure-domain labels.
- `src/resource_allocation/models/deterministic.py` builds the single-period model.
- `src/resource_allocation/algorithms/exact_solver.py` runs HiGHS and extracts results.
- [Mathematical formulation](docs/mathematical_formulation.md) defines the
  nominal objective, units and tight bounds.
- [Development roadmap](ROADMAP.md) lists the planned methods and validation gates.

## Current scope

Phases 1 and 2 validate the generator and the single-period model. Data are entirely synthetic.
The generator ensures every request has a compatible resource. Capacity can
still fall short of total demand. Failure-domain labels are available for
later work on outages and resilience. Multi-period planning, robust optimization,
benchmarks and plots are tracked in the roadmap.

The phase 1 concepts to master are the many-to-many flow structure, the demand
balance, the activation bound and the difference between input validation and
solution feasibility.

For phase 2, be able to derive the activation bound, compute the toy optimum,
explain how fixing shortage to zero can make the model infeasible, and
distinguish an incumbent from an upper bound in a maximization problem.
