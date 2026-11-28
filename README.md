# Robust Multi-Period Many-to-Many Resource Allocation under Uncertainty

Personal research project developed in the context of the Master 2 in
Mathematics and Applications, ACSYON track, at the University of Limoges.

Several resources may serve the same request, and each resource may serve several
requests. The research goal is to quantify the trade-off between service value,
reconfiguration cost and protection against uncertain demand. The current
implementation generates synthetic instances and documents the nominal
optimization model.

## Quick start

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python main.py --instance small --seed 42 --uncertainty 0.2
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

## Project structure

- `src/resource_allocation/instance.py` defines and validates input arrays.
- `src/resource_allocation/data_generator.py` generates capacity and demand,
  correlated synthetic shocks, costs, compatibility, priorities, uncertainty
  amplitudes and failure-domain labels.
- [Mathematical formulation](docs/mathematical_formulation.md) defines the
  nominal objective, units and tight bounds.
- [Development roadmap](ROADMAP.md) lists the planned methods and validation gates.

## Current scope

Phase 1 validates the instance generator. Data are entirely synthetic.
The generator ensures every request has a compatible resource. Capacity can
still fall short of total demand. Failure-domain labels are available for
later work on outages and resilience. Solver experiments, performance
comparisons and plots will follow their corresponding validation phases.

The phase 1 concepts to master are the many-to-many flow structure, the demand
balance, the activation bound and the difference between input validation and
solution feasibility.
