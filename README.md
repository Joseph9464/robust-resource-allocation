# Robust Multi-Period Many-to-Many Resource Allocation under Uncertainty

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![Tests with Pytest](https://img.shields.io/badge/Tests-Pytest-3776AB)](.github/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/License-MIT-29704C)](LICENSE)
[![Pyomo and HiGHS](https://img.shields.io/badge/Optimization-Pyomo%20%7C%20HiGHS-136A70)](docs/mathematical_formulation.md)

Independent research portfolio project by **ALLAGBE Obafèmi Joseph**, a
Master 2 student in Mathematics and Applications in the ACSYON track at the
University of Limoges.

Several resources may serve the same request, and each resource may serve
several requests. The project quantifies the trade-offs between service,
reallocation costs and protection against uncertain demand. It includes
deterministic and operational MILPs, box and budgeted robust policies,
stochastic recourse, rolling horizon, greedy and local-search baselines,
and a forecasting-to-allocation experiment.

[Scientific report](docs/report.pdf) · [Scientific summary](docs/scientific_summary.pdf) ·
[Recruiter brief](docs/recruiter_brief.pdf) · [Benchmark results](results/benchmark/summary.csv)

## Quick start

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python main.py --instance small --seed 42 --uncertainty 0.2
python main.py --model deterministic --instance small --period 0
python main.py --model multi_period --instance small --seed 42 --switching-cost 1 --compare-independent
python -m pytest -v
ruff check .
```

The CLI reports aggregate capacity and demand by period. Run
`python main.py --help` for supported options. Instance generation is seeded
and covers four sizes, from 5 resources and 10 requests to 100 resources and
500 requests. Fixed seeds reproduce inputs with the same NumPy version.

The base test install skips the optional forecasting module when scikit-learn
is absent. To install the complete reference setup on Python 3.12, run
`python -m pip install -c requirements.txt -e '.[dev,experiments,forecasting]'`.
The [CI workflow](.github/workflows/ci.yml) installs the full test suite.
The badges identify the tools and license.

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

## Deterministic multi-period results

The joint model charges a cost on the absolute change in allocated quantity
for each resource–request pair between consecutive periods. The independent
baseline solves each period separately and then pays the same switching
charge. The baseline may vary when several allocations maximize the
single-period objective. With `--time-limit`, the limit applies to each
individual solve.

For `small` with seed 42 and a switching rate of 1 synthetic currency unit
per unit of flow change, the observed results were:

| Strategy | Operating value | Total flow variation | Net value |
| --- | ---: | ---: | ---: |
| Joint plan | 448.12 | 11.27 | 436.85 |
| Independent periods | 455.43 | 44.15 | 411.29 |

HiGHS reported optimal termination for the joint plan and all three
individual solves. The joint solve had a zero relative gap. This is a single
synthetic example. It illustrates how accepting lower operating value can
reduce switching charges enough to raise net value.

## Greedy baseline and linear relaxation

```bash
python main.py --model greedy --instance small --seed 42 --period 0
python main.py --model linear_relaxation --instance small --seed 42 --period 0
```

The greedy baseline allows shortages and prioritizes requests before ranking
compatible links by marginal net value. The linear relaxation provides an
upper bound when HiGHS proves the LP optimum. The Python solver API also
supports the relaxation on the joint horizon with `relax_integrality=True`.

| Method | Status | Net value |
| --- | --- | ---: |
| Greedy | Feasible | 165.44 |
| Deterministic MILP | Optimal | 174.42 |
| Linear relaxation | Optimal | 174.42 |

Results are for the commands above and the deterministic solve on the same
period. The absolute integrality gap is zero for these formulations because
any feasible relaxed flow admits a binary activation completion. The
difference of 8.98 between the greedy and exact objectives measures the
heuristic loss on this instance.

## Box-robust planning

Run `python main.py --model robust_box --instance small --seed 42 --uncertainty 0.2`.
The model reserves capacity across all periods and allows dispatch within
those reservations after each demand is observed. The output reports
reserved capacity and worst-case shortages. Use `--require-full-service`
to enforce zero shortage throughout the box.

On the small example at switching rate 1, HiGHS reported optimal termination
and a zero relative gap. Under the same box criterion, the robust plan scored
336.68 and the nominal plan scored 333.55. Both had a worst-case total
shortage of 152.92 units. The objective accounts for nominal service value,
reservation and switching costs, and the distribution of penalties across
requests. These single-instance numbers describe the modeled box.

## Budgeted robust routing

Run `python main.py --model robust_budgeted --instance small --seed 42 --gamma 2`.
Gamma is a per-period budget in `[0, number of requests]` and can be fractional.
The output includes fixed routing fractions, nominal flows and nominal shortages.
The capacity guarantee and objective's worst-case shortage penalty apply to
all demands in the budgeted set.

With the same small instance and a switching rate of 1, HiGHS reported optimal
termination at each budget:

| Gamma | Optimized budget-dependent score |
| ---: | ---: |
| 0 | 436.85 |
| 2 | 310.20 |
| 5 | 275.00 |
| 10 | 272.16 |

These scores include penalties evaluated at different uncertainty budgets.
Their differences do not isolate the loss in nominal performance. Gamma 10
protects the routing policy across the entire box. The earlier box model
uses a different policy and cost basis based on absolute reservations.

## Stochastic planning and rolling horizon

~~~bash
python main.py --model stochastic --scenario-count 5 --scenario-seed 123
python main.py --model rolling_horizon --horizon 2 --scenario-seed 123
python experiments/compare_reservations.py
~~~

Stochastic planning chooses one shared reservation before observing demand,
then dispatches within that reservation. For `small` with seed 42, a
reservation rate of 0.5 and a switching rate of 1, the optimum on five
training scenarios was 310.91. On 100 independent held-out draws from the same
synthetic distribution, both plans were scored with the same dispatch and cost rules.

| Reservation strategy | Mean net value | Lowest sampled net value | Mean shortage |
| --- | ---: | ---: | ---: |
| Stochastic | 300.95 | 279.22 | 97.37 |
| Box robust | 293.68 | 272.14 | 102.11 |

The lowest sampled value describes the 100 draws. Box protection applies
to the modeled interval set, including scenarios outside the sample.

Rolling horizon observes current demand, forecasts by persistence and
uses the known capacity calendar. On the same single realized trajectory,
horizons 1, 2 and 3 gave net values 431.47, 431.55 and 431.53, respectively.
These values come from implemented decisions on one trajectory.

## Operational limits and local search

The deterministic Python API takes an `OperationalLimits` object and returns
the allocation and purchased capacity through `solve_operational`. See the
[worked test case](tests/test_operational.py) for the required arrays.
It recovers the hand-computed objective of 22.50 and buys 0.50 units of
elastic capacity. The audited plan keeps half of the first request served
after loss of any individual domain. The same protection is infeasible
when all resources share a domain.

Run `python main.py --model local_search --instance small --seed 42 --max-moves 5`.
At switching rate 1, four accepted moves improved the nominal objective
from 389.73 to 407.33. The exact nominal joint optimum for this example is
436.85. Local search works on the nominal allocation with shortages allowed.
The operational variant is solved with the exact solver.

## Reproducible benchmark

~~~bash
python -m pip install -e '.[dev,experiments]'
python experiments/run_benchmark.py
python experiments/run_sensitivity.py
python experiments/plot_benchmark.py
~~~

The [protocol](docs/experimental_protocol.md) defines training and test
splits, cost units, overload handling and the price of robustness.
The [saved summary](results/benchmark/summary.csv) covers 30 held-out
trajectories per method. The separate upper corner is in
[the full table](results/benchmark/trajectories.csv).

| Policy | Mean realized net value | Mean demand served |
| --- | ---: | ---: |
| Greedy | 346.44 | 70.52% |
| Deterministic | 428.50 | 72.03% |
| Box robust | 428.95 | 70.97% |
| Budgeted robust | 342.96 | 65.85% |
| Stochastic | 441.09 | 72.50% |
| Rolling horizon | 470.12 | 74.88% |
| Local search | 394.00 | 71.04% |

All methods completed every trajectory. With Gamma 2, the raw budgeted
policy exceeded capacity on 2.22% of held-out resource-period rows before
clipping. This evaluation draws from the full box. Rolling horizon
observes demand before taking each decision. These results describe the
synthetic protocol, which gives policies different amounts of recourse.

![Distribution of held-out net value](results/benchmark/figures/11_score_distribution.png)

The [figure directory](results/benchmark/figures) includes 12 PNGs and
10 vector PDFs. The deterministic size ladder reached 20 resources,
50 requests and 7 periods with optimal status on all three seeds.

## Forecasting and allocation quality

~~~bash
python -m pip install -e '.[dev,experiments,forecasting]'
python experiments/run_forecasting.py
~~~

The [forecasting protocol](docs/experimental_protocol.md#forecasting-and-downstream-allocation)
uses consecutive training, calibration and test windows. Five forecasters
supply point predictions and independently calibrated demand boxes to the
same allocation policy. All 30 runs completed with optimal solver status
in each of the 630 period solves.

| Forecast | Test MAE | Test RMSE | Empirical interval coverage | Point net value | Box net value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 1.320 | 1.667 | 91.1% | 3575.90 | 3938.65 |
| Seasonal naive | 1.164 | 1.454 | 91.3% | 3635.94 | 3967.47 |
| Linear regression | 0.843 | 1.034 | 92.9% | 3905.33 | 4049.49 |
| Random forest | 0.879 | 1.102 | 91.6% | 3844.94 | 4046.18 |
| Gradient boosting | 0.878 | 1.091 | 90.2% | 3849.80 | 4047.69 |

Values are means across three synthetic seeds. The linear model led on
mean MAE and mean realized net value. On seed 42 with calibrated boxes,
gradient boosting earned 3569.26 against 3566.68 for the linear model,
despite a higher MAE of 0.896 against 0.824. This illustrates how aggregate
point errors and realized economic decisions can rank forecasts differently.
The [per-run results](results/forecasting/runs.csv) include both metrics.

## Project structure

- `src/resource_allocation/instance.py` defines and validates input arrays.
- `src/resource_allocation/data_generator.py` generates capacity and demand,
  correlated synthetic shocks, costs, compatibility, priorities, uncertainty
  amplitudes and failure-domain labels.
- `src/resource_allocation/models/deterministic.py` builds the single-period model.
- `src/resource_allocation/models/multi_period.py` links period models through flow changes.
- `src/resource_allocation/algorithms/exact_solver.py` runs HiGHS and extracts results.
- `src/resource_allocation/algorithms/greedy.py` builds a feasible allocation without a solver.
- `src/resource_allocation/models/robust_box.py` builds the box counterpart and dispatches reserved capacity.
- `src/resource_allocation/models/robust_budgeted.py` dualizes coupled load and shortage constraints.
- [Mathematical formulation](docs/mathematical_formulation.md) defines the
  nominal objective, units and tight bounds.
- [Development roadmap](ROADMAP.md) lists the planned methods and validation gates.

## Research and learning materials

- [Mathematical formulation](docs/mathematical_formulation.md), [experimental protocol](docs/experimental_protocol.md)
  and [literature review](docs/literature_review.md).
- [Learning guide in French](docs/learning_guide.md) and
  [technical interview preparation](docs/interview_preparation.md), including bilingual pitches.
- [Five executed notebooks](notebooks) and [portfolio copy](docs/portfolio.md).

Use a Jupyter Python kernel from the environment with the full project
extras installed to rerun the notebooks. To rebuild the report tables and
the PDF with a local TeX Live installation, run the following from the
repository root.

~~~bash
python experiments/export_report_tables.py
latexmk -pdf -outdir=/tmp/resource-allocation-report docs/report.tex
~~~

For Overleaf, keep the `docs/` and `results/` directory layout, select
`docs/report.tex` as the main document and compile with pdfLaTeX.

## Limitations and research directions

The data are entirely synthetic, with three infrastructure seeds in the
main benchmark. The comparison uses different levels of information and
recourse, and the size ladder stops at 20 resources, 50 requests and
seven periods. Operational resilience models a single domain loss without
rerouting. Stochastic planning is risk-neutral. Forecast intervals have
empirical marginal coverage. Large neighborhood search, CVaR, richer
fault recourse and decision-focused training remain extensions. See the
[research roadmap](ROADMAP.md) and [scientific report](docs/report.pdf)
for the assumptions and results.
