# Experimental protocol

The phase 9 benchmark uses seven policies on three independently generated
small instances. For each seed, stochastic fitting uses five draws from
one random stream. All methods share ten evaluation trajectories from a
different stream. The all-upper box corner is scored separately and does
not enter the held-out summary. Within-instance draws share the same
infrastructure, so the 30 rows per method are descriptive observations.
The benchmark does not estimate confidence intervals.

For determinism, greedy, local search, box and stochastic plans, evaluate
the computed flow as fixed link reservations and scale each request
proportionally to its realized demand when needed. The budgeted policy
uses its fixed routing fractions. Its raw capacity violation rate is the
fraction of resource-period rows exceeding available capacity by more than
1e-7 units. To simulate a feasible fallback, proportionally scale all raw
flows on an overloaded resource in the affected period. The independent
checker audits every implemented trajectory. Rolling horizon observes the
current trajectory one period at a time, runs its optimization online and
has more recourse than the fixed reservation policies.

Every method is scored using realized service revenue, allocation costs,
shortage penalties and the absolute variation of delivered flow. The common
score excludes reservation fees. The stochastic training objective includes
a reservation fee and is stored separately, as are the other method-specific
objectives. A changed-link count records resource–request pairs with flow
variation above tolerance on each transition. Surviving demand fraction
sums, across requests and periods, each request's minimum surviving
quantity over individual domain failures, divided by aggregate demand.
This minimum can use a different failed domain for each request. It
describes realized flows with no rerouting.

Fixed-policy fits are timed once per seed. Dispatch is timed per trajectory,
including all online solves for rolling horizon and excluding scoring.
The scaling ladder records HiGHS wrapper elapsed time and the termination
status for each solve. Timing is machine dependent. The five-second default
limits each solve. Trajectories without a complete incumbent are retained
with statuses and excluded from score averages.

Sensitivity changes one factor at a time. For uncertainty and budget
levels, evaluation keeps the demand distribution fixed. Size changes
regenerate instances with the same seeds and change the total demand and
capacity scale, so across-size raw objective values are descriptive.
Switching-rate sensitivity evaluates costs at each displayed rate.
The resilience sweep applies the requirement to every request. In this
sample, positive requirements were infeasible on all three seeds.
Compatibility and failure-domain diversity can prevent universal coverage.

For a given budget, define price of robustness as the proved nominal
optimum minus the value of the optimized robust policy evaluated on
nominal demand and costs. Only pairs of certified optima contribute.
The maximization convention puts nominal opportunity cost on the vertical
axis. This is separate from the budget-dependent objective, which uses
worst-case penalties. The nominal opportunity cost need not be monotonic
because the optimized robust policies trade off service and penalties
differently across budgets.

Figures use the saved trajectory, sensitivity and scaling tables.
Allocation illustrations use the deterministic plan on the first held-out
trajectory of the first seed. The cost–service scatter shows the observed
policies and does not infer a Pareto frontier.

## Forecasting and downstream allocation

For each of the three seeds, generate 98 consecutive synthetic periods.
Fit on the first 56, calibrate intervals on the following 21, and evaluate
on the final 21. Models stay frozen after fitting. At each forecast origin
the input can include earlier calibration and test observations, since
those observations precede the target at that origin.

The naive baseline repeats the previous observation and seasonal naive
repeats lag seven. The pooled regression models use lags one, two and
seven, trailing means over three and seven periods, weekly sine and
cosine features and request indicators. Models and hyperparameters are
fixed before the test period. Forecasts are clipped at zero.

For each request, sort the absolute calibration residuals and select rank
$\lceil (n+1)0.90\rceil$ with one-based indexing. This radius defines an
interval centered on the point forecast, with a lower endpoint truncated
at zero. Coverage in the results is empirical marginal coverage across
request-period entries. A chronological, potentially dependent series
does not justify an exchangeability-based finite-sample guarantee.
Marginal intervals also provide no 90% simultaneous coverage guarantee.

Before observing demand, plan one period with either zero radius or the
calibrated radius as the box deviation. The optimization charges for
changes from the preceding reservation and credits nominal forecast service.
After demand is observed, dispatch within the reserved capacity. The shared
evaluation metric charges for changes in realized flow. This experiment
compares decision quality under a fixed optimizer and dispatch policy.
It does not fit a model to an allocation loss. Decision-focused learning,
where the downstream objective informs model training, remains a research
direction.

## Interpreting synthetic instances

The generator uses one abstract distribution. Its quantities can be mapped
to network link capacity and traffic, server capacity and workloads, shared
infrastructure capacity and services, or campaign inventory and delivery
requests. For a particular application, choose a common accounting unit,
define compatibility and estimate cost per unit from that application.
The current data do not emulate application-specific traffic or market
behavior. Single-domain failure stress checks remove the resources carrying
that domain label and score the service that survives.
