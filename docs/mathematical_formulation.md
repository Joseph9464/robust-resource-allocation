# Nominal many-to-many allocation

## Sets and units

Let $I$ be the resources, $J$ the requests and $T$ the planning periods.
The deterministic solver uses one period selected by the caller. The generator already produces multiple periods.

| Symbol | Meaning |
| --- | --- |
| $C_{it}$ | Available quantity of resource $i$ in period $t$ |
| $d_{jt}$ | Nominal required quantity of request $j$ |
| $a_{ij}$ | Boolean compatibility between resource and request |
| $v_j$ | Value per unit served |
| $p_j$ | Penalty per unit unmet |
| $c_{ij}$ | Cost per unit allocated |

All quantities use a common resource unit. Economic coefficients use a common currency per unit.
Priorities influence generated penalties. The nominal objective uses those penalties directly.
Uncertainty amplitudes and failure-domain labels are metadata for later formulations.

## Decisions and constraints

For one period, suppress the time index. Let $x_{ij}$ be a binary activation,
$y_{ij}\ge 0$ the quantity on that assignment and $u_j\ge 0$ the unmet quantity.

$$
\begin{aligned}
\max\quad &\sum_{j\in J} v_j(d_j-u_j)-\sum_{i\in I,j\in J}c_{ij}y_{ij}
            -\sum_{j\in J}p_j u_j \\
\text{s.t.}\quad &\sum_{j\in J}y_{ij}\le C_i &&\forall i\in I,\\
&\sum_{i\in I}y_{ij}+u_j=d_j &&\forall j\in J,\\
&x_{ij}\le a_{ij} &&\forall i,j,\\
&0\le y_{ij}\le \min(C_i,d_j)x_{ij} &&\forall i,j.
\end{aligned}
$$

Every individual flow is bounded by both the source capacity and the target
demand, so the activation bound follows directly from the first two rows.
The equality prevents excess service. A mandatory request can be represented
by fixing its shortage to zero. With all shortages allowed, zero allocation
and full shortage form a feasible baseline.

Positive flow implies activation. The reverse implication requires a physical
minimum transfer or a secondary criterion minimizing gratuitous activations.
In the single-period base model, activation can be eliminated unless further
restrictions or costs use it. The continuous flow problem then has an LP
formulation. The binary decisions become substantive with switching costs or
other discrete restrictions.

The objective counts earned value and an additional shortfall penalty. The
marginal benefit of serving one more unit on an edge is therefore
$v_j+p_j-c_{ij}$. Vary $p_j$ relative to $v_j$ in sensitivity analysis to
distinguish quality-of-service policy from monetary estimates.

## Verified example

One request needs 5 units. Two compatible resources supply capacities 2 and 4
at costs 1 and 3 per unit. With per-unit value 4 and shortage penalty 2, allocate
2 and 3 units respectively. Shortage is zero and net value is
$4(5)-1(2)-3(3)=9$. The cheaper source saturates first, and both sources have
positive marginal benefit.

## Solver implementation

Pyomo only creates variables for compatible links with a positive activation
bound. Links omitted from the model carry zero flow. The full-service flag sets
every shortage bound to zero. The reported relative gap is
`max(0, upper_bound - incumbent) / abs(incumbent)` when both values exist and
the incumbent is nonzero. For a zero incumbent, the gap is zero when the bound
closes and unavailable otherwise. HiGHS termination and its numerical
tolerances govern the optimal status.

## Multi-period extension

Repeat the nominal constraints for each period with its own capacities,
demands and edge bounds. For a transition into period $t>0$, use the
nonnegative variable $z_{ijt}$ and impose

$$
\begin{aligned}
z_{ijt} &\ge y_{ijt}-y_{ij,t-1},\\
z_{ijt} &\ge y_{ij,t-1}-y_{ijt}.
\end{aligned}
$$

Maximize the sum of nominal operating objectives minus
$\kappa\sum_{i,j,t>0}z_{ijt}$, where $\kappa\ge 0$ is a uniform rate in currency
per unit of flow change. For positive $\kappa$, every optimum sets
$z_{ijt}=|y_{ijt}-y_{ij,t-1}|$. For zero rate the implementation omits the
transition variables and constraints. With a single period, the transition
sum is empty and the nominal formulation is recovered.

Treat an unavailable edge as zero flow. Starting or ending an allocation
between periods counts as a change. Moving a unit from one edge to another
counts on both edges. There is no initial or terminal charge, and binary
edge toggles have no separate fee. Quantity variation alone leaves the
activation binaries eliminable in this formulation.

To compare strategies, use each independently solved period's allocation and
evaluate the combined plan under the same joint objective. This produces a
feasible benchmark when every period has an incumbent. The joint optimum
weakly dominates the evaluated benchmark because the joint model can select
that same plan.

In the two-period test, the cheap resource becomes unavailable in period 1.
The independent plan has operating value 18 and pays for 2 units of change.
At rate 3 its net value is 12. The optimal joint plan uses the other resource
in both periods, earning net value 16 with no change.

## Greedy baseline and LP relaxation

For a single period with shortages allowed, start with full shortage and zero
allocation. On a compatible link, the gain from serving an extra unit is
$v_j+p_j-c_{ij}$. Sort links with positive gain by decreasing request priority,
then decreasing gain, then increasing resource and request indices for
reproducibility. Assign the smaller of residual resource capacity and
residual request demand on each visited link. Both residuals remain
nonnegative, and the leftover request demand gives the shortage that satisfies
the balance equation. The order need not maximize total value since an
early assignment can consume capacity needed by a more valuable later link.

With $E$ compatible links of positive marginal gain, dense input scanning
takes $O(|I||J|)$ time and sorting takes $O(E\log E)$ time. Filling the links
takes $O(E)$ time. The dense allocation and gain arrays use
$O(|I||J|)$ memory.

The LP replaces each $x_{ij}\in\{0,1\}$ with $0\le x_{ij}\le 1$.
For maximization its proved optimum is an upper bound on the integer
optimum. In both current nominal models the bound is exact because setting
$x=1$ on positive-flow links and $x=0$ elsewhere preserves every relaxed
allocation and its objective, including flow-based switching charges.
This argument depends on activations appearing only in the link constraints.
Discrete constraints or costs on the activations could yield a positive gap.

The absolute integrality gap is the LP optimum minus the MILP optimum for
the same data and objective. Both optima must be certified to report that
gap using the two objective values. The comparison allows for floating-point
rounding. A merely feasible LP incumbent is not used as an upper bound.

## Box uncertainty with fixed reservations

Let nominal demand be $d_{jt}$ and its deviation be $\Delta_{jt}\ge0$.
Demand lies in the product of intervals with lower endpoints
$\max(0,d_{jt}-\Delta_{jt})$ and upper endpoints
$\bar d_{jt}=d_{jt}+\Delta_{jt}$. The upper corner is admissible, so simultaneous
peaks must be considered. Capacities and compatibility are deterministic.

Reserve $y_{ijt}\ge0$ before observing demand and write
$q_{jt}=\sum_i y_{ijt}$ for the total reservation. Realized service may use
any amount up to the reservation after observing the current demand
$\xi_{jt}$. For example, dispatch on each reserved link in proportion to its
reservation, scaling by $\min(q_{jt},\xi_{jt})/q_{jt}$ for $q_{jt}>0$ and
dispatching zero otherwise. Since link-level dispatch never exceeds the
reservation, the same capacity and compatibility constraints apply.

The smallest possible realized shortage is $(\xi_{jt}-q_{jt})_+$.
Thus a nonnegative shortage cap $u_{jt}$ is valid for every realization
if and only if $q_{jt}+u_{jt}\ge\bar d_{jt}$. This follows from
monotonicity in $\xi_{jt}$ and attainment at the upper corner.
The model restricts reservations to $q_{jt}\le\bar d_{jt}$ and reports the
tight cap through $q_{jt}+u_{jt}=\bar d_{jt}$. The reservation limit is a
modeling convention. Removing that limit could permit excess reservations
to smooth changes and reduce switching costs. Full robust service fixes
$u_{jt}=0$ throughout.

Introduce $s_{jt}\in[0,d_{jt}]$ with $s_{jt}\le q_{jt}$ and maximize

$$
\sum_{j,t}(v_js_{jt}-p_j u_{jt})
-\sum_{i,j,t}c_{ij}y_{ijt}-\kappa\sum_{i,j,t>0}z_{ijt}.
$$

Since $v_j\ge0$, nominal credited service can be taken as
$s_{jt}=\min(d_{jt},q_{jt})$. The objective combines nominal service revenue
with worst-case shortage penalties, reservation costs and changes in
reservations. It is the exact counterpart for this service and risk
criterion. Realized dispatch has no separate switching fee. When all
deviations vanish, the nominal model is recovered.

This protection can be conservative when demands are unlikely to peak
simultaneously or when capacity could be reassigned adaptively across
requests. Box intervals include no probabilities. The coincidence of
all peaks follows from the uncertainty set, independent of how the
synthetic nominal data were generated.

## Budgeted uncertainty with fixed routing fractions

For each period, let $\xi_{jt}=d_{jt}+\Delta_{jt}e_{jt}$, where
$|e_{jt}|\le1$, $\sum_j|e_{jt}|\le\Gamma$ and $\xi_{jt}\ge0$.
The same budget applies separately to each period. A routing policy fixes
fractions $r_{ijt}\ge0$ before demand is revealed. It routes
$r_{ijt}\xi_{jt}$ after observing request $j$ in period $t$. Only compatible
links have fractions and $\sum_i r_{ijt}\le1$. Full service sets that sum
to one for requests that can be positive. Planned nominal flow is
$y_{ijt}=d_{jt}r_{ijt}$.

For resource $i$, capacity is a coupled uncertain row. Its worst-case
load is $\sum_j d_{jt}r_{ijt}+H_\Gamma(a)$, with
$a_j=\Delta_{jt}r_{ijt}$ and

$$
H_\Gamma(a)=
\max_{0\le e_j\le1,\ \sum_j e_j\le\Gamma}\ \sum_j a_j e_j
=\min_{\lambda,\mu\ge0}
\left\{\Gamma\lambda+\sum_j\mu_j:\lambda+\mu_j\ge a_j\quad\forall j\right\}.
$$

All coefficients are nonnegative, so adverse realizations can be chosen
nonnegative. The inner LP is feasible and bounded, which gives equality
by strong duality. A capacity constraint can therefore use dual variables
$\lambda_{it},\mu_{ijt}$ and impose
$\sum_j d_{jt}r_{ijt}+\Gamma\lambda_{it}+\sum_j\mu_{ijt}\le C_{it}$.
Each row must individually hold for every realization. Different rows can
have different worst-case realizations. For fractional $\Gamma$, the
support function adds the largest $\lfloor\Gamma\rfloor$ coefficients and
the fractional part of the next one, if present.

The shortage fraction is $\alpha_{jt}=1-\sum_i r_{ijt}$. The worst-case
weighted shortage in period $t$ is $\sum_j p_j d_{jt}\alpha_{jt}$
plus $H_\Gamma(a)$ with $a_j=p_j\Delta_{jt}\alpha_{jt}$. An independent
dual block for this support function enters the objective as a penalty.
The timewise uncertainty sets form a Cartesian product, so these period
penalties sum to the horizon worst case. Revenue, flow cost and switching
cost use nominal flows. The guarantee covers the specified routing
policy and capacities. Adaptive changes to the fractions and scenario
costs on actual dispatch would require a different formulation.

At $\Gamma=0$ the nominal model is recovered. At $\Gamma=|J|$ the policy
is protected against the entire demand box. This endpoint uses fixed
routing fractions and nominal flow costs. The phase 5 box model uses
fixed absolute reservations and charges for those reservations, so the
two objectives and feasible policy classes can differ.

For the small analytical case with one resource, two nominal demands of 5,
two deviations of 2 and capacity 12, full service requires
$10+2\Gamma\le12$. The test suite checks the threshold and fractional
budgets. The underlying budget dualization follows Bertsimas and Sim,
*The Price of Robustness* (Operations Research, 2004).

## Two-stage stochastic reservations

Let $D^s_{jt}$ be scenario demand with probability $\pi_s>0$ and
$\sum_s\pi_s=1$. Choose a shared reservation tensor $q_{ijt}$ before
knowing the scenario. Apply compatibility and capacity constraints to
$q$, with $\sum_i q_{ijt}\le\max_s D^s_{jt}$. In scenario $s$, dispatch
$0\le y^s_{ijt}\le q_{ijt}$ and enforce
$\sum_i y^s_{ijt}+u^s_{jt}=D^s_{jt}$. Full service fixes $u^s=0$ for the
supplied scenarios. The shared tensor enforces first-stage
non-anticipativity. Given the reservation, recourse separates by period,
so its implementation only needs current demand.

With reservation rate $\rho$ and switching rate $\kappa$, maximize

$$
\sum_s\pi_s\left[
  \sum_{j,t}v_j(D^s_{jt}-u^s_{jt})-\sum_{j,t}p_j u^s_{jt}
  -\sum_{i,j,t}c_{ij}y^s_{ijt}
\right]
-\rho\sum_{i,j,t}q_{ijt}
-\kappa\sum_{i,j,t>0}|q_{ijt}-q_{ij,t-1}|.
$$

The finite distribution approximates expected performance. The supplied
generator samples shocks independently and clips negative demand at zero.
The stochastic objective is risk-neutral. Sampled full service gives no
guarantee outside the supplied scenarios. The held-out experiment scores
both fixed plans under this same dispatch objective. Optimal recourse
fills the lowest-cost reserved links for a request while the marginal
service gain is positive because capacities already hold for the reservations.

## Rolling horizon with demand persistence

At time $t$, observe $D_{\cdot t}$ and forecast demand for every later
period in the truncated horizon by repeating this observation. The
capacity calendar is assumed known. Solve the deterministic model on the
horizon and apply only its first-period allocation. From the second
step onward, charge for changes from the immediately preceding applied
allocation, including closures on links unavailable at the current step.
The implementation scores only realized service, cost, shortage and changes
on applied decisions. A missing incumbent stops implementation and returns
the completed prefix. With mandatory service, an infeasible forecast
can stop a solve even if its current period alone would have been feasible.

## Operational constraints

The deterministic operational variant adds four constraints. Let $e_{it}$
be elastic capacity acquired at unit cost $g_{it}$, bounded by
$0\le e_{it}\le\bar e_{it}$. Base capacity becomes
$\sum_j y_{ijt}\le C_{it}+e_{it}$. Link activation bounds use
$\min(C_{it}+\bar e_{it},d_{jt})$ and the objective subtracts
$\sum_{i,t}g_{it}e_{it}$. Purchases apply to the selected period and do
not carry over. They increase quantity capacity while bandwidth remains
bounded separately.

For every isolated pair $(j,k)$, impose $x_{ijt}+x_{ikt}\le1$ for each
resource and period. A positive flow implies activation, so the pair
cannot share a resource. If $b_j$ is bandwidth per unit of request $j$
and $B_{it}$ is resource bandwidth, impose
$\sum_j b_jy_{ijt}\le B_{it}$.

Let $g(i)$ identify the failure domain of resource $i$, and
$\rho_j\in[0,1]$ be the fraction of nominal demand that must remain
served. For every single failed domain $f$, impose
$\sum_{i:g(i)\ne f} y_{ijt}\ge \rho_j d_{jt}$. This is a surviving-flow
guarantee with no rerouting. Two resources in the same domain can both
be lost together. A positive survival fraction with positive demand
requires service on distinct domains. Large survival fractions can be
infeasible because nominal flow never exceeds demand.

The independent checker recomputes demand balance, compatibility,
capacities, purchased capacity bounds, bandwidth, isolation of positive
flows and surviving service directly from the returned arrays.

## Local search

Start with the greedy allocation in every period. At each iteration,
enumerate quantity moves within one period: add on a compatible edge,
remove an edge's flow, swap flow between requests on one resource, or
reassign a request's flow across compatible resources. Each move transfers
the maximum amount allowed by the relevant residual quantities. Select the
best strictly improving feasible candidate under the joint objective,
including switching charges. Stop after the configured number of accepted
moves or when this neighborhood has no improving candidate. This nominal
search allows shortage and does not enforce the operational extension.
