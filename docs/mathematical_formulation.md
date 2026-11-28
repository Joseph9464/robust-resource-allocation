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
