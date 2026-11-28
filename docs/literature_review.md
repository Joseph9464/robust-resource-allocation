# Literature review

Cattrysse and Van Wassenhove survey the generalized assignment problem,
where each job is assigned to one capacitated agent. Here each request may
split across several resources, giving the nominal model a flow
interpretation. Binary activations become substantive with isolation.
Switching charges couple periods. Sethi and Sorger formalize
rolling-horizon decision making. This project uses a truncated
deterministic solve with a persistence forecast, and tests that future
demand cannot affect earlier implemented decisions.

Ben-Tal, El Ghaoui and Nemirovski develop robust counterparts and
recourse. The box formulation here uses the monotone shortage function
to reduce interval protection to the upper corner. Bertsimas and Sim
derive budgeted protection and study its application to discrete
optimization and network flows. This project applies their
support-function dualization to a coupled resource load and a weighted
shortage term under fixed routing fractions.

Birge and Louveaux develop two-stage stochastic programming. Here a
shared reservation and scenario-specific dispatch realize that
structure. The finite scenario distribution approximates expected
performance. A separate held-out evaluation compares allocations
and reports the upper corner as a stress case.

Elmachtoub and Grigas formalize predict-then-optimize with a decision
loss. Wilder, Dilkina and Tambe study training predictors through
downstream combinatorial decisions. This project fits conventional
predictors on forecast targets and separately evaluates allocation
quality. The observed ranking inversions motivate future experiments
with a downstream training objective.

The project applies established formulations and contributes a
reproducible implementation and comparative synthetic experiments.

## References

1. D. G. Cattrysse and L. N. Van Wassenhove (1992). *A survey of algorithms for the generalized assignment problem*. European Journal of Operational Research, 60(3), 260–272.
2. S. P. Sethi and G. Sorger (1991). *A theory of rolling horizon decision making*. Annals of Operations Research, 29, 387–415.
3. D. Bertsimas and M. Sim (2003). *Robust discrete optimization and network flows*. Mathematical Programming, 98, 49–71.
4. D. Bertsimas and M. Sim (2004). *The price of robustness*. Operations Research, 52(1), 35–53.
5. A. Ben-Tal, L. El Ghaoui and A. Nemirovski (2009). *Robust Optimization*. Princeton University Press.
6. J. R. Birge and F. Louveaux (2011). *Introduction to Stochastic Programming*, 2nd ed. Springer.
7. A. N. Elmachtoub and P. Grigas (2022). *Smart “Predict, then Optimize”*. Management Science, 68(1), 9–26.
8. B. Wilder, B. Dilkina and M. Tambe (2019). *Melding the Data-Decisions Pipeline: Decision-Focused Learning for Combinatorial Optimization*. Proceedings of the AAAI Conference on Artificial Intelligence, 33(1), 1658–1665.
