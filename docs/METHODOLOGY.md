# Methodology: finite-scenario robust sensor-group design

## 1. Decision and uncertainty

Given sensors i, candidate nonempty groups G, and nonnegative sensor costs e_i, select a subset of groups B. Its deployed sensor set is U(B), the union of their members. The budget constraint is sum(i in U(B)) e_i <= E. Overlap is charged once; groups themselves have no independent activation cost. A group is a deployment unit, not an online switching action. Unavailable members produce no observations in a realized scenario; the deployment cost is not refunded.

The uncertainty space is a finite distribution of mutually exclusive scenarios s with strictly positive normalized probabilities p_s. Each scenario specifies the discrete state transition matrix A_s, the set of unavailable sensors and a positive multiplier for all measurement noise variances. Correlated failures are represented explicitly by joint outages, not independent Bernoulli approximations. The selector sees the distribution but not its realized scenario.

## 2. Estimation model

Let x0 be Gaussian with zero mean and positive definite covariance P0. The deterministic linear trajectory is x_t = A_s^t x0. An available sensor i observes h_i x_t + v_it, where v_it is conditionally independent, zero-mean Gaussian with variance r_i times the scenario noise multiplier. Samples are collected for t=0,...,T-1. This is **batch initial-state estimation**, not filtering of a process-noise-driven state.

Stack noise-whitened observations H_s(U), Y_s(U). Each sensor provides a positive-semidefinite information block B_si = H_si^T H_si. For unavailable sensors the block is zero. The posterior covariance and posterior mean are

    J_s(U) = inv(P0) + sum(i in U) B_si
    P_s(U) = inv(J_s(U))
    xhat0 = solve(J_s(U), H_s(U)^T Y_s(U))

The SPD prior makes the posterior well-defined even with no observations. Trace(P_s) equals the conditional Bayesian mean squared L2 error of the posterior mean **under the specified matched Gaussian model**. Observation rank is reported separately because a proper prior does not establish full observability.

## 3. Risk objective

Let l_s=trace(P_s(U)). Three objectives are implemented:

- expected loss = sum_s p_s l_s;
- worst case = max_s l_s;
- CVaR_alpha = (1/(1-alpha)) times the probability-weighted upper-tail sum of losses, alpha in [0,1).

The CVaR computation sorts losses descending and consumes exactly 1-alpha of probability mass, including a fraction of the final atom when necessary. It is equivalent to minimizing over eta the expression eta + sum_s p_s max(l_s-eta,0)/(1-alpha). At alpha=0 the result equals the expected loss.

## 4. Optimization and exact reference

At each branch-and-bound node, B is the chosen group subset, U its union, and R the remaining group suffix. The free-sensor relaxation grants every sensor in U union U(R) at no additional cost. Its risk is an optimistic lower bound on any feasible descendant: adding PSD information increases J in Loewner order, so the inverse decreases, and every scenario trace is nonincreasing. Mean, maximum and CVaR preserve componentwise monotonicity. Nonnegative costs also make an over-budget node impossible to repair by adding groups.

The solver prunes a risk bound only if it is strictly worse than the incumbent by a conservative relative numerical tolerance. Ties are resolved by objective, energy, group count and sorted group names. Search is exponential in the worst case; exact routines are restricted to 22 groups. No claim of exact real-arithmetic certification is made. Exhaustive search omits the optimistic risk pruning, and tests independently enumerate all subsets using itertools.combinations.

Greedy iteratively selects the feasible addition with the largest objective decrease per marginal union-energy cost. Zero-cost improving additions receive priority. Local search starts from greedy and checks additions, removals and one-for-one exchanges until no lexicographic improvement exists. It has no global approximation guarantee. Report absolute and relative gaps against the exact reference for the **same objective**.

## 5. Paired evaluation

For each scenario generate independent x0 samples from the prior and whitened noise for every available sensor using a fixed seed. Every policy receives the same latent initial states and the same sensor-noise samples for its selected subset. The estimator is given the scenario identity, including realized A, measurement variance and availability; unknown-scenario inference is outside scope.

The experiment reports per-scenario empirical mean squared L2 error, RMSE per state, predicted trace, weighted RMSE, worst scenario empirical mean squared error and CVaR over scenario-level empirical means. These tail statistics concern the **distribution of conditional scenario means**, not the distribution of individual squared errors. The same seed, budget, horizon and scenario distribution are used for all methods in an instance. Monte Carlo evidence checks agreement with the assumed model, not performance on a physical CPS.

Default synthetic probabilities: nominal 0.50, coupling shift 0.20, common bus loss 0.15, combined model shift/loss 0.10, rare multi-loss 0.05. Full matrices, costs, sensor rows, group membership and exact probabilities are serialized in every report. No probabilities are inferred from real failure records.

## 6. Reproduce and extend

Run the default nine-instance study with --verify-exhaustive. Record commit SHA, Python/NumPy versions, seed, samples, horizon, alpha and budget. Compare equal objectives and inspect mean/worst/CVaR trade-offs, rank degradation, and actual positive heuristic gaps. A zero observed gap does not prove heuristic optimality beyond that instance.

Future work: uncertain realized-model estimation, process noise and filtering, distributionally robust scenario probabilities, scalable mixed-integer relaxations, and held-out scenario generation. These are not implemented in v0.1.

## 7. Analytic optimizer diagnostic

A two-state, identity-dynamics, one-step model with prior covariance I and budget 2.2 includes a cheap state-0 sensor (variance 0.2, cost 0.6), a precise state-0 sensor (variance 0.1, cost 1.1) and a state-1 sensor (variance 0.1, cost 1.1). Singleton groups isolate the optimizer behavior. The cheap sensor has the greatest initial information gain in posterior-trace units per joule. Greedy consequently selects cheap plus other, yielding trace 1/6 + 1/11. Exact selection uses precise plus other, yielding trace 2/11. The relative gap is (1/6 - 1/11)/(2/11) = 5/12, about 41.67%. A one-group exchange recovers the optimum on this constructed instance. It is a diagnostic, not an additional physical domain, and does not prove local search is universally optimal. The CLI exports it separately as greedy_trap.
