from itertools import combinations
import numpy as np
import pytest
from robust_sensing.benchmarks import benchmark, DOMAINS
from robust_sensing.risk import InformationModel
from robust_sensing.optimize import solve
from robust_sensing.evaluation import run_study, empirical_evaluation


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("objective", ["mean", "worst", "cvar"])
def test_branch_bound_matches_independent_powerset(domain, objective):
    p = benchmark(domain, budget_j=2.5)
    m = InformationModel(p)
    groups = sorted(g.name for g in p.groups)
    candidates = []
    for k in range(len(groups)+1):
        for chosen in combinations(groups, k):
            v = m.evaluate(p.sensor_union(chosen))
            if v.energy_j <= p.budget_j:
                candidates.append((v.objective(objective), v.energy_j, k, chosen))
    best = min(candidates)
    exact = solve(m, objective)
    assert exact.groups == best[3]
    assert exact.value == best[0]
    assert solve(m, objective, "exhaustive").groups == best[3]


@pytest.mark.parametrize("budget", [0, 1.8, 3, 4.5])
def test_heuristics_feasible_and_local_improvement(budget):
    m = InformationModel(benchmark(budget_j=budget))
    exact, greedy, local = [solve(m, "cvar", method)
                            for method in ("branch_bound", "greedy", "local_search")]
    assert all(s.evaluation.energy_j <= budget for s in (exact,greedy,local))
    assert exact.value <= local.value <= greedy.value
    if budget == 0:
        assert exact.groups == ()


def test_empirical_error_matches_bayesian_trace_in_large_synthetic_sample():
    m = InformationModel(benchmark())
    names = solve(m).sensors
    empirical = empirical_evaluation(m, {"chosen": names, "identical": names}, samples=4000, seed=8)
    assert empirical["chosen"] == empirical["identical"]
    for row in empirical["chosen"]["scenario_results"]:
        assert row["mean_squared_l2_error"] == pytest.approx(row["predicted_posterior_trace"], rel=.10)


def test_study_is_reproducible_and_gaps_are_objective_matched():
    p = benchmark(budget_j=2.0)
    a = run_study(p, samples=50, seed=11, verify_exhaustive=True)
    assert a == run_study(p, samples=50, seed=11, verify_exhaustive=True)
    for name, sol in a["solutions"].items():
        assert sol["evaluation"]["energy_j"] <= p.budget_j
        assert sol["relative_objective_gap"] >= -1e-12
        if name.startswith("exact_"):
            assert sol["relative_objective_gap"] == 0


def test_greedy_trap_has_analytic_nonzero_gap_and_local_exchange_repairs_it():
    from robust_sensing.benchmarks import greedy_trap
    m = InformationModel(greedy_trap())
    exact, greedy, local = [solve(m, "cvar", method)
                            for method in ("branch_bound", "greedy", "local_search")]
    assert exact.groups == ("other", "precise")
    assert greedy.groups == ("cheap", "other")
    assert exact.value == pytest.approx(2/11)
    assert greedy.value == pytest.approx(1/6 + 1/11)
    assert (greedy.value-exact.value)/exact.value == pytest.approx(5/12)
    assert local.groups == exact.groups
    assert local.value == exact.value
