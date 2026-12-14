"""Paired Monte Carlo evidence and exact-reference optimization gaps."""
from __future__ import annotations
from dataclasses import asdict
import numpy as np
from .model import count
from .risk import InformationModel, cvar
from .optimize import solve


def empirical_evaluation(model, sensor_sets, *, samples=500, seed=7):
    """Sample the Gaussian prior and sensor noise once per scenario.

    Each selected union sees a subset of the very same whitened observations.
    The estimator is explicitly scenario-informed: it knows the realized A,
    noise multiplier and outages. It estimates x[0], not the terminal state.
    """
    count(samples, "samples")
    count(seed, "seed", 0)
    problem = model.problem
    rng = np.random.default_rng(seed)
    reports = {name: [] for name in sensor_sets}
    for i, scenario in enumerate(problem.scenarios):
        X = rng.multivariate_normal(np.zeros(problem.dimension),
                                    problem.prior_covariance, size=samples)
        all_H = model.observation_matrix(model.names, i)
        Y = X @ all_H.T + rng.standard_normal((samples, len(all_H)))
        for name, sensors in sensor_sets.items():
            sensors = frozenset(sensors)
            indices = []
            offset = 0
            for sensor in model.names:
                size = len(model.rows[i][sensor])
                if sensor in sensors:
                    indices.extend(range(offset, offset+size))
                offset += size
            H = all_H[indices]
            precision = model.prior_precision + H.T @ H
            estimates = np.linalg.solve(precision, H.T @ Y[:,indices].T).T
            squared = np.sum((estimates-X)**2, axis=1)
            reports[name].append({
                "scenario": scenario.name,
                "probability": scenario.probability,
                "mean_squared_l2_error": float(squared.mean()),
                "rmse_per_state": float(np.sqrt(squared.mean()/problem.dimension)),
                "predicted_posterior_trace": model.evaluate(sensors).losses[i],
            })
    output = {}
    for name, rows in reports.items():
        losses = [r["mean_squared_l2_error"] for r in rows]
        probs = model.probabilities
        output[name] = {
            "scenario_results": rows,
            "weighted_rmse_per_state": float(np.sqrt(np.dot(losses, probs)/problem.dimension)),
            "worst_scenario_mean_squared_l2_error": max(losses),
            "cvar_scenario_mean_squared_l2_error": cvar(losses, probs, model.alpha),
        }
    return output


def run_study(problem, *, alpha=.9, samples=500, seed=7, verify_exhaustive=False):
    """Compare objectives using exact references and approximate CVaR methods."""
    model = InformationModel(problem, alpha)
    solutions = {}
    for objective in ("mean", "worst", "cvar"):
        solutions["exact_"+objective] = solve(model, objective, "branch_bound")
    for method in ("greedy", "local_search"):
        solutions[method+"_cvar"] = solve(model, "cvar", method)
    if verify_exhaustive:
        for objective in ("mean", "worst", "cvar"):
            oracle = solve(model, objective, "exhaustive")
            if oracle.groups != solutions["exact_"+objective].groups:
                raise RuntimeError("branch-and-bound and exhaustive oracle disagree")

    empirical = empirical_evaluation(
        model, {name: sol.sensors for name, sol in solutions.items()},
        samples=samples, seed=seed,
    )
    rows = {}
    for name, sol in solutions.items():
        reference = solutions["exact_"+sol.objective].value
        rows[name] = {
            **asdict(sol),
            "objective_value": sol.value,
            "absolute_objective_gap": sol.value-reference,
            "relative_objective_gap": (sol.value-reference)/reference if reference > 0 else None,
            "monte_carlo": empirical[name],
        }
    return {
        "protocol": "finite-scenario-robust-sensing-v0.1",
        "boundary": "Synthetic initial-state estimation with known realized scenario; no process noise or calibrated hardware energy.",
        "alpha": alpha, "samples_per_scenario": samples, "seed": seed,
        "horizon": problem.horizon, "budget_j": problem.budget_j,
        "prior_covariance": problem.prior_covariance.tolist(),
        "sensors": [asdict(s) for s in problem.sensors],
        "groups": [asdict(g) for g in problem.groups],
        "scenarios": [{**asdict(s), "A": s.A.tolist()} for s in problem.scenarios],
        "exhaustive_crosscheck": verify_exhaustive,
        "solutions": rows,
    }
