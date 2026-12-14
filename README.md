# Risk-Aware Robust Sensor Group Selection for Cyber-Physical Systems

[![CI](https://github.com/Hirakhyzer/risk-aware-robust-sensor-group-selection-cps/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirakhyzer/risk-aware-robust-sensor-group-selection-cps/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Scope](https://img.shields.io/badge/scope-synthetic%20research-orange)

**Risk-aware, budget-constrained selection of overlapping sensor groups under uncertain physical dynamics and correlated sensor outages.**

## Research question

Can a static sensor-group deployment minimize the tail risk of initial-state estimation uncertainty without exceeding a sensing-energy budget?

This complements [physics-guided sensor-group selection](https://github.com/Hirakhyzer/physics-guided-sensor-group-selection) and [energy-aware sensor-group scheduling](https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps). It studies a deployment decision made *before* the uncertainty scenario is revealed, using joint scenario distributions, information-matrix risk and exact optimization references.

## Implemented contributions

- Finite-scenario linear CPS models with dynamics perturbations, noise inflation and correlated sensor outages.
- Complete, overlapping candidate groups with energy charged once per distinct deployed sensor.
- Bayesian batch initial-state estimation using positive-semidefinite sensor information contributions and an SPD prior.
- Probability-weighted mean, worst-case, and conditional value-at-risk (CVaR) of posterior covariance trace; weighted CVaR includes fractional probability mass at the tail boundary.
- Branch-and-bound using a free-sensor information relaxation; independent exhaustive cross-checks on small instances.
- Marginal gain-per-joule greedy selection and deterministic one-group exchange local search.
- Objective-matched exact-reference optimality gaps, branch counts and observability-rank diagnostics.
- Scenario-informed paired Monte Carlo estimation using the same latent states and sensor noise for every method.
- Three synthetic domains, budget sweeps, machine-readable experiment reports and regression tests.

## Architecture

```text
Candidate groups + sensor energy + uncertain physical models
                  |
          Union-energy constraint
                  |
      Scenario information matrices
                  |
    Posterior covariance / rank per scenario
                  |
       Mean / worst-case / CVaR objective
                  |
   +--------------+---------------+
 Exact branch-and-bound      Greedy / local search
   |                              |
   +--------- shared evaluation --+
                  |
     Paired synthetic Monte Carlo
                  |
    Optimality gaps + JSON evidence
```

## Quick start

```bash
git clone https://github.com/Hirakhyzer/risk-aware-robust-sensor-group-selection-cps.git
cd risk-aware-robust-sensor-group-selection-cps
python -m pip install -e ".[dev]"
python -m pytest
python experiments/run_study.py --verify-exhaustive --output artifacts/study.json
```

Run a single domain and several budgets:

```bash
python experiments/run_study.py --domain hydraulic --budgets 1.8 3.0 4.5 --alpha 0.9 --samples 1000 --seed 7
```

## Mathematical and experimental design

For selected sensor union S and scenario s, the posterior precision is

```text
J_s(S) = P0^-1 + sum(i in S and available) sum(t=0..T-1)
         (h_i A_s^t)^T (h_i A_s^t) / (variance_i * noise_multiplier_s)
P_s(S) = J_s(S)^-1
loss_s(S) = trace(P_s(S))
```

Minimize mean, maximum or upper-tail CVaR of the losses subject to the union sensing-energy budget. All models and probabilities are declared in the JSON output. The estimator knows the realized scenario; the selector does not. See [methodology](docs/METHODOLOGY.md) for the exact finite-scenario formulation, pruning argument, evaluation protocol and limitations.

| Domain | Illustrative states |
|---|---|
| Hydraulic | Pressure, flow, level |
| Thermal | Two zones, supply, return |
| Electrothermal | SOC, voltage, polarization, temperature |

The default experiment runs all three domains at three budgets, plus an analytic diagnostic in which greedy selection is provably suboptimal and one-group exchange recovers the exact solution. It compares three exact risk objectives and two approximate CVaR solvers. The energy quantity is a **synthetic deployment/activation cost proxy**, charged once per selected sensor for the declared observation horizon; it is not measured electrical consumption.

## Scientific boundaries

All data are synthetic. This is a linear batch initial-state estimation problem with **no process noise**, independent measurement noise conditional on a joint scenario, an SPD prior, and known realized dynamics/outages at estimation time. The finite scenario distribution is assumed, not learned or calibrated. The rank is a diagnostic, not a guarantee of safety or identifiability under arbitrary physical conditions. Exact references concern the enumerated finite problem subject to floating-point arithmetic; no claim of polynomial-time exact optimization or general superiority is made.

## Repository structure

```text
src/robust_sensing/
  model.py
  risk.py
  optimize.py
  benchmarks.py
  evaluation.py
experiments/run_study.py
tests/
docs/METHODOLOGY.md
.github/workflows/ci.yml
```

MIT-licensed research software. See [CITATION.cff](CITATION.cff) and [CHANGELOG.md](CHANGELOG.md).
