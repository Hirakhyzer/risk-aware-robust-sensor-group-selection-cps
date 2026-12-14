# Risk-Aware Robust Sensor Group Selection for CPS

Simulation-first research on **energy-constrained, overlapping sensor-group selection under model uncertainty and correlated sensor outages**.

[![CI](https://github.com/Hirakhyzer/risk-aware-robust-sensor-group-selection-cps/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirakhyzer/risk-aware-robust-sensor-group-selection-cps/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scope](https://img.shields.io/badge/scope-synthetic%20research-orange)

## Research question

Can an energy-constrained selection of complete, overlapping sensor groups minimize the tail risk of state-estimation uncertainty under joint model perturbations and correlated sensor failures?

This complements [physics-guided sensor-group selection](https://github.com/Hirakhyzer/physics-guided-sensor-group-selection) and [energy-aware sensor-group scheduling](https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps). Here the decision is a **static group deployment** made before a discrete uncertainty scenario is revealed. Selection uses the union of group members, counting each physical sensor's activation energy once.

The initial release investigates finite-scenario Bayesian information matrices, expected posterior trace, worst-case trace, weighted conditional value-at-risk (CVaR), exact small-instance optimization, greedy and local-search approximations, and matched Monte Carlo state-estimation evaluation. No operational CPS or measured hardware data are involved.

See the methodology and experiment commands in the completed release.
