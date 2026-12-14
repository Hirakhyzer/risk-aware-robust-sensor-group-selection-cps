"""Declared synthetic domains; parameters are illustrative, not calibrated."""
from __future__ import annotations
import numpy as np
from .model import Sensor, Group, Scenario, Problem


DOMAINS = ("hydraulic", "thermal", "electrothermal")


def benchmark(domain="hydraulic", budget_j=3.0, horizon=5):
    if domain == "hydraulic":
        A = np.array([[.96,.07,0], [.03,.92,.06], [0,.04,.95]])
        labels = ("pressure", "flow", "level")
    elif domain == "thermal":
        A = np.array([[.95,.04,0,.03], [.03,.94,.04,0],
                      [0,.03,.95,.04], [.02,0,.03,.92]])
        labels = ("zone1", "zone2", "supply", "return")
    elif domain == "electrothermal":
        A = np.array([[.98,.03,0,0], [.02,.93,.06,0],
                      [0,.04,.89,.03], [.01,0,.03,.97]])
        labels = ("soc", "voltage", "polarization", "temperature")
    else:
        raise ValueError("unknown benchmark domain")
    n = len(labels)
    I = np.eye(n)
    sensors = tuple(Sensor(name, tuple(I[i]), .04 + .01*i, .6 + .15*i)
                    for i,name in enumerate(labels))
    sensors += (
        Sensor("backup_a", tuple(I[0]), .10, .45),
        Sensor("backup_b", tuple(I[-1]), .12, .45),
        Sensor("coupled", tuple((I[0]+I[-1])/2), .06, .8),
    )
    groups = [
        Group(f"pair_{i}", (labels[i], labels[(i+1)%n])) for i in range(n)
    ]
    groups += [
        Group("redundant_a", (labels[0], "backup_a")),
        Group("redundant_b", (labels[-1], "backup_b")),
        Group("backup_pair", ("backup_a", "backup_b")),
        Group("coupled_pair", ("coupled", labels[1])),
        Group("coupled_backup", ("coupled", "backup_a", "backup_b")),
    ]
    # Distinct joint events with known scenario probabilities. A scenario
    # can perturb dynamics and remove several sensors simultaneously.
    scenarios = (
        Scenario("nominal", .50, A),
        Scenario("coupling_shift", .20, A + .025*(np.ones((n,n))-I), noise_multiplier=1.3),
        Scenario("common_bus_loss", .15, A, (labels[0],labels[1]), 1.4),
        Scenario("model_and_loss", .10, A - .02*I, (labels[-1], "coupled"), 1.8),
        Scenario("rare_multi_loss", .05, A + .015*I, (labels[0], labels[-1], "backup_a"), 2.0),
    )
    return Problem(sensors, tuple(groups), scenarios, np.eye(n), horizon, budget_j)


def greedy_trap():
    """Analytic diagnostic instance, deliberately simpler than the domains.

    Cheap sensing of state 0 wins marginal gain per joule at the first step,
    but uses budget needed for the stronger sensor of the same state.
    """
    sensors = (
        Sensor("cheap", (1, 0), .2, .6),
        Sensor("precise", (1, 0), .1, 1.1),
        Sensor("other", (0, 1), .1, 1.1),
    )
    groups = tuple(Group(s.name, (s.name,)) for s in sensors)
    return Problem(sensors, groups, (Scenario("nominal", 1., np.eye(2)),),
                   np.eye(2), 1, 2.2)
