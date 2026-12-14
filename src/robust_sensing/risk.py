"""Weighted finite-distribution risk and scenario information matrices."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .model import Problem


def cvar(losses, probabilities, alpha=0.9):
    """Upper-tail expected loss, including fractional mass at the VaR boundary."""
    x, p = np.asarray(losses, float), np.asarray(probabilities, float)
    if x.ndim != 1 or p.shape != x.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError("invalid finite distribution")
    if np.any(p < 0) or not math.isclose(float(p.sum()), 1, rel_tol=0, abs_tol=1e-10):
        raise ValueError("invalid probabilities")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    p = p / p.sum()
    tail = remaining = 1 - alpha
    terms = []
    for i in np.argsort(-x, kind="stable"):
        take = min(remaining, float(p[i]))
        terms.append(take * float(x[i]))
        remaining -= take
        if remaining <= 0:
            break
    return math.fsum(terms) / tail


@dataclass(frozen=True)
class Evaluation:
    energy_j: float
    mean_trace: float
    worst_trace: float
    cvar_trace: float
    losses: tuple[float, ...]
    observability_ranks: tuple[int, ...]

    def objective(self, objective):
        if objective not in {"mean", "worst", "cvar"}:
            raise ValueError("objective must be mean, worst or cvar")
        return getattr(self, objective + "_trace")


class InformationModel:
    """Precompute PSD additive information contributions for each scenario.

    Model: x[t] = A**t x[0]; y_i[t] = h_i x[t] + independent noise.
    Prior on x[0] is Gaussian; there is no process noise in this batch model.
    """
    def __init__(self, problem: Problem, alpha=0.9):
        self.problem = problem
        cvar([0.0], [1.0], alpha)
        self.alpha = alpha
        n = problem.dimension
        self.prior_precision = np.linalg.solve(problem.prior_covariance, np.eye(n))
        self.names = tuple(s.name for s in problem.sensors)
        self.probabilities = np.array([s.probability for s in problem.scenarios])
        self.probabilities /= self.probabilities.sum()
        self.blocks = []
        self.rows = []
        for scenario in problem.scenarios:
            powers = [np.eye(n)]
            for _ in range(1, problem.horizon):
                powers.append(powers[-1] @ scenario.A)
            blocks, rows = {}, {}
            for sensor in problem.sensors:
                if sensor.name in scenario.unavailable:
                    H = np.empty((0, n))
                else:
                    H = np.array([np.asarray(sensor.row) @ power for power in powers])
                    H = H / np.sqrt(sensor.variance * scenario.noise_multiplier)
                B = H.T @ H
                if not np.isfinite(B).all():
                    raise ValueError("nonfinite information matrix")
                blocks[sensor.name], rows[sensor.name] = B, H
            self.blocks.append(blocks)
            self.rows.append(rows)
        self._cache = {}

    def observation_matrix(self, sensors, scenario_index):
        names = frozenset(sensors)
        if not names <= set(self.names):
            raise ValueError("unknown sensor")
        rows = [self.rows[scenario_index][name] for name in self.names if name in names]
        return np.vstack(rows) if rows else np.empty((0, self.problem.dimension))

    def evaluate(self, sensors):
        names = frozenset(sensors)
        if not names <= set(self.names):
            raise ValueError("unknown sensor")
        if names in self._cache:
            return self._cache[names]
        losses, ranks = [], []
        n = self.problem.dimension
        for i, blocks in enumerate(self.blocks):
            precision = self.prior_precision.copy()
            for name in self.names:
                if name in names:
                    precision += blocks[name]
            posterior = np.linalg.solve(precision, np.eye(n))
            trace = float(np.trace(posterior))
            if not math.isfinite(trace) or trace < 0:
                raise ValueError("invalid posterior trace")
            H = self.observation_matrix(names, i)
            losses.append(trace)
            ranks.append(int(np.linalg.matrix_rank(H)) if H.size else 0)
        value = Evaluation(self.problem.energy(names), float(np.dot(losses, self.probabilities)),
                           max(losses), cvar(losses, self.probabilities, self.alpha),
                           tuple(losses), tuple(ranks))
        self._cache[names] = value
        return value
