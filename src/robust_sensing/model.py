"""Finite-scenario Bayesian initial-state estimation model."""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Real, Integral
import math
import numpy as np


def scalar(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be real")
    v = float(value)
    if not math.isfinite(v) or (v <= 0 if positive else v < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return v


def count(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def named(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("names must be nonempty strings")


def matrix(value, *, shape=None, spd=False):
    a = np.array(value, dtype=float, copy=True)
    if a.ndim != 2 or not a.size or (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError("invalid matrix shape or values")
    if spd:
        if a.shape[0] != a.shape[1] or not np.allclose(a, a.T, rtol=1e-12, atol=1e-12):
            raise ValueError("covariance must be symmetric")
        a = (a + a.T) / 2
        try:
            np.linalg.cholesky(a)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance must be positive definite") from exc
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Sensor:
    name: str
    row: tuple[float, ...]
    variance: float
    energy_j: float

    def __post_init__(self):
        named(self.name)
        row = np.asarray(self.row, dtype=float)
        if row.ndim != 1 or not len(row) or not np.isfinite(row).all() or not np.any(row):
            raise ValueError("sensor row must be a finite nonzero vector")
        object.__setattr__(self, "row", tuple(float(v) for v in row))
        scalar(self.variance, "variance", positive=True)
        scalar(self.energy_j, "energy_j")


@dataclass(frozen=True)
class Group:
    name: str
    members: tuple[str, ...]

    def __post_init__(self):
        named(self.name)
        if isinstance(self.members, str):
            raise ValueError("members must be a sequence of sensor names")
        members = tuple(self.members)
        if not members or len(set(members)) != len(members):
            raise ValueError("group must have distinct nonempty members")
        for m in members:
            named(m)
        object.__setattr__(self, "members", members)


@dataclass(frozen=True)
class Scenario:
    name: str
    probability: float
    A: np.ndarray
    unavailable: tuple[str, ...] = ()
    noise_multiplier: float = 1.0

    def __post_init__(self):
        named(self.name)
        scalar(self.probability, "probability", positive=True)
        scalar(self.noise_multiplier, "noise_multiplier", positive=True)
        A = matrix(self.A)
        if A.shape[0] != A.shape[1]:
            raise ValueError("A must be square")
        if isinstance(self.unavailable, str):
            raise ValueError("unavailable must be a sequence")
        unavailable = tuple(self.unavailable)
        if len(set(unavailable)) != len(unavailable):
            raise ValueError("duplicate unavailable sensor")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "unavailable", unavailable)


@dataclass(frozen=True)
class Problem:
    sensors: tuple[Sensor, ...]
    groups: tuple[Group, ...]
    scenarios: tuple[Scenario, ...]
    prior_covariance: np.ndarray
    horizon: int
    budget_j: float

    def __post_init__(self):
        sensors, groups, scenarios = tuple(self.sensors), tuple(self.groups), tuple(self.scenarios)
        if not sensors or not groups or not scenarios:
            raise ValueError("nonempty sensors, groups and scenarios required")
        for collection in (sensors, groups, scenarios):
            if len({item.name for item in collection}) != len(collection):
                raise ValueError("duplicate names")
        n = len(sensors[0].row)
        names = {s.name for s in sensors}
        if any(len(s.row) != n for s in sensors):
            raise ValueError("sensor dimension mismatch")
        if any(not set(g.members) <= names for g in groups):
            raise ValueError("unknown group member")
        if any(s.A.shape != (n, n) or not set(s.unavailable) <= names for s in scenarios):
            raise ValueError("invalid scenario dimension or unavailable sensor")
        if not math.isclose(math.fsum(s.probability for s in scenarios), 1, rel_tol=0, abs_tol=1e-10):
            raise ValueError("scenario probabilities must sum to one")
        count(self.horizon, "horizon")
        scalar(self.budget_j, "budget_j")
        object.__setattr__(self, "prior_covariance", matrix(self.prior_covariance, shape=(n,n), spd=True))
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "scenarios", scenarios)

    @property
    def dimension(self):
        return self.prior_covariance.shape[0]

    def sensor_union(self, group_names):
        lookup = {g.name: g for g in self.groups}
        group_names = tuple(group_names)
        if len(set(group_names)) != len(group_names) or not set(group_names) <= lookup.keys():
            raise ValueError("group names must be distinct and known")
        return frozenset(m for name in group_names for m in lookup[name].members)

    def energy(self, sensors):
        names = frozenset(sensors)
        if not names <= {s.name for s in self.sensors}:
            raise ValueError("unknown sensor")
        return math.fsum(s.energy_j for s in self.sensors if s.name in names)
