"""Exact small-instance branch-and-bound and deterministic approximate solvers."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from .risk import InformationModel, Evaluation


@dataclass(frozen=True)
class Solution:
    groups: tuple[str, ...]
    sensors: tuple[str, ...]
    evaluation: Evaluation
    objective: str
    method: str
    nodes: int
    pruned: int = 0

    @property
    def value(self):
        return self.evaluation.objective(self.objective)


def solve(model: InformationModel, objective="cvar", method="branch_bound"):
    """Minimize risk under a union sensing-energy budget.

    Exact methods search all feasible subsets, or prune with a lower bound
    obtained by granting every remaining sensor for free. This is valid because
    information contributions are PSD and all three risk functions monotone.
    Floating-point pruning is conservative within a small relative tolerance.
    """
    problem = model.problem
    groups = tuple(sorted(problem.groups, key=lambda g: g.name))
    model.evaluate(()).objective(objective)
    if method not in {"branch_bound", "exhaustive", "greedy", "local_search"}:
        raise ValueError("unknown solver")
    if method in {"branch_bound", "exhaustive"} and len(groups) > 22:
        raise ValueError("exact search limited to 22 groups")
    nodes = pruned = 0

    def result(chosen):
        chosen = tuple(sorted(chosen))
        names = problem.sensor_union(chosen)
        return Solution(chosen, tuple(sorted(names)), model.evaluate(names), objective, method, 0)

    def key(s):
        return (s.value, s.evaluation.energy_j, len(s.groups), s.groups)

    def feasible(s):
        return s.evaluation.energy_j <= problem.budget_j

    best = result(())
    if method in {"greedy", "local_search"}:
        while True:
            candidates = []
            for group in groups:
                if group.name in best.groups:
                    continue
                item = result((*best.groups, group.name))
                nodes += 1
                if feasible(item) and key(item) < key(best):
                    gain = best.value - item.value
                    extra = item.evaluation.energy_j - best.evaluation.energy_j
                    ratio = gain / extra if extra > 0 else float("inf")
                    candidates.append((-ratio, key(item), item))
            if not candidates:
                break
            best = min(candidates, key=lambda x: x[:2])[2]
        if method == "local_search":
            # Strict lexicographic improvement ensures finite termination.
            while True:
                current = set(best.groups)
                neighbors = []
                for removed in (None, *sorted(current)):
                    base = current - {removed} if removed is not None else current
                    for added in (None, *(g.name for g in groups if g.name not in base)):
                        trial = result(base | ({added} if added is not None else set()))
                        nodes += 1
                        if feasible(trial) and key(trial) < key(best):
                            neighbors.append(trial)
                if not neighbors:
                    break
                best = min(neighbors, key=key)
    else:
        suffix = [frozenset() for _ in range(len(groups)+1)]
        for i in range(len(groups)-1, -1, -1):
            suffix[i] = suffix[i+1] | frozenset(groups[i].members)

        def visit(i, chosen, names):
            nonlocal best, nodes, pruned
            nodes += 1
            if problem.energy(names) > problem.budget_j:
                pruned += 1
                return
            item = result(chosen)
            if key(item) < key(best):
                best = item
            if i == len(groups):
                return
            if method == "branch_bound":
                optimistic = model.evaluate(names | suffix[i]).objective(objective)
                tol = 1e-10 * max(1., abs(best.value), abs(optimistic))
                if optimistic > best.value + tol:
                    pruned += 1
                    return
            visit(i+1, (*chosen, groups[i].name), names | frozenset(groups[i].members))
            visit(i+1, chosen, names)
        visit(0, (), frozenset())

    return Solution(best.groups, best.sensors, best.evaluation, objective, method, nodes, pruned)
