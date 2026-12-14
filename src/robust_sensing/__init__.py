"""Robust sensor-group optimization for finite synthetic CPS scenarios."""
from .model import Sensor, Group, Scenario, Problem
from .risk import InformationModel, cvar
from .optimize import Solution, solve

__version__ = "0.1.0"
__all__ = ["Sensor", "Group", "Scenario", "Problem", "InformationModel", "cvar", "Solution", "solve"]
