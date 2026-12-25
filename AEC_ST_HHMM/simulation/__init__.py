"""Synthetic data generators for smoke tests and formal experiments."""

from .continuous_scenarios import ContinuousSimulationScenario, make_continuous_scenario
from .scenarios import SimulationScenario, make_scenario

__all__ = [
    "ContinuousSimulationScenario",
    "SimulationScenario",
    "make_continuous_scenario",
    "make_scenario",
]
