"""Loads all simulation modules dynamically, without central edits"""

import importlib
import inspect
import pkgutil
import re

from typing import Dict, Type

from .core import SimulationStrategy


SIMULATION_REGISTRY: Dict[str, Type[SimulationStrategy]] = {}


def _snake_case(name: str) -> str:
    """
    Generates a snake case label for each class. For example,

        `GaussianEstimator` -> `"gaussian_estimator"`

    """
    label = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", label).lower()


def get_simulations() -> Dict[str, Type[SimulationStrategy]]:
    """
    Dynamically "discovers" all simulations by iterating over sub-modules of this package
    """
    package = __name__
    for m in pkgutil.iter_modules(__path__, package + "."):
        if m.ispkg:
            continue

        mod = importlib.import_module(m.name)

        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, SimulationStrategy) and obj is not SimulationStrategy:
                key = getattr(
                    obj,
                    "registry_key",
                    _snake_case(obj.__name__.replace("Simulation", "")),
                )
                SIMULATION_REGISTRY[key] = obj

    return SIMULATION_REGISTRY


get_simulations()
