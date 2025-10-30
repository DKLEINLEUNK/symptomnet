"""Loads all simulation modules dynamically, without central edits"""

import importlib
import inspect
import pkgutil
import re

from typing import Dict, Type

from .core import InferenceMethod


INFERENCE_REGISTRY: Dict[str, Type[InferenceMethod]] = {}


def _snake_case(name: str) -> str:
    """
    Generates a snake case label for each class. For example,

        `GaussianEstimator` -> `"gaussian_estimator"`

    """
    label = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", label).lower()


def get_inferences() -> Dict[str, Type[InferenceMethod]]:
    """
    Dynamically "discovers" all simulations by iterating over sub-modules of this package
    """
    package = __name__
    for m in pkgutil.iter_modules(__path__, package + "."):
        if m.ispkg:
            continue

        mod = importlib.import_module(m.name)

        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                issubclass(obj, InferenceMethod)
                and obj is not InferenceMethod
                and not getattr(obj, "skip_registry", False)
            ):
                key = getattr(
                    obj,
                    "registry_key",
                    _snake_case(obj.__name__.replace("Inference", "")),
                )
                INFERENCE_REGISTRY[key] = obj

    return INFERENCE_REGISTRY


get_inferences()
