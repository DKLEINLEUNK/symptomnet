"""Simulation framework for data generation and inference"""

from symptomnet.app import App

from symptomnet.inferences.core import InferenceMethod
from symptomnet.simulations.core import SimulationStrategy

from symptomnet.builder import SimulationInferenceBuilder

import rpy2.robjects.packages as rpackages
from rpy2.robjects.packages import isinstalled

print("Initializing R environment...")

try:
    base = rpackages.importr("base")
    utils = rpackages.importr("utils")
    utils.chooseCRANmirror(ind=1)

    packages = ["lazyeval", "qgraph", "lme4", "arm", "dplyr", "corpcor", "mlVAR"]
    for package in packages:
        if not isinstalled(package):
            utils.install_packages(package)

    rpackages.importr("lazyeval")
    rpackages.importr("qgraph")
    rpackages.importr("lme4")
    rpackages.importr("arm")
    rpackages.importr("dplyr")
    rpackages.importr("corpcor")
    rpackages.importr("mlVAR")

    print("Succesfully initialized R environment!")

except:
    print("WARNING: R environment could not be loaded")
    pass

__all__ = [
    "App",
    "SimulationStrategy",
    "InferenceMethod",
    "SimulationInferenceBuilder",
]
