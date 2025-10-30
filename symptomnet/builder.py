"""Builder pattern and general pipeline implementation"""

from typing import Dict, Any, List, Optional

from symptomnet.inferences.core import InferenceMethod
from symptomnet.simulations.core import SimulationStrategy


class SimulationInferenceBuilder:
    """Builder for construction of simulation-to-inference pipeline"""

    def __init__(self):
        self._simulation_strategy = None
        self._simulation_params = {}
        self._inference_methods = []
        self._inference_params = {}

    def set_simulation(
        self, strategy: SimulationStrategy
    ) -> "SimulationInferenceBuilder":
        """
        Sets the simulation strategy
        """
        self._simulation_strategy = strategy
        return self

    def set_simulation_params(
        self, params: Dict[str, Any]
    ) -> "SimulationInferenceBuilder":
        """
        Sets the simulation parameters
        """
        self._simulation_params = params
        return self

    def set_inference_methods(
        self, methods: List[InferenceMethod]
    ) -> "SimulationInferenceBuilder":
        """
        Sets the inference methods
        """
        self._inference_methods = methods
        return self

    def set_inference_params(
        self, params: Dict[str, Any]
    ) -> "SimulationInferenceBuilder":
        """
        Sets the inference parameters
        """
        self._inference_params = params
        return self

    def build(self) -> "SimulationInferencePipeline":
        """
        Builds the pipeline
        """
        if not self._simulation_strategy:
            raise ValueError("Simulation strategy not set")

        return SimulationInferencePipeline(
            self._simulation_strategy,
            self._simulation_params,
            self._inference_methods,
            self._inference_params,
        )


class SimulationInferencePipeline:
    """Main pipeline for orchastrating the simulation-to-inference workflow"""

    def __init__(
        self,
        simulation: SimulationStrategy,
        sim_params: Dict[str, Any],
        inference_methods: List[InferenceMethod],
        inf_params: Dict[str, Any],
    ):
        self.simulation = simulation
        self.sim_params = sim_params
        self.inference_methods = inference_methods
        self.inf_params = inf_params

    def run(self) -> Dict[str, Any]:
        """
        Execute the full pipeline
        """
        A_true, data = self.simulation.generate(self.sim_params)

        inference_results = {}
        for method in self.inference_methods:
            method_name = method.__name__
            inference_results[method_name] = method.run(
                A_true=A_true, data=data, params=self.inf_params
            )

        return {
            "data": data,
            "inferences": inference_results,
            "metadata": {
                "simulation_type": self.simulation.__class__.__name__,
                "simulation_shape": data.shape,
                "simulation_parameters": self.sim_params,
                "n_inference_methods": len(self.inference_methods),
                "inference_parameters": self.inf_params,
            },
        }
