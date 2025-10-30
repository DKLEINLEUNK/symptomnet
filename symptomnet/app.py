"""Main application facade for ease-of-use"""

from typing import Any, Dict, List

from symptomnet.sweeper import SweepResult, SweepRunner
from symptomnet.simulations import SIMULATION_REGISTRY
from symptomnet.inferences import INFERENCE_REGISTRY
from symptomnet.builder import SimulationInferenceBuilder


class App:
    """Main application interface"""

    @staticmethod
    def run_simulation(all_params: Dict[str, Any], inferences: List) -> Dict[str, Any]:
        """
        Entry point for running the simulation and inference pipeline

        Args
        ----
        simulation_type
            Type of simulation ('linear_gaussian')
        all_params
            Dictionary containing 'simulation' and 'inference' parameters

        Returns
        -------
        Dictionary with 'data', 'inference_results', and 'metadata'
        """
        sim_params: Dict[str, Any] = all_params.get("simulation", {})
        inf_params: Dict[str, Any] = all_params.get("inference", {})

        simulation_type = sim_params.get("type")

        if simulation_type not in SIMULATION_REGISTRY:
            available = ", ".join(SIMULATION_REGISTRY.keys())
            raise ValueError(
                f"Unknown simulation type: {simulation_type}. "
                f"Available: {available}"
            )

        sim_class = SIMULATION_REGISTRY[simulation_type]

        for inf_type in inferences:
            if inf_type not in INFERENCE_REGISTRY:
                available = ", ".join(INFERENCE_REGISTRY.keys())
                raise ValueError(
                    f"Unknown inference type: {inf_type}. " f"Available: {available}"
                )

        inf_classes = [INFERENCE_REGISTRY[i] for i in inferences]

        pipeline = (
            SimulationInferenceBuilder()
            .set_simulation(sim_class())
            .set_simulation_params(sim_params)
            .set_inference_methods(inf_classes)
            .set_inference_params(inf_params)
            .build()
        )

        return pipeline.run()

    @staticmethod
    def list_available_simulations() -> List[str]:
        """
        Gets a list of available simulation types
        """
        return list(SIMULATION_REGISTRY.keys())

    @staticmethod
    def concatenate_parameters(simulation: Dict[str, Any], inference: Dict[str, Any]):
        """
        Concatenates simulation type and parameters and inference parameters as dictionary

        Dirty fix for compatibility with old parameter processing logic (FIXME)
        """

        def flatten(d, parent_key="", sep="."):
            items = {}
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.update(flatten(v, new_key, sep=sep))
                else:
                    items[new_key] = v
            return items

        return {
            "simulation": flatten(simulation),
            "inference": flatten(inference),
        }

    @classmethod
    def create_sweep_runner(cls):
        """
        Creates a sweep runner for the app
        """
        return SweepRunner(cls.run_simulation)

    @classmethod
    def run_sweep(
        cls,
        simulation: Dict[str, Any],
        inferences: List,
        inference_settings: Dict[str, Any],
        runs_per_combo: int,
        output_path: str,
        save_runs: bool = True,
    ) -> List[SweepResult]:
        """
        Convenience method for running parameter sweeps
        """
        all_params = cls.concatenate_parameters(simulation, inference_settings)
        runner = cls.create_sweep_runner()

        return runner.run_sweep(
            runs_per_combo=runs_per_combo,
            save_runs=save_runs,
            output_path=output_path,
            params=all_params,
            inferences=inferences,
        )
