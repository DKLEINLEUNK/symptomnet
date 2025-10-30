"""Parameter sweep logic and utilities"""

import itertools
from typing import Dict, Any, List, Iterator, Tuple
from dataclasses import dataclass
import copy


@dataclass
class SweepResult:
    """Container for results of **one sweep**"""

    parameters: Dict[str, Any]
    results: Dict[str, Any]


class ParameterSweeper:
    """Handles parameter sweep generation"""

    @staticmethod
    def extract_sweep_parameters(
        params: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[Tuple[str, Any]]]:
        """
        Separates fixed parameters from sweep parameters.
        Lists (except strings) are treated as sweep parameters.

        Return
        ------
        fixed_params:
            placeholder dictionary of all parameters with sweep params as None
        sweep_params:
            list of all sweep params in path (dot) notation
        """
        fixed_params = {}
        sweep_params = []

        def traverse(obj, path=""):
            if isinstance(obj, dict):
                result = {}
                for key, value in obj.items():
                    new_path = f"{path}.{key}" if path else key
                    if isinstance(value, dict):
                        result[key] = traverse(value, new_path)
                    elif isinstance(value, list) and not isinstance(value, str):
                        sweep_params.append((new_path, value))
                        result[key] = None
                    else:
                        result[key] = value
                return result
            return obj

        fixed_params = traverse(params)
        return fixed_params, sweep_params

    @staticmethod
    def generate_combinations(
        base_params: Dict[str, Any], sweep_params: List[Tuple[str, List[Any]]]
    ) -> Iterator[Dict[str, Any]]:
        """
        Generates all parameter combinations
        """
        if not sweep_params:
            yield base_params
            return

        param_names = [path for path, _ in sweep_params]
        param_values = [values for _, values in sweep_params]

        for combination in itertools.product(*param_values):

            params_copy = copy.deepcopy(base_params)

            for path, value in zip(param_names, combination):
                ParameterSweeper._set_value(params_copy, path, value)

            yield params_copy

    @staticmethod
    def _set_value(d: Dict[str, Any], path: str, value: Any) -> None:
        """
        Set value in nested dictionary with path (dot) notation

        FIXME: Make the logic of this method explicit
        """
        current = d
        parts = path.split(".", 1)  # extracts "simulation." or "inferece." prefix
        current[parts[0]][parts[1]] = value


if __name__ == "__main__":

    params = {
        "simulation": {
            "n_timesteps": 100,  # single values indicate fixed parameters
            "n_replications": [50, 100],  # lists indicate sweep parameters
            "noise_std": 0.1,
        },
        "inference": {
            "alpha": [0.05, 0.10],
            "verbose": False,
        },
    }

    fixed_params, sweep_params = ParameterSweeper.extract_sweep_parameters(params)
    print("fixed_params\n", fixed_params)
    print("sweep_params\n", sweep_params)

    combinations = ParameterSweeper.generate_combinations(fixed_params, sweep_params)
    for combination in combinations:
        print(combination)
