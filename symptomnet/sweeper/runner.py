"""Sweep execution and parallelization"""

import copy
import shutil
import textwrap
import time
from typing import Dict, Any, List, Callable, Tuple

from symptomnet.sweeper import ParameterSweeper, SweepResult, SweepAnalyzer

from symptomnet.utils import save_pickle


class SweepRunner:
    """Handles sweep execution."""

    def __init__(self, run_function: Callable[[str, Dict[str, Any]], Dict[str, Any]]):
        """
        Initializes with a function that runs one full simulation

        Args:
            run_function: Function with signature (simulation_type, params) -> results
        """
        self.run_function = run_function

    def run_sweep(
        self,
        runs_per_combo: int,
        save_runs: bool,
        output_path: str,
        params: Dict[str, Any],
        inferences: List,
    ) -> List[SweepResult]:
        """
        Runs parameter sweep sequentially
        """
        start_time = time.time()

        base_params, sweep_params = ParameterSweeper.extract_sweep_parameters(params)

        results = []
        combinations = list(
            ParameterSweeper.generate_combinations(base_params, sweep_params)
        )

        total = len(combinations)

        self._print_init_info(runs_per_combo, sweep_params)

        confirm = input("\nProceed with execution? (y/n): ").strip().lower()
        if confirm != "y":
            print("Operation cancelled.\n")
            return None
        else:
            print("Operation confirmed, executing parameter sweep...\n")

        counter = 0
        for _ in range(runs_per_combo):
            combinations_copy = copy.deepcopy(combinations)

            for i, param_combo in enumerate(combinations_copy):
                counter += 1
                print(
                    f"Running {counter:03d}/{total*runs_per_combo:03d}        ",
                    end="\r",
                )

                result = self.run_function(param_combo, inferences)

                if save_runs:
                    filename = f"{counter:03d}.pkl"
                    filepath = f"{output_path}raw/{filename}"
                    save_pickle(obj=result, path=str(filepath))

                results.append(SweepResult(parameters=param_combo, results=result))

        print()

        if save_runs:
            filepath_summary = f"{output_path}summary.py"
            with open(filepath_summary, "w") as f:
                f.write(f"# Total combinations tested: {total}\n")
                f.write("#")
                f.write("# Parameters per combination\n")
                f.write("# ==========================\n\n")

                f.write("combinations = {\n")
                for i, result in enumerate(results, 1):
                    f.write("   '%03d': {\n" % i)
                    for key, value in result.parameters.items():
                        if key == "simulation":
                            sim_dict = {
                                k: v
                                for k, v in value.items()
                                if k != "coefficient_matrices"
                            }
                            f.write(f"      '{key}': {sim_dict},\n")
                        else:
                            f.write(f"      '{key}': {value},\n")
                    f.write("   },\n")
                f.write("}\n")

        df = SweepAnalyzer.to_dataframe(results)
        save_pickle(obj=df, path=f"{output_path}all_results.pkl")

        end_time = time.time()
        execution_time = end_time - start_time
        with open(f"{output_path}runtime.txt", "w") as file:
            file.write(f"Total execution time: {execution_time:.2f} seconds")

        template_dir = "./preview__template.ipynb"
        new_template_dir = f"{output_path}preview.ipynb"
        shutil.copy(template_dir, new_template_dir)

        return df

    def _print_init_info(
        self, runs_per_combo: int, sweep_params: List[Tuple[str, List[Any]]]
    ) -> None:
        """
        Prints parameter sweep summary
        """
        title = " Parameter Sweep Overview "
        bar = "=" * max(60, len(title) + 4)
        width = len(bar) - 2  # inner width
        print(f"\n {bar}")
        print(f" |{title.center(width)}|")
        print(f" {bar}")
        print(f" |".ljust(width + 2) + "|")

        if sweep_params:
            rows = []
            total = 1
            for path, values in sweep_params:
                parts = path.split(".", 1)
                if len(parts) > 1 and "." in parts[1]:
                    current = parts[1].split(".", 1)[1]
                elif len(parts) > 1:
                    current = parts[1]
                else:
                    current = path

                rows.append((current, f"{len(values)}", str(values)))
                total *= len(values)

            name_width = max(len(r[0]) for r in rows)
            count_width = max(len(r[1]) for r in rows)

            for name, count, values in rows:
                line = (
                    f" {name:<{name_width}} | {count:>{count_width}} values | {values}"
                )
                wrapper = textwrap.TextWrapper(
                    width=width, subsequent_indent=" " * (name_width + count_width + 11)
                )
                for i, wrapped_line in enumerate(wrapper.wrap(line)):
                    print(f" | {wrapped_line.ljust(width-1)}|")

            print(f" |".ljust(width + 2) + "|")
            print(f" {bar}")
            print(f" |".ljust(width + 2) + "|")
            print(
                f" | Total parameter combos: {total:<{width-26}}".ljust(width + 2) + "|"
            )
            print(
                f" | Total number of runs:   {total * runs_per_combo:<{width-26}}".ljust(
                    width + 2
                )
                + "|"
            )
            print(f" |".ljust(width + 2) + "|")
            print(f" {bar}")

        else:
            print(" | No sweep parameters found.".ljust(width + 2) + "|")
            print(f" |".ljust(width + 2) + "|")
            print(f" | Total parameter combos: 1 (no sweep)".ljust(width + 2) + "|")
            print(f" | Total number of runs:   {runs_per_combo}".ljust(width + 2) + "|")
            print(f" |".ljust(width + 2) + "|")
            print(f" {bar}")
