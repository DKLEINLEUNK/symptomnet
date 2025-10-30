"""Analysis utilities for sweep results"""

from typing import List, Optional
import pandas as pd
from symptomnet.sweeper import SweepResult


class SweepAnalyzer:
    """Utilities for analyzing sweep results"""

    @staticmethod
    def to_dataframe(results: List[SweepResult]) -> pd.DataFrame:
        """
        Converts sweep results to pandas DataFrame
        """
        rows = []

        for result in results:

            base_row = {}

            def flatten_dict(d, prefix=""):
                flattened = {}
                for key, value in d.items():
                    if isinstance(value, dict):
                        flattened.update(flatten_dict(value, f"{prefix}{key}."))
                    else:
                        if (
                            key == "bins"
                        ):  # FIXME : crude fix to the larger problem of stopping the current iteration method from creating duplicates between no binning method and binning sizes
                            flattened[f"{prefix}bin_method"] = value[0]
                            flattened[f"{prefix}bin_size"] = (
                                value[1] if value[1] != None else 0
                            )
                        else:
                            flattened[f"{prefix}{key}"] = value

                return flattened

            base_row = flatten_dict(result.parameters)

            for method, method_results in result.results["inferences"].items():
                row = base_row.copy()
                row["inference.method"] = method

                for metric, value in method_results.items():
                    row[f"results.{metric}"] = value

                rows.append(row)

        return pd.DataFrame(rows)
