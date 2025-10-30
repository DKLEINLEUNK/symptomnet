"""Core abstraction of simulation strategy"""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any

import numpy as np

from symptomnet.utils import get_bins


class SimulationStrategy(ABC):
    """Base class of all simulation strategies"""

    def generate(self, params: Dict[str, Any]) -> Tuple:
        A_true, dataset = self.get_dataset(params)
        formatted_dataset = self._format_dataset(dataset, params)
        return (A_true, formatted_dataset)

    @abstractmethod
    def get_dataset(self, params: Dict[str, Any]) -> Tuple:
        """
        Simulates dataset.

        Expected output: Tuple of A_true and dataset with shape (nodes, timesteps, replications)
        """
        pass

    def _format_dataset(self, dataset, params: Dict[str, Any]) -> np.ndarray:
        err = params.get("conditions.measurement_error")
        dataset_with_err = dataset + err * np.random.normal(
            loc=0.0, scale=1.0, size=dataset.shape
        )

        bins = params.get("conditions.thresholds", (None, None))
        dataset_with_bins = get_bins(
            dataset_with_err, bins[0], bins[1]
        )  # if bins = (None, None), returns regular dataset

        return dataset_with_bins

    def _generate_coefficient_matrix(self, mask, U, diagonal, diagonal_fixed):
        n_nodes = len(mask)

        weights = np.random.uniform(low=U[0], high=U[1], size=(n_nodes, n_nodes))
        A = np.where(mask, weights, 0)

        normalised_sum = 1 - diagonal - 0.1
        row_sums = np.abs(A).sum(axis=1)
        for i_row, row_sum in enumerate(row_sums):
            if row_sum > 0:  # ensure there are entries on the row
                A[i_row] = A[i_row] / row_sum * normalised_sum

        if diagonal_fixed:
            np.fill_diagonal(A, diagonal)

        return A

    def _generate_network_mask(self, nodes, edges, diagonal_fixed):
        mask = np.zeros((nodes, nodes), dtype=bool)
        rows, cols = np.where(~np.eye(nodes, dtype=bool))  # excludes the diagonal
        total = rows.size

        rng = np.random.default_rng()  # TODO : use seed
        picks = rng.choice(total, size=edges, replace=False)
        mask[rows[picks], cols[picks]] = True

        if not diagonal_fixed:
            np.fill_diagonal(mask, True)

        return mask
