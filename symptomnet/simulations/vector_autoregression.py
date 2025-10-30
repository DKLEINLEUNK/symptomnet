"""
Simulates a linear VAR (vector autoregressive) process of order p, with Gaussian innovations.

    x_t = A₁ x_{t-1} + … + A_p x_{t-p} + ε_t

"""

import numpy as np

from .core import SimulationStrategy


class VectorAutoregressionSimulation(SimulationStrategy):

    def get_dataset(self, params):

        samples = params.get("samples")
        timesteps = params.get("timesteps")
        edges = params.get("A.edges")
        nodes = params.get("A.nodes")

        diagonal_fixed = params.get("A.diagonal_fixed", True)
        diagonal_value = params.get("A.diagonal_value", 0.5)
        coefficient_range = params.get("coefficient_range", (0, 1))

        mask = self._generate_network_mask(nodes, edges, diagonal_fixed)
        A = self._generate_coefficient_matrix(
            mask, coefficient_range, diagonal_value, diagonal_fixed
        )

        n_transient = nodes * 100
        dataset = np.zeros((samples, timesteps, nodes))
        for i in range(samples):
            Y = np.zeros((timesteps + n_transient, len(A)))
            for t in range(timesteps + n_transient):
                epsilon = np.random.normal(0, 1, len(A))
                Y[t] = A @ Y[t - 1] + epsilon
            dataset[i, :, :] = Y[n_transient:]

        return (A, dataset.T)  # dataset.T => shape(nodes, timesteps, replications)
