"""Continuous Autoregression"""

import numpy as np
from typing import Any

from .core import SimulationStrategy


def sample_eigenvalues(
    n, pairs=0, real_range=(-3.0, -0.2), imag_range=(0.5, 2.0), seed=None
):
    """
    Samples eigenvalue blocks:
        - real negatives, or
        - 2x2 blocks for oscillatory pairs

    Args:
        `n` (int): number of eigenvalues (nodes)
        `pairs` (int): number of oscillatory pairs
        `real_range` (tuple): range for uniformly drawing reals
        `imag_range` (tuple): range for uniformly drawing imaginaries

    Returns:
        List of `('real', a)` or `('complex', (a, b))`
    """
    if 2 * pairs > n:
        raise ValueError(f"Too many oscillatory pairs for n={n}. Max is {n//2}.")

    rng = np.random.default_rng(seed)
    reals = n - 2 * pairs
    low_r, high_r = sorted(np.abs(real_range))
    blocks = []

    for _ in range(reals):
        a = -rng.uniform(low_r, high_r)
        blocks.append(("real", a))

    for _ in range(pairs):
        a = -rng.uniform(low_r, high_r)
        b = rng.uniform(*imag_range)
        blocks.append(("complex", (a, b)))

    rng.shuffle(blocks)
    return blocks


def build_block_upper_triangular(blocks):
    """
    Builds block upper-triangular matrix S with the given eigenvalue blocks.

    Returns:
        `S`: matrix
        `block_ranges`: list of (i0, i1) index ranges for each diagonal block
    """
    n = sum(1 if t == "real" else 2 for t, _ in blocks)
    S = np.zeros((n, n))
    block_ranges = []
    i = 0
    for t, val in blocks:
        if t == "real":
            S[i, i] = val
            block_ranges.append((i, i + 1))
            i += 1
        else:
            a, b = val
            S[i : i + 2, i : i + 2] = [[a, b], [-b, a]]
            block_ranges.append((i, i + 2))
            i += 2
    return S, block_ranges


def add_offdiagonals(S, block_ranges, edges, pairs, offdiag_scale=1, seed=None):
    """
    Adds random off-diagonal entries strictly above block diagonal.
    Keeps eigenvalues intact (i.e. retains block upper-triangular).
    """
    rng = np.random.default_rng(seed)
    diagonals = int(np.count_nonzero(S))

    free_positions = []
    for i0, i1 in block_ranges:
        for j0, j1 in block_ranges:
            if i1 <= j0:  # block i before block j
                for ii in range(i0, i1):
                    for jj in range(j0, j1):
                        free_positions.append((ii, jj))

    maximum = len(free_positions) + pairs
    minimum = 2 * pairs

    if not (minimum <= edges <= maximum):
        raise ValueError(
            f"Requested edges={edges} infeasible.\n"
            f"Feasible range is [{minimum}, {maximum}]."
        )

    new_edges = edges - minimum

    if new_edges > 0:
        idx = rng.choice(len(free_positions), size=new_edges, replace=False)
        for k in idx:
            i, j = free_positions[k]
            S[i, j] = rng.normal(scale=offdiag_scale)
    return S


def apply_similarity_transformation(S, seed=None):
    """
    Applies random similarity permutation: A = P S P^T
    """
    rng = np.random.default_rng(seed)
    n = S.shape[0]
    P = np.eye(n)[rng.permutation(n)]
    A = P @ S @ P.T
    return A, P


def generate_matrix(
    n: int,
    edges: int,
    pairs: int = 0,
    real_range: tuple = (-3.0, -0.2),
    imag_range: tuple = (0.5, 2.0),
    offdiag_scale: float = 1,
    seed: Any = None,
    return_eigs: bool = False,
    return_P: bool = False,
):
    """
    Constructs a real Hurwitz matrix given number of edges and oscillatory pairs.

    Args:
        `n` (int): number of eigenvalues (or nodes)
        `edges` (int): number of edges
        `pairs` (int): number of oscillatory pairs
        `real_range` (tuple): range for uniformly drawing reals
        `imag_range` (tuple): range for uniformly drawing imaginaries
        `offdiag_scale` (float): scale of normal distribution for sampling off-diagonal entries
        `seed` (Any): random seed to use
        `return_eigs` (bool): if true, returns (A, eigenvalues) tuple
        `return_P` (bool): if true, returns (A, P) tuple where P is the similarity transformation matrix

    Returns:
        outs (tuple): Matrix `A` (if specified, eigenvalues and P)
    """
    blocks = sample_eigenvalues(n, pairs, real_range, imag_range, seed)

    S, block_ranges = build_block_upper_triangular(blocks)

    S = add_offdiagonals(S, block_ranges, edges, pairs, offdiag_scale, seed)

    A, P = apply_similarity_transformation(S, seed)

    eigs = []
    for t, val in blocks:
        if t == "real":
            eigs.append(val)
        else:
            a, b = val
            eigs.extend([a + 1j * b, a - 1j * b])

    outs = (A,)

    if return_eigs:
        outs += (np.array(eigs),)

    if return_P:
        outs += (P,)

    return outs


class ContinuousAutoregression(SimulationStrategy):

    def get_dataset(self, params):
        samples = params.get("samples")
        timesteps = params.get("timesteps")

        edges = params.get("A.edges")
        nodes = params.get("A.nodes")
        pairs = params.get("A.pairs")
        offdiagonal_scale = params.get("A.offdiagonal_scale", 1)

        dt = params.get("dt", 1e-2)  # Euler–Maruyama step size
        x0 = params.get("x0", 0.0)  # can be float or array-like of length nodes
        sample_dt = params.get("sample_dt", dt)  # how often to record samples
        sample_spacing = params.get("sample_spacing", "even")

        A, _ = generate_matrix(
            n=nodes,
            edges=edges,
            pairs=pairs,
            real_range=(-3.0, -0.2),
            imag_range=(0.5, 2.0),
            offdiag_scale=offdiagonal_scale,
            seed=None,
            return_eigs=True,
            return_P=False,
        )

        n_transient_steps = nodes * 10

        Adt = A * dt
        sqrt_dt = np.sqrt(dt)
        d = nodes
        rng = np.random.default_rng(None)  # TODO use seed

        x0 = np.asarray(x0, dtype=float)
        if x0.shape == ():  # scalar -> broadcast
            x0 = np.full(d, float(x0))
        else:
            assert x0.shape == (d,), "x0 must be scalar or have shape (nodes,)"

        step_ratio = int(round(sample_dt / dt))
        assert np.isclose(
            sample_dt, step_ratio * dt
        ), "sample_dt must be an integer multiple of dt"
        total_steps = n_transient_steps + timesteps * step_ratio

        dataset = np.zeros((samples, timesteps, d), dtype=float)

        for i in range(samples):
            Y = np.zeros((total_steps + 1, d), dtype=float)
            Y[0] = x0
            step_count = 0

            for t in range(total_steps):
                drift = Y[t] @ Adt.T
                noise = sqrt_dt * rng.standard_normal(d)
                Y[t + 1] = Y[t] + drift + noise
                step_count += 1

            transient_end = n_transient_steps + 1

            if sample_spacing == "even":
                sample_indices = np.arange(transient_end, total_steps + 1, step_ratio)
                dataset[i, :, :] = Y[sample_indices[:timesteps]]
                print(sample_indices)

            elif sample_spacing == "random":
                available_steps = np.arange(transient_end, total_steps + 1)
                sample_indices = np.sort(
                    rng.choice(available_steps, size=timesteps, replace=False)
                )
                dataset[i, :, :] = Y[sample_indices[:timesteps]]

            elif sample_spacing == "random-per-node":
                available_steps = np.arange(transient_end, total_steps + 1)
                for j in range(d):
                    sample_indices = np.sort(
                        rng.choice(available_steps, size=timesteps, replace=False)
                    )
                    dataset[i, :, j] = Y[sample_indices, j]

        return (A, dataset.T)  # dataset.T => shape (nodes, timesteps, samples)


if __name__ == "__main__":

    A = generate_matrix(
        n=5,
        edges=1,
        pairs=2,
        real_range=(-3.0, -0.2),
        imag_range=(0.5, 2.0),
        offdiag_scale=1,
        seed=None,
        return_eigs=False,
        return_P=False,
    )

    print(A[0])

    print()

    print("Non-zero: ", np.count_nonzero(A))

    print()

    print(np.linalg.eig(A)[0])
