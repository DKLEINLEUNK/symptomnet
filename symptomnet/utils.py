"""Utilities module for i/o, calculations, and plotting"""

from typing import Any, Union, Dict, Final, Union
from pathlib import Path

PathLike = Union[str, Path]

import bz2
import datetime as _dt
import gzip
import pickle
import re
import unicodedata

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import KBinsDiscretizer


def _ensure_path(path: PathLike) -> Path:
    """Create parent directories if `path` is not available"""
    p = Path(path)
    if not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_pickle(
    obj: Any,
    path: PathLike,
    protocol: int | None = None,
    compress: bool | str = False,
) -> Path:
    """
    Serialises `obj` to `path` using pickle.

    Args
    ----
    obj
        Object to serialise
    path
        Destination file path
    protocol
        Pickle protocol version (defaults to `pickle.HIGHEST_PROTOCOL`)
    compress
        `True` or `"gz"`/`"bz2"` for Gzip or BZip2 compression.
        `False` (default) writes a plain pickle.
    """
    p = _ensure_path(path)

    protocol = pickle.HIGHEST_PROTOCOL if protocol is None else protocol

    if compress:
        algo = "gz" if compress is True else str(compress)
        if algo not in {"gz", "bz2"}:
            raise ValueError("compress must be True, 'gz', or 'bz2'")

        if p.suffix != f".{algo}":
            p = (
                p.with_suffix(p.suffix + f".{algo}")
                if p.suffix
                else p.with_suffix(f".{algo}")
            )

        opener = gzip.open if algo == "gz" else bz2.open
        with opener(p, "wb") as fp:
            pickle.dump(obj, fp, protocol=protocol)
    else:
        with p.open("wb") as fp:
            pickle.dump(obj, fp, protocol=protocol)

    return p


def load_pickle(path: PathLike, *, compressed: bool | None = None) -> Any:
    """
    Loads pickled object from `path`

    Args
    ----
    path
        File path to read from
    compressed
        Overrides automatic detection of compression based on the file
        extension. `True` assumes Gzip for `*.gz` and BZip2 otherwise.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    compressed = p.suffix in {".gz", ".bz2"}

    if not compressed:
        with p.open("rb") as fp:
            return pickle.load(fp)

    opener = gzip.open if p.suffix == ".gz" else bz2.open
    with opener(p, "rb") as fp:
        return pickle.load(fp)


_DEFAULT_FMT: Final = "%Y%m%d_%H%M%S"


def get_datetime(
    fmt: str = _DEFAULT_FMT, tz: str | _dt.tzinfo | None = None
) -> str:  # noqa: D401
    """
    Return *now* formatted for filenames.

    Parameters
    ----------
    fmt
        `strftime` format string. Defaults to ``YYYYMMDD_HHMMSS`` (e.g. *20250423_142530*).
    tz
        Time zone. Accepts:
        * ``None`` - your local system time (using :pyfunc:`datetime.datetime.now().astimezone`).
        * A string like ``"UTC"`` or ``"Europe/Amsterdam"`` (requires Python ≥3.9 for
          :pymod:`zoneinfo`).
        * A concrete :class:`datetime.tzinfo` instance.
    """
    if tz is None:
        now = _dt.datetime.now().astimezone()
    else:
        if isinstance(tz, str):
            try:
                from zoneinfo import ZoneInfo
            except ModuleNotFoundError as exc:  # pragma: no cover—Py<3.9
                raise RuntimeError("get_datetime(tz='…') requires Python 3.9+") from exc
            tzinfo = ZoneInfo(tz)
        else:
            tzinfo = tz
        now = _dt.datetime.now(tzinfo)
    stamp = now.strftime(fmt)
    return stamp


_SLUG_PATTERN: Final = re.compile(r"[^A-Za-z0-9._-]+")


def slugify(value: str, *, maxlen: int | None = 255) -> str:  # noqa: D401
    """
    Make *value* safe for filenames and URLs (ASCII only).

    * Diacritics are stripped via :pymod:`unicodedata`.
    * Lower-case letters, digits, *.* *-* *_* are kept; everything else → ``-``.
    * Consecutive dashes collapse into one.
    * Optionally truncated to *maxlen*.
    """
    nfkd = unicodedata.normalize("NFKD", value)
    ascii_str = nfkd.encode("ASCII", "ignore").decode("ASCII")
    slug = _SLUG_PATTERN.sub("-", ascii_str).strip("-._").lower()
    slug = re.sub("-+", "-", slug)  # collapse repeats
    if maxlen is not None:
        slug = slug[:maxlen].rstrip("-._")
    return slug


def uniquify_path(
    base: Union[str, Path], *, fmt: str = _DEFAULT_FMT
) -> Path:  # noqa: D401
    """
    Return *base* with ``_<timestamp>`` inserted before the suffix.

    Example
    -------
    >>> from utils.helpers import uniquify_path
    >>> uniquify_path("models/checkpoint.pt")
    PosixPath('models/checkpoint_20250423_142530.pt')
    """
    base = Path(base)
    stamp = get_datetime(fmt=fmt)
    if base.suffix:
        new = base.with_name(f"{base.stem}_{stamp}{base.suffix}")
    else:
        new = base.with_name(f"{base.name}_{stamp}")
    return new


def get_confusion_matrix(A_true, A_inferred):
    A_true[np.diag_indices_from(A_true)] = 0
    A_inferred[np.diag_indices_from(A_inferred)] = 0

    mask_true = A_true != 0
    mask_inferred = A_inferred != 0

    tp = np.logical_and(mask_true, mask_inferred).sum()
    fp = np.logical_and(~mask_true, mask_inferred).sum()
    fn = np.logical_and(mask_true, ~mask_inferred).sum()
    tn = (
        np.logical_and(~mask_true, ~mask_inferred).sum() - 5
    )  # accounts for removed diagonal

    return np.array([[tp, fn], [fp, tn]])


def get_fpr(A_true, A_inferred):
    A_true[np.diag_indices_from(A_true)] = 0
    A_inferred[np.diag_indices_from(A_inferred)] = 0

    mask_true = A_true != 0
    mask_inferred = A_inferred != 0

    tp = np.logical_and(mask_true, mask_inferred).sum()
    fp = np.logical_and(~mask_true, mask_inferred).sum()
    fn = np.logical_and(mask_true, ~mask_inferred).sum()
    tn = (
        np.logical_and(~mask_true, ~mask_inferred).sum() - 5
    )  # accounts for removed diagonal

    return fp / (fp + tn) if (fp + tn) > 0 else None


def get_recall(A_true, A_inferred):
    A_true[np.diag_indices_from(A_true)] = 0
    A_inferred[np.diag_indices_from(A_inferred)] = 0

    mask_true = A_true != 0
    mask_inferred = A_inferred != 0

    tp = np.logical_and(mask_true, mask_inferred).sum()
    fp = np.logical_and(~mask_true, mask_inferred).sum()
    fn = np.logical_and(mask_true, ~mask_inferred).sum()
    tn = (
        np.logical_and(~mask_true, ~mask_inferred).sum() - 5
    )  # accounts for removed diagonal

    return tp / (tp + fn) if (tp + fn) > 0 else None


def get_precision(A_true, A_inferred):
    A_true[np.diag_indices_from(A_true)] = 0
    A_inferred[np.diag_indices_from(A_inferred)] = 0

    mask_true = A_true != 0
    mask_inferred = A_inferred != 0

    tp = np.logical_and(mask_true, mask_inferred).sum()
    fp = np.logical_and(~mask_true, mask_inferred).sum()
    fn = np.logical_and(mask_true, ~mask_inferred).sum()
    tn = (
        np.logical_and(~mask_true, ~mask_inferred).sum() - 5
    )  # accounts for removed diagonal

    return tp / (tp + fp) if (tp + fp) > 0 else None


def get_f1(A_true, A_inferred):
    A_true[np.diag_indices_from(A_true)] = 0
    A_inferred[np.diag_indices_from(A_inferred)] = 0

    mask_true = A_true != 0
    mask_inferred = A_inferred != 0

    tp = np.logical_and(mask_true, mask_inferred).sum()
    fp = np.logical_and(~mask_true, mask_inferred).sum()
    fn = np.logical_and(mask_true, ~mask_inferred).sum()
    tn = (
        np.logical_and(~mask_true, ~mask_inferred).sum() - 5
    )  # accounts for removed diagonal

    return (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None


def get_metrics(results: Dict[str, Any]) -> None:
    metrics = {
        "var": {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "F1": 0,
            "recall": 0,
            "precision": 0,
            "fpr": 0,
            "accuracy": 0,
        },
        "gc": {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "F1": 0,
            "recall": 0,
            "precision": 0,
            "fpr": 0,
            "accuracy": 0,
        },
        "te": {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "F1": 0,
            "recall": 0,
            "precision": 0,
            "fpr": 0,
            "accuracy": 0,
        },
    }

    A_true = results["coefficient_matrices"][0]
    A_var = results["results"]["inferences"]["MultilevelVarInference"]
    A_gc = results["results"]["inferences"]["IDTxlInferenceGaussian"]
    A_te = results["results"]["inferences"]["IDTxlInferenceKraskov"]

    A_true[np.diag_indices_from(A_true)] = 0
    A_var[np.diag_indices_from(A_var)] = 0
    A_gc[np.diag_indices_from(A_gc)] = 0
    A_te[np.diag_indices_from(A_te)] = 0

    true = A_true != 0
    var = A_var != 0
    gc = A_gc != 0
    te = A_te != 0

    methods = {"var": var, "gc": gc, "te": te}

    for method_name, method_pred in methods.items():
        tp = np.logical_and(true, method_pred).sum()
        fp = np.logical_and(~true, method_pred).sum()
        fn = np.logical_and(true, ~method_pred).sum()
        tn = np.logical_and(~true, ~method_pred).sum()

    for method_name in metrics:
        metrics[method_name]["tn"] = metrics[method_name]["tn"] - 5

    for method_name, counts in metrics.items():

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0

        metrics[method_name]["recall"] += recall
        metrics[method_name]["precision"] += precision
        metrics[method_name]["fpr"] += fpr

    return metrics


def print_metrics(A, results: Dict[str, Any]) -> None:
    metrics = {
        "var": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "gc": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "te": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
    }

    A_true = A[0]
    A_var = results["inferences"]["MultilevelVarInference"]
    A_gc = results["inferences"]["IDTxlInferenceGaussian"]
    A_te = results["inferences"]["IDTxlInferenceKraskov"]

    A_true[np.diag_indices_from(A_true)] = 0
    A_var[np.diag_indices_from(A_var)] = 0
    A_gc[np.diag_indices_from(A_gc)] = 0
    A_te[np.diag_indices_from(A_te)] = 0

    true = A_true != 0
    var = A_var != 0
    gc = A_gc != 0
    te = A_te != 0

    methods = {"var": var, "gc": gc, "te": te}

    for method_name, method_pred in methods.items():
        tp = np.logical_and(true, method_pred).sum()
        fp = np.logical_and(~true, method_pred).sum()
        fn = np.logical_and(true, ~method_pred).sum()
        tn = np.logical_and(~true, ~method_pred).sum()

        metrics[method_name]["tp"] += tp
        metrics[method_name]["fp"] += fp
        metrics[method_name]["fn"] += fn
        metrics[method_name]["tn"] += tn

    for method_name in metrics:
        metrics[method_name]["tn"] = metrics[method_name]["tn"] - 5

    print("=" * 80)
    print(
        f"{'Method':<8} {'TP':<6} {'FP':<6} {'FN':<6} {'TN':<6} {'F1':<6} {'Recall':<8} {'Precision':<10} {'Accuracy':<9} {'FPR':<6}"
    )
    print("-" * 80)

    for method_name, counts in metrics.items():
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        tn = counts["tn"]

        F1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0

        print(
            f"{method_name.upper():<8} {tp:<6} {fp:<6} {fn:<6} {tn:<6} {F1:<6.3f} {recall:<8.3f} {precision:<10.3f} {accuracy:<9.3f} {fpr:<6.3f}"
        )

    print("=" * 80)


def generate_coefficient_matrix(
    n_nodes: int, n_edges: int, U: list = [0, 1], diag_entries: float = 0.5
) -> np.ndarray:
    """
    Generates a coefficient matrix for VAR(1) process

    Args
    ----
    n_nodes:
        Number of nodes (variables)
    n_edges:
        Number of connections between nodes
    U:
        Range for uniform weight distribution [min, max]
    diag_entries:
        The values on the diagonal of the matrix (assumed to be fixed, default = 0.5)

    Returns
    -------
    A:
        Coefficient matrix
    """
    mask = np.zeros((n_nodes, n_nodes), dtype=bool)
    rows, cols = np.where(~np.eye(n_nodes, dtype=bool))  # excludes the diagonal
    total = rows.size

    rng = np.random.default_rng()  # TODO use seed?
    picks = rng.choice(total, size=n_edges, replace=False)
    mask[rows[picks], cols[picks]] = True

    weights = np.random.uniform(low=U[0], high=U[1], size=(n_nodes, n_nodes))
    A = np.where(mask, weights, 0)  # Remove the extra np.array wrapper

    np.fill_diagonal(A, diag_entries)
    return A


def generate_coefficient_matrix_bounded(
    n_nodes: int, n_edges: int, U: tuple = (0, 1), diagonal: float = 0.5
) -> np.ndarray:
    """
    Generates a coefficient matrix for VAR(1) process with stability guarantee

    Args
    ----
    n_nodes:
        Number of nodes (variables)
    n_edges:
        Number of connections between nodes
    U:
        Range for uniform weight distribution [min, max]
    diag_entries:
        The values on the diagonal of the matrix (assumed to be fixed, default = 0.5)

    Returns
    -------
    A:
        Coefficient matrix with spectral radius < 1
    """
    mask = np.zeros((n_nodes, n_nodes), dtype=bool)
    rows, cols = np.where(~np.eye(n_nodes, dtype=bool))  # excludes the diagonal
    total = rows.size

    rng = np.random.default_rng()  # TODO use seed?
    picks = rng.choice(total, size=n_edges, replace=False)
    mask[rows[picks], cols[picks]] = True

    weights = np.random.uniform(low=U[0], high=U[1], size=(n_nodes, n_nodes))
    A = np.where(mask, weights, 0)

    normalised_sum = 1 - diagonal - 0.05
    row_sums = np.abs(A).sum(axis=1)
    for i_row, row_sum in enumerate(row_sums):
        if row_sum > 0:  # ensure there are entries on the row
            A[i_row] = A[i_row] / row_sum * normalised_sum

    np.fill_diagonal(A, diagonal)

    return A


def get_spectral_radius(A: np.ndarray) -> float:
    """
    Calculate the spectral radius of coefficient matrix A

    For VAR(1) stability: spectral radius < 1
    """
    eigenvalues = np.linalg.eigvals(A)
    return np.max(np.abs(eigenvalues))


def get_bins(data: np.ndarray, bin_method: str, n_bins: int) -> np.ndarray:
    """
    Bin dataset
    """
    if n_bins:
        all_data = np.vstack(data)
        discretizer = KBinsDiscretizer(
            n_bins=n_bins, encode="ordinal", strategy=bin_method
        )
        discretizer.fit(all_data)
        data_binned = np.array([discretizer.transform(rep) for rep in data])
        return data_binned

    else:
        return data


def add_measurement_error(data: np.ndarray, error_scale: float):
    return data + error_scale * np.random.normal(loc=0.0, scale=1.0, size=data.shape)


def plot_spectral_radius_distribution(
    spectral_radii: np.ndarray, title: str = "Distribution of Spectral Radii"
):
    """
    Plots a histogram of spectral radii from multiple simulations.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(spectral_radii, bins=30, alpha=0.7, color="skyblue", edgecolor="black")
    plt.axvline(
        x=1.0,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Stability Threshold (ρ = 1)",
    )
    plt.xlabel("Spectral Radius (ρ)")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
