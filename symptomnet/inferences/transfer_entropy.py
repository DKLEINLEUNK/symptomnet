"""Specific inference methods"""

import os, contextlib

import numpy as np

from idtxl.multivariate_te import MultivariateTE
from idtxl.data import Data

from .core import InferenceMethod


@contextlib.contextmanager
def silence_idtxl():
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(
        devnull
    ), contextlib.redirect_stderr(devnull):
        yield


class IDTxlInferenceBase(InferenceMethod):
    """Base class for IDTxl-based inference methods"""

    skip_registry = True  # do not register the base class as an inference method
    cmi_estimator = None

    @classmethod
    def __init__(self):
        super().__init__()

    @classmethod
    def _preprocess(self, data, params):
        normalise = params.get("normalise", True)
        verbose = params.get("verbose")

        context = silence_idtxl() if not verbose else contextlib.nullcontext()
        with context:
            df = Data(data=data, dim_order="psr", normalise=normalise)

        return df

    @classmethod
    def _infer(self, data, params):
        verbose = params.get("verbose", False)
        context = silence_idtxl() if not verbose else contextlib.nullcontext()

        with context:
            fdr = params.get("fdr", True)
            max_lag_sources = params.get("max_lag_sources", 1)
            min_lag_sources = params.get("min_lag_sources", 1)
            alpha = params.get("alpha", 0.05)

            n_perm = int(1 / alpha) + 1

            settings = {
                "cmi_estimator": self.cmi_estimator,
                "verbose": verbose,
                "fdr_correction": fdr,
                "max_lag_sources": max_lag_sources,
                "min_lag_sources": min_lag_sources,
                "alpha_max_stats": alpha,
                "alpha_min_stats": alpha,
                "alpha_fdr": alpha,
                "fdr_constant": 1,
                "alpha_max_stat": alpha,  # unsure if this parameter can be overruled
                "alpha_min_stat": alpha,  # unsure if this parameter can be overruled
                "alpha_omnibus": alpha,
                "alpha_max_seq": alpha,
                "n_perm_max_stat": n_perm,
                "n_perm_min_stat": n_perm,
                "n_perm_omnibus": n_perm,
                "n_perm_max_seq": n_perm,
            }

            inference = MultivariateTE()
            results = inference.analyse_network(settings=settings, data=data)

            n_nodes = results.data_properties["n_nodes"]
            matrix = np.zeros((n_nodes, n_nodes), dtype=float)
            for target in range(0, n_nodes):
                target_results = results.get_single_target(target, fdr=False)
                sources = target_results.get(
                    "selected_vars_sources", []
                )  # = tuples of (source, lag)
                sources_te = target_results.get("selected_sources_te", [])
                if not sources or len(sources_te) == 0:
                    continue
                for i_source, (source, _lag) in enumerate(sources):
                    matrix[target, source] = float(sources_te[i_source])

        return {"A": matrix}


class TranferEntropyGaussianInference(IDTxlInferenceBase):
    """IDTxl inference with Gaussian CMI estimator"""

    skip_registry = False  # then, register the subclasses
    registry_key = "te_gaussian"  # optionally, add a custom registry key (by default 'transfer_entropy_gaussian')
    cmi_estimator = "JidtGaussianCMI"

    @classmethod
    def __init__(self):
        super().__init__()


class TransferEntropyKraskovInference(IDTxlInferenceBase):
    """IDTxl inference with Kraskov CMI estimator"""

    skip_registry = False
    registry_key = "te_kraskov"
    cmi_estimator = "JidtKraskovCMI"

    @classmethod
    def __init__(self):
        super().__init__()
