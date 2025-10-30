import os, contextlib

import pandas as pd
import numpy as np

import rpy2.robjects.packages as rpackages
from rpy2.robjects import StrVector, numpy2ri, pandas2ri

mlVAR = rpackages.importr("mlVAR")

from .core import InferenceMethod


class MultilevelVarInference(InferenceMethod):

    @classmethod
    def _preprocess(self, data, params=None):
        """
        Reshapes 3D array to long 2D DataFrame
        """
        data_transpose = np.transpose(data, (2, 1, 0))
        n_replications, n_timesteps, n_nodes = data_transpose.shape

        flat = data_transpose.reshape(-1, n_nodes)

        proc_cols = [f"V{i}" for i in range(n_nodes)]
        df = pd.DataFrame(flat, columns=proc_cols)

        df.insert(0, "ID", np.repeat(np.arange(n_replications), n_timesteps))

        return df

    @classmethod
    def _infer(self, data, params):
        n_lags = params.get("max_lag_source", 1)
        normalise = params.get("normalise", True)
        verbose = params.get("verbose", True)
        alpha = params.get("alpha", 0.05)

        pandas2ri.activate()
        numpy2ri.activate()

        proc_cols = StrVector(
            [f"V{i}" for i in range(data.shape[1] - 1)]  # = [V0, V1, ..., Vn_nodes]
        )

        rFitResults = mlVAR.mlVAR(
            data=data,
            vars=proc_cols,  # Vectors of variables to include in the analysis
            idvar="ID",  # String indicating the subject ID
            lags=n_lags,  # Vector indicating the lags to include
            estimator="lmer",  # The estimator to be used. "lmer" for sequential univariate multi-level estima- tion, "Mplus" for multivariate Bayesian estimation (requires Mplus), and "lm" for fixed effects estimation.
            contemporaneous="fixed",  # How should the contemporaneous networks be estimated? These networks are always estimated post-hoc by investigating the residuals of the temporal models. "correlated" and "orthogonal" run second multi-level models in which the networks are estimated using node-wise estimation. "fixed" and "unique" simply correlate the residuals, either by computing one network for all subjects (fixed) or a single network per per subject.
            temporal="orthogonal",  # How should the temporal effects be estimated? "correlated" estimates correlated random effects, "orthogonal" estimates non-correlated random effects and "fixed" estimates a model in which only the intercept is random. Defaults to "correlated" when the number of variables is less than 6 and "orthogonal" otherwise. "unique" uses lm to estimate an unique model for each subject.
            scale=normalise,  # Logical, should variables be standardized before estimation?
            scaleWithin=True,  # Logial, should variables be scaled within-person (set to FALSE to only center within-person)
            verbose=verbose,
        )
        results = rFitResults

        rMatrix = mlVAR.getNet(results, "temporal", nonsig="hide", alpha=alpha)
        matrix = np.asarray(rMatrix).T  # transposed columns and rows from mlVAR output

        pandas2ri.deactivate()
        numpy2ri.deactivate()

        return {"A": matrix}
