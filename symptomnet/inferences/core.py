"""Core abstractions of the inferences"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd
import numpy as np

from symptomnet.utils import (
    get_confusion_matrix,
    get_fpr,
    get_precision,
    get_recall,
    get_f1,
)


class InferenceMethod(ABC):
    """Base class of all inference methods"""

    @classmethod
    def run(
        self, A_true: np.ndarray, data: np.ndarray, params: Dict[str, Any]
    ) -> np.ndarray:
        """
        Template method that defines the inference workflow
        """
        self._validate_data(data)
        preprocessed_data = self._preprocess(data=data, params=params)
        results = self._infer(data=preprocessed_data, params=params)
        return self._format_results(A_true=A_true, results=results)

    @classmethod
    def _format_results(
        self, A_true: np.ndarray, results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Common output format
        """
        confusion_matrix = get_confusion_matrix(
            A_true, results["A"]
        )  # NOTE : Removes diagonal values from A

        fpr = get_fpr(A_true, results["A"])
        recall = get_recall(A_true, results["A"])
        precision = get_precision(A_true, results["A"])
        f1 = get_f1(A_true, results["A"])

        return {
            "A_true": A_true,
            "A": results["A"],
            "confusion_matrix": confusion_matrix,
            "fpr": fpr,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        }

    @classmethod
    def _validate_data(self, data: np.ndarray) -> None:
        """
        Common validation logic
        """
        return data

    @classmethod
    @abstractmethod
    def _preprocess(self, data: np.ndarray, params: Dict[str, Any]) -> pd.DataFrame:
        """
        Specific data preprocessing required by inference logic
        """
        pass

    @classmethod
    @abstractmethod
    def _infer(self, data: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Specific inference logic
        """
        pass
