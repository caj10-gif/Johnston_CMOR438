from __future__ import annotations

import numpy as np

#threshold rules for daily temps and rainfall

class DecisionTree:
    """Starter stub; replace class name, parameters, and methods per algorithm."""

    def __init__(self) -> None:
        pass

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        raise NotImplementedError("Implement fit() before running this estimator.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement predict() before running this estimator.")
