from __future__ import annotations

import numpy as np


class LogisticRegressor:
    """Starter stub; replace class name, parameters, and methods per algorithm."""

    def __init__(self) -> None:
        pass

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        raise NotImplementedError("Implement fit() before running this estimator.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement predict() before running this estimator.")
