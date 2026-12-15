
"""(Student) Regression estimator for predicting continuous weather targets."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.baselines import _validated_rows


class RidgeWeatherRegressor(RegressorMixin, BaseEstimator):
    """Predict daily mean temp using standardized ridge regression"""

    def __init__(self, alpha: float = 1.0) -> None:
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be a positive finite float")
        self.alpha = float(alpha)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit standardized ridge regression on 
        (validated) 2D features and 1D targets"""

        X = _validated_rows(features)
        y = np.asarray(targets, dtype=float)
        if y.shape != (X.shape[0],): # error message for shape mismatch
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y).all():
            raise ValueError("targets must contain only finite values")

        self._model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=self.alpha),
        )
        self._model.fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return continuous predictions aligned with input rows"""

        if not hasattr(self, "_model"): # error message for calling predict before fit
            raise RuntimeError("fit must be called before prediction")
        X = _validated_rows(features)
        if X.shape[1] != self.n_features_in_: # error message for feature count mismatch
            raise ValueError("prediction feature count differs from fitting")

        predictions = self._model.predict(X)
        return np.asarray(predictions, dtype=np.float64)