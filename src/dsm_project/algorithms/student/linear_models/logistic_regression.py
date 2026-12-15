"""(Student) Classification estimator for predicting daily rain events."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.baselines import _validated_rows


class LogisticWeatherClassifier(ClassifierMixin, BaseEstimator):
    """Predict daily rain occurrence using standardized logistic regression"""

    def __init__(
        self,
        c_value: float = 1.0,
        rain_threshold: float = 0.0,
        max_iter: int = 1000,
        class_weight: str | None = "balanced",
    ) -> None:
        # error messages for invalid hyperparameters
        if not np.isfinite(c_value) or c_value <= 0.0: 
            raise ValueError("c_value must be a positive finite float")
        if not np.isfinite(rain_threshold) or rain_threshold < 0.0:
            raise ValueError("rain_threshold must be a non-negative finite float")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.c_value = float(c_value)
        self.rain_threshold = float(rain_threshold)
        self.max_iter = int(max_iter)
        self.class_weight = class_weight

    def _prepare_targets(self, targets: ArrayLike, n_samples: int) -> NDArray[np.int64]:
        y_raw = np.asarray(targets, dtype=float)
        if y_raw.shape != (n_samples,): # error message for shape mismatch
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(y_raw).all(): # error message for non-finite values
            raise ValueError("targets must contain only finite values")

        unique_vals = np.unique(y_raw)
        if set(unique_vals).issubset({0.0, 1.0}):
            return y_raw.astype(np.int64)
        return (y_raw > self.rain_threshold).astype(np.int64)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit standardized logistic regression on validated features and labels"""
        X = _validated_rows(features)
        y = self._prepare_targets(targets, X.shape[0])
        if np.unique(y).size < 2: # error message for insufficient class diversity
            raise ValueError("targets must contain at least two classes to fit")

        self._model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=self.c_value,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
            ),
        )
        self._model.fit(X, y)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.asarray(
            self._model.named_steps["logisticregression"].classes_,
            dtype=np.int64,
        )
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probability estimates (aligned with input rows)"""
        if not hasattr(self, "_model"): # error message for calling predict before fit
            raise RuntimeError("fit must be called before prediction")
        X = _validated_rows(features)
        if X.shape[1] != self.n_features_in_: # error message for feature count mismatch
            raise ValueError("prediction feature count differs from fitting")

        probs = self._model.predict_proba(X)
        return np.asarray(probs, dtype=np.float64)

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return predicted binary class labels (aligned with input rows)"""
        if not hasattr(self, "_model"): # error message for calling predict before fit
            raise RuntimeError("fit must be called before prediction")
        X = _validated_rows(features)
        if X.shape[1] != self.n_features_in_: # error message for feature count mismatch
            raise ValueError("prediction feature count differs from fitting")

        preds = self._model.predict(X)
        return np.asarray(preds, dtype=np.int64)

'''[tasks.classification]
name = "Classify Daily Rain Event"
target = "rain_sum (mm)"
metric = "balanced_accuracy"'''
