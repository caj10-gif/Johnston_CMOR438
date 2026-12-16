"""(Student) Unsupervised estimator for daily weather regimes and anomalies."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.baselines import _validated_rows


class WeatherRegimeClusterer(ClusterMixin, BaseEstimator):
    """Group daily weather states into regimes, score regime anomalies"""

    def __init__(
        self,
        n_clusters: int = 4,
        random_state: int = 42,
        max_iter: int = 300,
    ) -> None:
        # error messages for invalid hyperparameters
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Fit standardized K-means weather regimes on
          (validated) 2D features"""
        del targets
        X = _validated_rows(features)
        if X.shape[0] < self.n_clusters: # insufficient rows error
            raise ValueError("features must contain at least n_clusters rows")

        self._pipeline = make_pipeline(
            StandardScaler(),
            KMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                n_init="auto",
                max_iter=self.max_iter,
            ),
        )
        self._pipeline.fit(X)
        self.n_features_in_ = X.shape[1]
        self.cluster_centers_scaled_ = np.asarray(
            self._pipeline.named_steps["kmeans"].cluster_centers_,
            dtype=np.float64,
        )
        return self

    def _validated_predict_input(self, features: ArrayLike) -> NDArray[np.float64]:
        if not hasattr(self, "_pipeline"): 
            # error message for calling predict before fit
            raise RuntimeError("fit must be called before prediction")
        X = _validated_rows(features)
        if X.shape[1] != self.n_features_in_: # error message for feature count mismatch
            raise ValueError("prediction feature count differs from fitting")
        return X

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Assign each observation to nearest weather regime index"""
        X = self._validated_predict_input(features)
        labels = self._pipeline.predict(X)
        return np.asarray(labels, dtype=np.int64)

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Compute distances from each observation to all regime centroids"""
        X = self._validated_predict_input(features)
        distances = self._pipeline.transform(X)
        return np.asarray(distances, dtype=np.float64)

    def anomaly_score(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return distance to assigned regime centroid (higher = more unusual)"""
        X = self._validated_predict_input(features)
        labels = self.predict(X)
        distances = self.transform(X)
        scores = distances[np.arange(X.shape[0]), labels]
        return np.asarray(scores, dtype=np.float64)

'''[tasks.unsupervised]
name = "Investigate Daily Weather Regimes and Anomalies"
metric = "silhouette_and_stability"'''
