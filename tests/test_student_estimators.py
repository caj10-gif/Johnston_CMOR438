"""Unit tests for student-owned regression, classification, 
and clustering estimators. Will test each estimator's fit 
and predict methods, as well as validation error handling.
Integration check on Houston weather dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dsm_project.algorithms.baselines import MeanRegressor
from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.clustering.kmeans import WeatherRegimeClusterer
from dsm_project.algorithms.student.linear_models.linear_regression import (
    RidgeWeatherRegressor,
)
from dsm_project.algorithms.student.linear_models.logistic_regression import (
    LogisticWeatherClassifier,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset


def test_ridge_weather_regressor_fit_predict_and_baseline() -> None:
    '''
    Test RidgeWeatherRegressor fit and predict methods, 
    compare its performance to baseline MeanRegressor
    '''
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3))
    y = 20.0 + 3.5 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.2, size=80)

    model = RidgeWeatherRegressor(alpha=1.0)
    fitted = model.fit(X[:60], y[:60])
    assert fitted is model

    preds = model.predict(X[60:])
    assert preds.shape == (20,)
    assert np.issubdtype(preds.dtype, np.floating)
    assert np.isfinite(preds).all()

    baseline = MeanRegressor().fit(X[:60], y[:60])
    model_rmse = float(np.sqrt(np.mean((y[60:] - preds) ** 2)))
    base_rmse = float(np.sqrt(np.mean((y[60:] - baseline.predict(X[60:])) ** 2)))
    assert model_rmse < base_rmse


def test_ridge_weather_regressor_validation_errors() -> None:
    '''
    Reject invalid inputs and ensure proper error handling
    Raise ValueError for invalid hyperparameters, 
    shape mismatches, and non-finite values
    '''
    with pytest.raises(ValueError, match="alpha"):
        RidgeWeatherRegressor(alpha=0.0)

    model = RidgeWeatherRegressor(alpha=1.0)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(np.ones((4, 2)))

    with pytest.raises(ValueError, match="targets"):
        model.fit(np.ones((4, 2)), np.ones(3))

    with pytest.raises(ValueError, match="finite"):
        model.fit(np.ones((4, 2)), np.array([1.0, np.nan, 2.0, 3.0]))

    model.fit(np.ones((4, 2)), np.array([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="feature count"):
        model.predict(np.ones((4, 3)))


def test_logistic_weather_classifier_threshold_and_probabilities() -> None:
    '''
    Check thresholding behavior and probability outputs of LogisticWeatherClassifier
    '''
    rng = np.random.default_rng(7)
    X = rng.normal(size=(90, 2))
    signal = 1.8 * X[:, 0] - 1.2 * X[:, 1]
    rain_mm = np.where(signal > 0.2, 2.5 + rng.exponential(1.0, size=90), 0.0)

    clf = LogisticWeatherClassifier(c_value=1.0, rain_threshold=0.0)
    fitted = clf.fit(X[:70], rain_mm[:70])
    assert fitted is clf

    probs = clf.predict_proba(X[70:])
    preds = clf.predict(X[70:])
    assert probs.shape == (20, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert preds.shape == (20,)
    assert set(np.unique(preds)).issubset({0, 1})


def test_logistic_weather_classifier_validation_errors() -> None:
    '''
    Raise ValueError for invalid hyperparameters, shape mismatches, 
    and non-finite values in LogisticWeatherClassifier
    '''
    with pytest.raises(ValueError, match="c_value"):
        LogisticWeatherClassifier(c_value=-1.0)
    with pytest.raises(ValueError, match="rain_threshold"):
        LogisticWeatherClassifier(rain_threshold=-0.5)
    with pytest.raises(ValueError, match="max_iter"):
        LogisticWeatherClassifier(max_iter=0)

    clf = LogisticWeatherClassifier()
    with pytest.raises(RuntimeError, match="fit"):
        clf.predict(np.ones((3, 2)))
    with pytest.raises(RuntimeError, match="fit"):
        clf.predict_proba(np.ones((3, 2)))

    with pytest.raises(ValueError, match="two classes"):
        clf.fit(np.ones((4, 2)), np.zeros(4))


def test_weather_regime_clusterer_regimes_and_anomalies() -> None:
    '''
    Check that WeatherRegimeClusterer can identify regimes and 
    anomalies based on distance to cluster centroids
    '''
    rng = np.random.default_rng(123)
    cluster_a = rng.normal(loc=[0.0, 0.0], scale=0.3, size=(25, 2))
    cluster_b = rng.normal(loc=[6.0, 6.0], scale=0.3, size=(25, 2))
    outlier = np.array([[25.0, -25.0]])
    X = np.vstack([cluster_a, cluster_b, outlier])

    clusterer = WeatherRegimeClusterer(n_clusters=2, random_state=42)
    fitted = clusterer.fit(X[:50]) # fit on normal points only
    assert fitted is clusterer

    labels = clusterer.predict(X)
    dists = clusterer.transform(X)
    scores = clusterer.anomaly_score(X)

    assert labels.shape == (51,)
    assert set(np.unique(labels)).issubset({0, 1})
    assert dists.shape == (51, 2)
    assert scores.shape == (51,)
    assert (scores >= 0.0).all()
    assert int(np.argmax(scores)) == 50
    # outlier should have higher anomaly score than normal points
    assert scores[50] > np.median(scores[:50]) 


def test_weather_regime_clusterer_validation_errors() -> None:
    '''
    Raise ValueError for invalid hyperparameters, insufficient rows,
    and feature count mismatches in WeatherRegimeClusterer
    '''
    with pytest.raises(ValueError, match="n_clusters"):
        WeatherRegimeClusterer(n_clusters=1)
    with pytest.raises(ValueError, match="max_iter"):
        WeatherRegimeClusterer(max_iter=0)

    clusterer = WeatherRegimeClusterer(n_clusters=2)
    with pytest.raises(RuntimeError, match="fit"):
        clusterer.predict(np.ones((4, 2)))
    with pytest.raises(RuntimeError, match="fit"):
        clusterer.transform(np.ones((4, 2)))
    with pytest.raises(RuntimeError, match="fit"):
        clusterer.anomaly_score(np.ones((4, 2)))

    with pytest.raises(ValueError, match="n_clusters"):
        clusterer.fit(np.ones((1, 2)))

    # use distinct rows for valid fit 
    clusterer.fit(np.array([[0.0, 0.0], [1.0, 1.0],
                             [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]))
    with pytest.raises(ValueError, match="feature count"):
        clusterer.anomaly_score(np.ones((5, 3)))


def test_registered_student_estimators_on_houston_dataset() -> None:
    '''
    Integration test, ensure estimors can fit and 
    predict on Houston weather dataset without errors
    '''
    cfg = load_config(Path("configs/student.toml"))
    ds = load_project_dataset(cfg)

    reg_task = ds.tasks["regression"]
    reg_df = ds.observations[[*reg_task.feature_columns, 
                              reg_task.target_column]].dropna()
    reg_est = create_student_algorithm("student_ridge_regression").fit(
        reg_df[list(reg_task.feature_columns)].to_numpy(),
        reg_df[reg_task.target_column].to_numpy(),
    )
    assert np.isfinite(reg_est.predict(reg_df[list(
        reg_task.feature_columns)].to_numpy())).all()

    clf_task = ds.tasks["classification"]
    clf_df = ds.observations[[*clf_task.feature_columns, 
                              clf_task.target_column]].dropna()
    clf_est = create_student_algorithm("student_logistic_regression").fit(
        clf_df[list(clf_task.feature_columns)].to_numpy(),
        clf_df[clf_task.target_column].to_numpy(),
    )
    assert np.isfinite(clf_est.predict_proba(clf_df[list(
        clf_task.feature_columns)].to_numpy())).all()

    unsup_task = ds.tasks["unsupervised"]
    unsup_df = ds.observations[list(unsup_task.feature_columns)].dropna()
    unsup_est = create_student_algorithm("student_kmeans", 
                                         n_clusters=4, random_state=42).fit(
        unsup_df.to_numpy()
    )
    assert np.isfinite(unsup_est.anomaly_score(unsup_df.to_numpy())).all()