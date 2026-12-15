# ADR 0001: Project scope

- Status: proposed
- Date: 2026-12-14

## Context

This project builds a prediction model off of a dataset of daily weather observations of Houston, Texas. It establishes a reproducable modeling and software scope across the estimators: regression, binary rain classification, and unsupervised weather anomaly analysis. 

This was completed as an individual project, the scope of the project needed to be realistic given timeline and contributor constraints. The dataset has continuous measurements that required target preparation and seperation of the training and test data. The project runs in a uv environment and the dsm-project kernel on VSCode. 

## Decision

The project uses three estimators implemented in 'src/dsm_project/algorithms/student/' then registered in 'src/dsm_project/algorithms/registry.py', and evaluated with the shared data and set boundaries. 
Estimators:
- student_ridge_regression/RidgeWeatherRegressor: predicts the continuous daily regression target, evaluated with root_mean_squared_error and reference candidates
- student_logistic_regression/LogisticWeatherClassifier: predicts daily binary rain alerts (0/1 threshold for rain_sum (mm)), is preprocesses to be leak safe and split, then evaluated with balances_accuracy
- student_kmeans/WeatherRegimeCLusterer: identifies daily weather regimes and anomaly scores, paired with projection diagnostics in the notebooks
Interfaces: configuration is given in configs/student.toml, validated with csv_adapter . The notebooks resolve the repository root and call the package code

## Alternatives considered

Additional algorithms were not necessary given that the estimators that were used covered the scope of the project while fitting within the project constraints. Preprocessing inside notebook was not used over a leakage safe pipeline evaluation in order to have consistent and testable results across the notebooks. Rainfall data without thresholding was not an option due to single sample class errors. 

## Consequences

The project codebase is maintainable and reproducable with all the algorithms being testable. This limited model diversity does make the project unsuitable for understanding sub-daily weather patterns or extreme weather patterns. These descisions should be revisited if need arrises for additional algorithms or the project needs to change scale to a sub-daily dataset. 
