# Model card

## Model identity

- Artifact version: Versioned model artifact generated from the Houston daily weather training/experiment workflow
- Source revision: Git branch docs/weather-product-and-dataset-cards in Johnston_CMOR438 repository
- Training-data identity: Houston, Texas Daily Weather Dataset (01/01/2020 through 12/31/2024, Central Time, coordinates 29.7604, -95.3698) sourced via Open-Meteo Historical Weather API and configured through configs/student.toml
- Configuration identity: configs/student.toml validated via csv_adapter and ProjectDataset.validate()
- Course package version: dsm_project kernel (uv environment)

## Intended use

The intended user for these models is students or analysts exploring daily Houston weather and environmental patterns across regression, classification, and unsupervised anomaly workflows. Supported analyses include comparing the included models against reference models and baselines on daily Houston observations. This should not be used for any important decision making, real time forecasting, or high stakes weather emergencies.

## Training and selection

Data splitting is controlled by config.split with preprocessing fit strictly inside training folds inside pipelines so that test data is not leaked. Continuous precipitation values are thresholded into binary classes (0/1) prior to stratified splitting for classification so class counts remain valid. The written models (student_ridge_regression, student_logistic_regression, student_kmeans) are registered in src/dsm_project/algorithms/registry.py and evaluated alongside baselines and reference models, retaining losing candidates for comparison. Selection uses root_mean_squared_error for regression, balanced_accuracy for classification, and cluster profiles plus anomaly scores for unsupervised grouping, with final test metrics reported after setting pipeline choices.

## Evaluation

Evaluation tracks root_mean_squared_error (lower is better) for daily regression, balanced_accuracy (accounting for dry vs wet day imbalance) for binary rain classification, and regime cluster means plus anomaly scores for unsupervised analysis across notebooks 01-04. Sample sizes follow the daily Houston record under config.split, inspecting error distributions, false positives/negatives, class balance, and high anomaly vs. typical weather days.

## Limitations and monitoring

Models rely on daily station data at (29.7604, -95.3698) in Houston and do not generalize automatically to other locations, sub-daily timing, or extreme weather events due to smoothing and historical boundaries. Missing or out of range inputs, shape mismatches, unfitted-state calls, or non-finite outputs are caught by validation and test checks (pytest and ruff). Monitoring relies on evaluation metrics, test runs, and logs, with rollback handled by reverting to the last known-good commit, configuration, or artifact if regressions appear.
