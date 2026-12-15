# Houston Daily Weather Monitoring Toolkit

This repository is an individual final project for Rice University CMOR 438 (Johnston_CMOR438).
It uses daily weather data for Houston, Texas (01/01/2020 through 12/31/2024, in central time, at coordinates (29.7604, -95.3698)) configured via configs/student.toml to explore regression, binary rain classification, reference comparisons, and weather regime clustering with anomaly scoring. This toolkit is for coursework and pattern exploration, not high-stakes decisions or emergency weather warnings.

## Setup and environment

Clone the repository and open the project root folder in VS Code:

powershell
git clone (https://github.com/caj10-gif/Johnston_CMOR438.git)
cd Johnston_CMOR438
uv sync --locked
uv run python scripts/setup_project.py

When opening notebooks in VS Code, select the DSM Project (dsm-project) kernel and run commands from the repository root.
Running tests, linting, and builds

# Running tests, linting, and builds

Run these checks from the repository root to verify code style, unit/contract/notebook tests, and packaging:

uv run ruff check src tests scripts
uv run pytest -q
uv build

# Running notebooks and CLI checks

Project notebooks live under notebooks/ and reference notebooks live under examples/.
When running notebooks, select the dsm-project kernel, restart from top to bottom after edits, and keep repository root path handling intact:

    notebooks/00-data-and-task-contract.ipynb: Data adapter validation, task definitions, and dataset contract checks

    notebooks/01-houston-temperature-regression.ipynb: Daily weather regression using student_ridge_regression alongside baseline models

    notebooks/02-houston-rain-alert-classification.ipynb: Binary rain-alert classification (0/1 thresholded from rainfall) using student_logistic_regression with stratified splitting and balanced_accuracy

    notebooks/03-houston-weather-ensembles-and-nn.ipynb: Ensemble and neural network reference comparisons and evaluation diagnostics

    notebooks/04-houston-weather-regimes-and-anomalies.ipynb: Weather regimes and anomaly scoring with student_kmeans paired with 2D projection diagnostics

CLI and service routines can also be run with "uv run dsm-project ..."

# Package and repository layout

   configs/: Experiment and data-boundary declarations (configs/student.toml)

    data/local/: Local ignored weather data (data/local/houston_weather_daily.csv), "never commit raw data, secrets, or .env files"

    data/fixtures/: Small test fixtures for boundary checks

    src/dsm_project/: Data adapters (csv_adapter.py), estimators under algorithms/student/, algorithms/registry.py, experiments, evaluation, artifacts, service, and monitoring code

    notebooks/: Student case study notebooks (00 through 04)

    tests/: Unit, mathematical, differential, integration, API, and repository contract tests

    docs/: PRODUCT_CONTRACT.md, DATASET_CARD.md, MODEL_CARD.md, OPERATIONS.md, TEAM_OWNERSHIP.md, and decisions/0001-project-scope.md

# Data source, license, and exclusions

Data source: Houston, Texas Daily Weather Dataset (01/01/2020 through 12/31/2024, in central time, at coordinates (29.7604, -95.3698)) downloaded as CSV from the Open-Meteo Historical Weather API and stored locally at data/local/houston_weather_daily.csv. Check Open-Meteo terms/attribution details in docs/DATASET_CARD.md.

Included student algorithms: student_ridge_regression, student_logistic_regression, and student_kmeans in src/dsm_project/algorithms/registry.py.

Excluded algorithms: Template algorithm names such as student_knn and student_cart are not implemented as student estimators in this scope.

# Known limitations

Single-location daily weather data for Houston reflects Gulf Coast daily patterns and does not generalize to other locations, sub-daily timing, or extreme weather events. Daily smoothing and historical boundaries limit real time forecasting and high stakes situational use.
Passing ruff, pytest, and notebook runs demonstrates reproducible software and modeling behavior on the configured dataset but not operational reliability outside project boundaries.


