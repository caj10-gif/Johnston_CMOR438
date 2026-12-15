# Product contract

Replace instructional text with project-specific claims before the proposal
milestone.

## Users and decisions

The intended user for this project is for students in need of a weather monitoring toolkit for questions involving weather or sensor patterns. 
Possible investigations include: analysis of weather or environmental regimes, regression and classification experiments, comparison of implementations with documented diagnostics.
This should not be used for any important decision making and does not have to capability to be used for high stakes weather emergencies. 
Uses weather records configured via 'configs/student/toml'
Includes expected tasks: regression, classificatin, neural network, trees, PCA, target, split strategy, and primary/secondary metrics with baseline comparisons. 



## Dataset suite

Weather data set: Houston, Texas Daily Weather Dataset sourced from Open Meteo Historical Weather API. Downloaded as CSV using HTTPS request from the open meteo archive
Unit: Each row of the dataset is one calendar day of weather variables 
Sampling: Time range for the data set is 01/01/2020 through 12/31/2024 in central time at the exact coordinates `29.7604, -95.3698`
Features: weather_code (wmo code), temperature_2m_max (Â°C), temperature_2m_min (Â°C), apparent_temperature_mean (Â°C), precipitation_sum (mm), wind_speed_10m_max (km/h), wind_gusts_10m_max (km/h), shortwave_radiation_sum (MJ/mÂ²)
Target or unsupervised question: predicts continuous daily regression target, binary rain threshold for classification, unsupervised anomaly features
Representativeness Limits: dataset is specific to the given coordinates in Houston, can be used to understand Gulf Coast weather patterns
but should not be generalized to a broader scale than the described boundaries

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | Daily temp prediction from non-leaking weather features| Yes | Creates a model using 
a linear combo with ridge loss, linear gradients across temps, radiation, and wind| 
src/dsm_project/algorithms/student/linear_models/linear_regression.py, notebooks/01-houston-temperature-regression.ipynb |

| Logistic regression | Daily rain and heat exceedance classification (sum to threshold)| Yes | Fits log-odds
as linear function of features, maps through sigmoid function | 
src/dsm_project/algorithms/student/linear_models/logistic_regression.py, 
notebooks/02-houston-rain-alert-classification.ipynb |

| Nearest neighbors | Classification of daily weather using scaled feature distances | Yes | 
Predicts labels for local areas under a specific distance metric| 
src/dsm_project/algorithms/student/linear_models/logistic_regression.py, 
notebooks/02-houston-rain-alert-classification.ipynb |

| Support vector machines and kernels | Not used | No | | |

| Decision trees | Threshold based prediction for daily weather | Yes | 
Minimize error for threshold interactions across weather variables | 
src/dsm_project/algorithms/student/trees/cart.py, 
notebooks/03-houston-weather-ensembles-and-nn.ipynb |

| Ensembles | Modeling for weather forcasting | Yes | Reduce variable with decorrelated trees, 
gradient boosting to reduce bias| src/dsm_project/algorithms/student/ensembles/random_forest.py, 
src/dsm_project/algorithms/student/ensembles/gradient_boosting.py, 
notebooks/03-houston-weather-ensembles-and-nn.ipynb |

| Neural networks | Nonlinear MPL on standardized daily weather variables | Yes | 
Approximate complex interactions across weather variables | src/dsm_project/algorithms/student/neural_networks/mlp.py, 
notebooks/03-houston-weather-ensembles-and-nn.ipynb |

| Clustering | Group days into k-means and isolating outliers | Yes | 
Minimize within cluster variance, group dense regions and isolate noise| 
src/dsm_project/algorithms/student/clustering/kmeans.py, src/dsm_project/algorithms/student/clustering/dbscan.py, 
notebooks/04-houston-weather-regimes-and-anomalies.ipynb|

| Dimensionality reduction | Low dimension projection, variance analysis of weather variables | Yes |
Computes orthogonal principal axes, clarifies collinearity and dominant seasonal axes | 
src/dsm_project/algorithms/student/decomposition/pca.py, 
notebooks/04-houston-weather-regimes-and-anomalies.ipynb |

## Evaluation contract

Development, Final-test roles: 'config.split' manages data splitting, feature scaling and model fitting
uses the training split to avoid leaking. final test metrics are given after setting pipeline choices
Metrics: 
    root_mean_squared_error: ideal output is low
    balanced_accuracy: manages class imbalance for precipitation
    unsupervised: gives cluster level mean feature profiles and anomaly info
Baselines: baselines and reference models are retained alongside estimators for transparent comparisons
Uncertainty/slices: error distribution, class balance, false positive/negative, anomaly vs typical days
Failure thresholds: error flags of 'Nan", shape mismatch, unfitted-state error, and failed structure test


## System interfaces

Data boundary: data goes through configs/student.toml then csv_adapter.py, these set required sections,
feature columns, task definitions, and data path checks
Training command/experiment artifacts: the estimators within src/dsm_project/algorithms/student are 
registered in registry.py and executed with experiment modules, project notebooks, and CLI routines
Prediction API and User interface: gives model functionality through dsm-project CLI, validates
inputs and identifies the active model
Deployment environment, logs, metrics, and alerts: project runs in uv python environment and 
dsm-project kernel. regular use of logs, pytest, ruff, and evaluation metrics checked for 
any errors or failures
Rollback path: would revert to last known commit is necessary

## Responsible-use boundary

Privacy and security: the weather dataset contains no sensitive information 
Fairness/Misuse/Oversight: this project is intended just for learning purposes, it should
not be trusted or used for any high stakes decision making
Uncertainty: this is a prediction model that has some data smoothing, it cannot accurately predict
extreme weather events 
Does not prove: a successful demonstration cannot prove real time forcasting or generalization
outside of the dataset and its boundaries 
