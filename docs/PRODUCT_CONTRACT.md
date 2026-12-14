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

For each dataset, record its source, license, observational unit, sampling
process, time boundary, feature availability, target or unsupervised question,
and known representativeness limits.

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

Define development and final-test roles, metrics, uncertainty evidence,
baselines, selection rules, subgroup or condition slices, and failure thresholds
before inspecting final-test results.

## System interfaces

Define the data boundary, training command, experiment artifact, prediction
API, user interface, deployment environment, logs, metrics, alerts, and
rollback path.

## Responsible-use boundary

Describe privacy, security, fairness, misuse, uncertainty, and human-oversight
requirements. State what a successful technical demonstration does not prove.
