# Project milestones and notebook guide

This guide maps the notebooks in [`../notebooks/`](../notebooks/) to the monthly milestones in the [project overview](../Challenge-Project-Overview.md). The month and phase describe the notebook's main role in the project; they do not imply that work happened only during that month. Modeling, evaluation, and explanation are iterative.

## September — Data Understanding

### Explore and prepare the data

- [Data exploration and preprocessing](../notebooks/data%20exploration_and_preprocessing.ipynb) — inspect and prepare the waitlist data, define the modeling cohort and target, and review feature processing.

## October — Model Development

### Train baseline classifiers

- [Logistic Regression Baseline A](../notebooks/logistic_regression_modeling_Baseline%20A.ipynb) — train the 30-feature baseline that excludes gender, race/ethnicity, and region variables.
- [Logistic Regression Baseline B](../notebooks/logistic_regression_modeling_Baseline%20B.ipynb) — train the 51-feature logistic-regression baseline.
- [Random Forest Baseline A](../notebooks/random_forest_modeling_Baseline_A.ipynb) — train the 30-feature random-forest baseline.
- [Random Forest Baseline B](../notebooks/random_forest_modeling_Baseline_B.ipynb) — train the 51-feature random-forest baseline.

## November — Evaluation & Presentation

### Evaluate performance and operating thresholds

- [Logistic regression evaluation](../notebooks/logistic_regression_evaluation.ipynb) — evaluate the logistic-regression baselines and compare threshold-based results.
- [Random forest evaluation](../notebooks/random_forest_evaluation.ipynb) — review saved random-forest evaluation outputs and operating-point metrics.
- [Logistic regression calibration and threshold optimization](../notebooks/logistic_regression_calibration_and_threshold_optimization.ipynb) — inspect calibration, threshold selection, and threshold trade-offs.

### Explain model behavior

- [Logistic regression feature importance](../notebooks/logistic_regression_feature_importance.ipynb) — examine coefficient-based and SHAP feature explanations.
- [Random forest explainability](../notebooks/random_forest_explainability.ipynb) — examine permutation/Gini importance and SHAP explanations.

### Compare models and prepare findings

- [Model comparison, fairness, and winning decision](../notebooks/model_comparison_fairness_winning_decision.ipynb) — compare model results, review subgroup metrics, and inspect the exploratory time-to-event analysis for presentation.

## Suggested reading order

1. Start with data exploration and preprocessing to understand the cohort and target.
2. Read the four modeling notebooks to compare feature sets and classifier families.
3. Use the evaluation and threshold notebooks to understand performance beyond accuracy.
4. Review explainability and the integrated comparison/fairness notebook before presenting conclusions.

The project milestone labels come from the [Challenge Project Overview](../Challenge-Project-Overview.md). Results in notebooks may come from different saved runs; check their outputs and metadata before combining metrics in a presentation.
