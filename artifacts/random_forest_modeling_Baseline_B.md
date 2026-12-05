# Random Forest Modeling — Baseline B

**Organization:** Break Through Tech AI Studio / MediMate Foundation  
**Milestone:** December Model Development  
**Notebook:** `random_forest_modeling_Baseline_B.ipynb`

---

## Overview

Baseline B trains a Random Forest classifier using all 51 processed predictors, including gender, race/ethnicity, and geographic-region indicators. It compares randomized hyperparameter configurations using stratified cross-validation, evaluates the selected configuration on a held-out test set, and saves the fitted model and run metadata.

## 1. Input Data

The notebook loads:

- `processed_output/X_processed.csv`
- `processed_output/y_processed.csv`
- `processed_output/dataset_metadata.json`

The saved run metadata records 439,887 rows, 51 predictors, and a binary target with approximately 4% adverse outcomes. The notebook checks row alignment, unique row and feature names, numeric predictor types, complete binary labels, and finite feature values.

Baseline B retains all processed predictors; no demographic columns are excluded.

## 2. Data Split

The data is divided into training and test partitions using:

- 80% training and 20% test.
- Stratification by target.
- `random_state=42`.

The saved metadata records 351,909 training rows and 87,978 test rows, including 3,517 adverse cases in the test set. The test set is used for final evaluation after hyperparameter selection.

## 3. Random Forest Search

`RandomizedSearchCV` evaluates eight randomly sampled configurations using three-fold stratified cross-validation, for 24 validation fits. Average precision is the selection metric because the adverse class is rare.

The search explores:

- `n_estimators`: 100 or 200.
- `max_depth`: 8, 12, 16, or unlimited.
- `min_samples_split`: 2, 10, or 50.
- `min_samples_leaf`: 5, 20, 50, or 100.
- `max_features`: `"sqrt"` or 0.5.
- `class_weight`: `None` or `"balanced_subsample"`.
- `max_samples`: 0.5, 0.75, or the full bootstrap sample.

The winning configuration recorded in the saved metadata is:

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | `None` |
| `min_samples_split` | 50 |
| `min_samples_leaf` | 20 |
| `max_features` | `"sqrt"` |
| `class_weight` | `None` |
| `max_samples` | 0.75 |

The search uses `refit=False`; after selecting parameters, the notebook separately fits the final model on the full training split.

## 4. Held-Out Results

The existing saved metadata reports these results:

| Metric | Baseline B |
|---|---:|
| Cross-validation average precision | 0.100801 |
| Test average precision | 0.107480 |
| Test ROC-AUC | 0.700067 |
| Test accuracy | 0.960024 |
| Test balanced accuracy | 0.500000 |
| Adverse recall at threshold 0.5 | 0.000000 |
| Test log loss | 0.157088 |

At the default 0.5 threshold, the saved confusion matrix reports 84,461 true negatives, 3,517 false negatives, and zero predicted adverse cases. Thus, the 96% accuracy is driven by the majority negative class and does not indicate useful adverse-event detection at that threshold.

## 5. Saved Artifacts

The existing model directory contains:

- `models/random_forest_baseline_b_best.pkl`
- `models/random_forest_baseline_b_metadata.json`
- `models/random_forest_baseline_b_cv_results.csv`

The metadata records the selected parameters, source-data SHA-256 hashes, feature order, test metrics, split settings, and Python and package versions. Its recorded hashes match the current processed feature, target, and dataset-metadata files.

The attached latest notebook execution output shows a `KeyboardInterrupt` during `search.fit`. The metrics documented above come from the already-saved model metadata and CV results, not from that interrupted execution. Rerun the cell to independently reproduce the saved results before relying on them as a newly completed run.

## Summary

The saved Random Forest Baseline B shows stronger ranking metrics than the logistic-regression Baseline B, but it does not solve the default-threshold detection problem:

- Test average precision is 0.107480.
- Test ROC-AUC is 0.700067.
- At threshold 0.5, adverse recall remains zero.
- Overall accuracy remains misleading under the approximately 4% adverse prevalence.

## Key Takeaways

- The Random Forest improves ranking performance over the logistic-regression Baseline B in the recorded results.
- Ranking quality and threshold-based classification are different: stronger average precision does not guarantee positive predictions at 0.5.
- Threshold selection should use training-only validation predictions; the held-out test set should be reserved for final evaluation.
- Demographic inclusion does not establish fairness; subgroup evaluation is still needed.

## Limitations

- The search evaluates only eight sampled configurations and three CV folds.
- The available row-based split does not establish separation by patient if multiple registrations belong to one person.
- The processed data's upstream preprocessing provenance is not fully established by the saved hashes.
- No subgroup fairness results or confidence intervals are recorded here.
- The default threshold misses all adverse cases in the saved test evaluation.
- This model is a research baseline, not a validated clinical or organ-allocation decision system.

