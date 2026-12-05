# Random Forest Modeling — Baseline A

**Organization:** Break Through Tech AI Studio / MediMate Foundation  
**Milestone:** October Model Development  
**Authors / Contributors:** Healthcare 1C Team  
**Notebook:** `random_forest_modeling_Baseline_A.ipynb`

---

## Overview

Baseline A trains a Random Forest classifier using 30 processed clinical predictors. It excludes gender, race/ethnicity, and geographic-region columns, while retaining all patient rows.

The notebook validates the processed data, performs a stratified train/test split, selects hyperparameters with randomized cross-validation, evaluates the final model, and saves the fitted estimator and run metadata.

## 1. Input Data

The notebook loads:

- `processed_output/X_processed.csv`
- `processed_output/y_processed.csv`

The dataset contains 439,887 rows and 51 processed numeric predictors before feature exclusion. The target is binary, with approximately 4% adverse outcomes.

Data checks cover target/feature row alignment, unique row indices and feature names, numeric predictor types, binary target values, and missing or infinite feature values.

## 2. Feature Selection

Baseline A excludes 21 demographic and geographic indicator columns:

- Gender.
- Race/ethnicity.
- OPTN region.

The model uses the remaining 30 predictors. Excluding these columns does not, by itself, demonstrate that the model is fair.

## 3. Data Split

The notebook uses a stratified 80/20 split with `random_state=42`:

- 351,909 training rows.
- 87,978 test rows.
- 3,517 adverse cases in the test set.

The test set is held out for final model reporting.

## 4. Random Forest Search

`RandomizedSearchCV` tests eight sampled hyperparameter configurations using three-fold stratified cross-validation, for 24 validation fits. Average precision is used to select configurations because the adverse class is rare.

The search covers:

- `n_estimators`: 100 or 200.
- `max_depth`: 8, 12, 16, or unlimited.
- `min_samples_split`: 2, 10, or 50.
- `min_samples_leaf`: 5, 20, 50, or 100.
- `max_features`: `"sqrt"` or 0.5.
- `class_weight`: `None` or `"balanced_subsample"`.
- `max_samples`: 0.5, 0.75, or the full bootstrap sample.

The best configuration recorded in the completed run is:

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 8 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 5 |
| `max_features` | 0.5 |
| `class_weight` | `None` |
| `max_samples` | `None` |

## 5. Held-Out Results

The completed run reports:

| Metric | Baseline A |
|---|---:|
| Cross-validation average precision | 0.098098 |
| Test average precision | 0.100598 |
| Test ROC-AUC | 0.690995 |
| Test accuracy | 0.960024 |
| Test balanced accuracy | 0.500000 |
| Adverse recall at threshold 0.5 | 0.000000 |
| Test log loss | 0.157826 |

At the default 0.5 threshold, the confusion matrix is `[[84461, 0], [3517, 0]]` (rows are true classes; columns are predicted classes). The model predicts no adverse cases, so the high accuracy reflects the majority negative class rather than successful detection.

## 6. Saved Artifacts

The completed workflow saves:

- `models/random_forest_baseline_a_best.pkl`
- `models/random_forest_baseline_a_cv_results.csv`
- `models/random_forest_baseline_a_metadata.json`

The metadata records the feature order, selected parameters, source-data hashes, split settings, test metrics, and package versions. The saved model is reloaded and its predictions are compared with those from the in-memory estimator.

The notebook's recorded search completed successfully, reported the selected parameters and held-out metrics, and saved the model, CV results, and metadata. Reloaded predictions differed from the in-memory predictions by at most `1.11e-16`; the exact array comparison was false due to this negligible floating-point difference, while the tolerance-based verification passed.

## Summary

The Random Forest Baseline A shows moderate ranking performance but does not detect positive cases at the default threshold:

- Test average precision is approximately 0.101.
- Test ROC-AUC is approximately 0.691.
- Adverse recall at threshold 0.5 is zero.
- The model requires a separately validated decision threshold for any use that depends on class predictions.

## Key Takeaways

- The Random Forest provides a nonlinear clinical-feature baseline using 30 predictors.
- Average precision is more informative than accuracy for this imbalanced outcome.
- Ranking metrics do not guarantee useful predictions at a chosen threshold.
- Excluding demographic features does not establish fairness.
- Threshold selection should use training-only validation predictions, with the test set reserved for final evaluation.

## Limitations

- The randomized search tests eight configurations and uses three CV folds.
- Row-based splitting cannot ensure patient-level separation if records include repeat registrations.
- The upstream preprocessing provenance is not fully established by processed CSVs alone.
- No subgroup fairness metrics or confidence intervals are reported.
- The default threshold misses all adverse cases in the recorded test evaluation.
- This is a research baseline, not a validated clinical or organ-allocation decision system.

