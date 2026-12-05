# Model results

## Main test-set comparison

The table below uses the saved model metadata as its consistent source for the test ranking metrics. Average precision (AP) is particularly informative here because the positive class is rare; the event prevalence is 3.9981%.

| Model | Features | CV average precision | Test average precision | Test ROC-AUC | Test log loss |
|---|---:|---:|---:|---:|---:|
| Logistic Regression A | 30 | 0.080500 | 0.080930 | 0.677869 | 0.160207 |
| Logistic Regression B | 51 | 0.083172 | 0.085460 | 0.683379 | 0.159642 |
| Random Forest A | 30 | 0.098098 | 0.100598 | 0.690995 | 0.157826 |
| Random Forest B | 51 | 0.100801 | 0.107480 | 0.700067 | 0.157088 |

Random Forest B ranks highest among these saved candidates on test AP and ROC-AUC. Its AP is roughly 2.7 times the 0.040 event prevalence, but absolute precision remains low at practical operating points. This result supports further investigation, not a clinical deployment claim.

The copied [cross-validation result tables](assets/tables/) retain the searched configurations. The [current comparison benchmark](assets/repository-current/master_model_comparison_benchmark.csv) contains rounded aggregate values and additional metrics; it is a separate artifact and should not be silently merged with the metadata table above.

## Why 96% accuracy is misleading

At the default 0.50 threshold, each saved model predicts zero adverse cases on the test set:

| Measure | Result |
|---|---:|
| True negatives | 84,461 |
| False positives | 0 |
| False negatives | 3,517 |
| True positives | 0 |
| Accuracy | 96.0% |
| Adverse-case recall | 0.0% |

The test set contains 84,461 non-adverse cases and only 3,517 adverse cases. Predicting “no adverse case” for everyone therefore gets about 96% accuracy while missing every positive. Use the confusion matrix and positive-class recall alongside accuracy.

## Threshold trade-off examples

Threshold changes demonstrate the practical trade-off; they do not establish an operationally appropriate cutoff.

| Model and threshold | Recall | Precision | TP | FP | FN | TN | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Logistic B, 0.50 | 0.0% | 0.0% | 0 | 0 | 3,517 | 84,461 | Default threshold; no positive predictions. |
| Logistic B, 0.04 | 65.7% | 6.6% | 2,311 | 32,744 | 1,206 | 51,717 | Counts read from the saved cutoff figure. About 14 false positives per true positive. |
| Logistic B, 0.07 | 23.7% | 10.2% | 835 | 7,349 | 2,682 | 77,112 | Selected-threshold test table; a different operating point. |
| Random Forest B, 0.04 | 67.4% | 6.8% | 2,371 | 32,418 | 1,146 | 52,043 | Saved RF evaluation table; separate model and analysis. |

The Logistic B cutoff graphic labels the 0.04 result as 62.0% accuracy. Recomputing accuracy from its displayed confusion-matrix counts gives about **61.4%**. The matrix counts imply 65.7% recall and 6.6% precision. Use the counts or regenerate the graphic before presenting the accuracy label.

The notebooks also report cross-validated/training-locked thresholds of 0.06 for Logistic A, 0.07 for Logistic B, and 0.08 for Random Forest B in separate analyses. A threshold of 0.04 is described as prevalence-aligned in some outputs; that does **not** make the predicted probabilities calibrated. Do not compare thresholds from different procedures as if they were selected in one common experiment.

## Project target comparison

The comparison notebook lists project targets of ROC-AUC at least 0.78 and AP at least 0.65. The saved Random Forest B values are about 0.700 ROC-AUC and 0.107 AP, below those targets. The targets are project benchmarks, not universal clinical standards. The benchmark also reports a Cox C-index of about 0.673 versus a project target of 0.72; treat this as a separate exploratory time-to-event result, not a directly comparable classifier metric.

## Figures

- [Calibration curves](assets/repository-current/calibration_curves.png)
- [Threshold comparison](assets/repository-current/threshold_comparison.png)
- [Logistic B cutoff confusion matrices](assets/repository-current/presentation_cutoff_confusion_matrices_logreg.png)
- [Logistic cutoff trade-off chart](assets/repository-current/presentation_cutoff_tradeoff_chart_logreg.png)
- [Overlaid model curves](assets/repository-current/master_model_overlaid_curves.png)

The calibration and threshold plots have presentation limitations: predicted probabilities appear concentrated at low values, and high-threshold precision spikes may be based on few detected cases. Avoid interpreting them as robust high-risk calibration or a validated capacity policy without supporting counts and a dedicated validation set.

