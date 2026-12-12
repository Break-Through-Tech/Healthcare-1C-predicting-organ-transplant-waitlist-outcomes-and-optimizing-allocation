# Probability calibration, ranking, and N-th cutoff

## Decision and scope

Person 1 selected Random Forest Baseline B in `MODEL_SELECTION_AND_JUSTIFICATION.md`. This analysis uses that architecture and its tuned hyperparameters for the 365-day adverse-outcome endpoint. It does not reopen the architecture comparison or combine Cox partial hazards with probabilities: a partial hazard is not a 365-day probability.

The deliverable is a retrospective research ranking for supportive clinical review. It does not establish which candidates benefit most from transplantation, account for donor compatibility, or implement an organ allocation policy. A high predicted adverse-outcome risk is not evidence of transplant benefit. Outcomes count observed adverse events, not lives saved by an intervention.

## Reproduce and use

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/patient_ranking.py
```

Defaults are an **illustrative** false-negative:false-positive cost ratio of 10:1 and no binding capacity ceiling. To change those assumptions, rerun with, for example, `--fn-cost 20 --max-fraction 0.25`. No clinical cost ratio or available organ/review capacity was supplied; the recommendation remains provisional.

For a new, already processed candidate CSV with unique row IDs in its first column:

```powershell
.\.venv\Scripts\python.exe scripts/patient_ranking.py --rank-input candidates.csv --capacity 100
```

This loads the generated `outputs/person_2/ranking_model.pkl` and writes `candidate_priority_list.csv`. Feature names and order follow the saved model metadata. Raw clinical records must first undergo the original preprocessing; do not feed raw ages or other untransformed measurements directly into this scorer. Load pickle files only from trusted sources.

## Separation of fitting, calibration, selection, and evaluation

The original stratified 80/20 split is reconstructed from the saved metadata. The original training partition is subdivided into 211,145 fitting records, 70,382 calibration records, and 70,382 validation records. The original 87,978 test records are reserved for evaluation. Source SHA-256 hashes, row alignment, unique row IDs, and split disjointness are checked; membership is exported in `split_manifest.csv`.

The previously saved forest was fitted on the entire original training partition. Calibrating it on part of that same partition would use in-sample predictions. Instead, we clone its tuned settings and refit on the inner fitting partition. `CalibratedClassifierCV(FrozenEstimator(model))` fits sigmoid and isotonic alternatives on the separate calibration partition. Validation Brier score chooses between raw, sigmoid, and isotonic probabilities. Validation outcomes then select capacity. Both choices are locked before test evaluation.

The generated ranking model is consequently a new research artifact, distinct from Person 1's saved full-training forest. `original_saved_model_test_reference.csv` reports the original forest separately. Tuning had previously used the original training partition, so the inner validation partition is not independent of historical hyperparameter selection. Full-data preprocessing and absent patient-level identifiers also limit claims of unbiased generalization. The original test cohort has already been examined in earlier project analyses; this is not prospective external validation.

## Calibration findings

| Probability method | Validation Brier | Test Brier | Test log loss | Test average precision |
| --- | ---: | ---: | ---: | ---: |
| Raw forest | 0.03742613 | 0.03731523 | 0.157422 | 0.106034 |
| Sigmoid | 0.03760181 | 0.03741675 | 0.158280 | 0.106034 |
| Isotonic | 0.03742602 | 0.03726328 | 0.157643 | 0.100648 |

Isotonic wins the prespecified validation Brier rule, but its validation improvement over raw is only **0.00000012**. This does not demonstrate a meaningful calibration improvement. Its test log loss and average precision are worse than raw; isotonic plateaus introduce tied scores. Sigmoid widens the probability distribution while worsening Brier score. Probability spreading alone is therefore not a suitable objective. The test event prevalence is 3.998%; the constant-prevalence Brier reference is approximately 0.03838, so a small absolute Brier score by itself is not proof of useful calibration.

![Reliability and probability distributions](../outputs/person_2/calibration_curves.png)

The reliability plot uses ten quantile bins; repeated isotonic values can collapse bins. These descriptive bins lack uncertainty intervals and do not certify calibration in individual patient groups. Full numeric results are in `calibration_validation_metrics.csv`, `calibration_test_metrics.csv`, and `reliability_bins.csv`.

## Ranking and cost-based capacity

Records are sorted by decreasing chosen risk score. Ties are resolved lexicographically by source row ID, without using outcomes. This makes exact-N selection reproducible, but tied candidates have no established clinical priority relative to one another. Source IDs identify dataset records and cannot be assumed to identify unique patients. `patient_ranking_test.csv` includes ranks, risk scores, and review flags without outcome labels. `held_out_predictions.csv` stores outcome-linked predictions separately for retrospective auditing.

For every N from zero through the validation cohort size, calculate:

`cost(N) = FN_cost × false_negatives(N) + false_positives(N)`.

Select the smallest N minimizing cost within the requested maximum fraction. Transfer that validation-selected fraction to the test cohort using ceiling rounding, bounded by the capacity ceiling. The N-th score is not a unique probability threshold when scores tie; the exact-N rule controls capacity. Cost assumes identical benefit/cost per record and no donor constraints or treatment effect. It is a scenario model, not an empirically measured clinical utility function.

| FN:FP cost | Validation-selected fraction | Test N | Events captured | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5:1 | 1.479% | 1,302 | 316 | 8.98% | 24.27% |
| 10:1 | 3.245% | 2,856 | 516 | 14.67% | 18.07% |
| 20:1 | 24.742% | 21,768 | 1,942 | 55.22% | 8.92% |
| 50:1 | 73.333% | 64,517 | 3,274 | 93.09% | 5.07% |

The illustrative recommendation is **top 3.245% for review at 10:1**, equivalent to 2,856 test records. It misses 3,001 of 3,517 observed adverse events and produces 2,340 false positives. Its test weighted cost is 32,350 versus 35,170 for reviewing nobody. That modest cost reduction does not justify calling the policy clinically optimal. A different missed-event cost or operational capacity changes the recommendation substantially. These are validation-selected policies evaluated on test, rather than policies optimized on test outcomes.

![Validation cutoff costs and held-out cumulative gains](../outputs/person_2/cutoff_and_lift.png)

## Decile lift

The highest-risk decile contains 8,798 test records and 978 adverse events, capturing **27.81%** of the cohort's 3,517 events. Random selection of the same number would capture about **351.71** events in expectation. The top-decile event rate is **11.12%**, giving **2.78× lift** over the 4.00% population rate. Lift compares concentration of observed events, not the effect of allocating organs. `decile_lift.csv` includes each decile, cumulative captures, and random-selection references.

## Handoff and limits

Person 1 can use the calibration table to finalize the model discussion. Calibration evidence is weak, so the raw forest remains a credible alternative despite the strict validation rule selecting isotonic. The 0.04 screening threshold in Person 1's report is a different policy from a capacity-limited exact-N list; it is not a calibration method.

Before a final operational cutoff is chosen, supply the accepted FN:FP costs, review capacity, and any minimum sensitivity requirement. The existing subgroup error disparities require further review at the chosen N; calibration does not establish fairness. No clinical cutoff, exclusion rule, or organ allocation deployment is approved by this retrospective analysis.

## Artifacts

All generated files are under `outputs/person_2/`: calibration metrics and plots, reliability bins, held-out predictions, split manifest, validation cost curves, cost sensitivity results, decile lift, selected test cutoff, ranked test records, locked policy, summary JSON, and the fitted ranking artifact. The reusable implementation is `scripts/patient_ranking.py`.
