# Milestone 3 model explainability

The project selected Random Forest Baseline B to score the risk of death or removal for being too sick within 365 days of kidney waitlist listing. The ranking uses Person 2’s refitted forest followed by isotonic calibration. The published research scenario uses a 10:1 missed-event-to-false-alert cost ratio and selects 2,856 of 87,978 held-out records for review. This retrospective analysis supports discussion of a review queue. Clinical allocation would require separate validation, including a review of the split’s subgroup error differences and the tie rule.

| Slide | Figure | Reading guide |
| --- | --- | --- |
| Logistic Regression | [Coefficients](logistic_coefficients.png) | Positive coefficients increase modeled log odds. Negative coefficients decrease them. Each coefficient is per training standard deviation of the encoded feature, holding other features fixed. |
| Ranking Random Forest | [Feature importance](forest_feature_importance.png) | Bars show each feature’s share of split impurity reduction. Continuous variables have more potential split points, and correlated inputs can share credit. |
| Direction of model contributions | [SHAP beeswarm](forest_shap_beeswarm.png) | Each point represents a held-out record. Position shows the direction and size of its contribution to the raw forest probability. Color shows the feature value from low to high. |
| The review boundary | [Case A](case_a_waterfall.png) and [Case B](case_b_waterfall.png) | Start at the forest baseline and add the contributions to reach the raw score. The calibrated score shown above each chart is what the ranking uses. |
| Classifier comparison | [ROC and precision–recall](held_out_model_comparison.png) | Compares the original tuned Baseline B classifiers on the same held-out records. The precision–recall reference is the event prevalence. |
| Reliability | [Calibration](held_out_calibration.png) | Shows Person 2’s held-out reliability bins for raw, sigmoid, and isotonic scores. |
| Review capacity | [Cost and cumulative gains](review_capacity_and_gains.png) | Shows the validation cost used to select capacity and the capture of adverse outcomes on the test set. |

## Reproduce

From the repository root, install `requirements.txt` in a virtual environment and run `python scripts/issue44_explainability.py`. It reads the committed model artifacts, processed features, and Person 2 outputs. It writes eight 300 dpi PNGs to this directory and prints the numerical takeaways. TreeSHAP uses the tree-path-dependent training background and a reproducible sample of 384 held-out records for the beeswarm. The script verifies the ranked order and source hashes, reproduces the saved raw and calibrated scores for explained records, and checks that the attributions add to the forest’s class-1 probability. The waterfall exports omit record IDs and individual feature values.

See [model selection](../../evaluations/MODEL_SELECTION_AND_JUSTIFICATION.md) and [calibration and ranking](../../evaluations/PERSON_2_CALIBRATION_RANKING_AND_CUTOFF.md) for upstream methods and metrics.

## What drove the scores?

Age at listing and functional status had the largest absolute coefficients in the logistic model and the largest average SHAP contributions in the ranking forest sample. Lower functional status scores often raised the forest’s estimated risk. Higher age values generally pushed the model score down in this held-out sample, consistent with the fitted logistic coefficient. The dataset and feature coding shape this association, and it should not be read as a clinical claim that older age protects candidates. BMI and years on dialysis also accounted for substantial forest split importance. The signs and sizes of individual contributions vary with the profile and the rest of the model inputs.

Race/ethnicity and region indicators also contributed to some scores. The indicator numbers correspond to the source categories in the [data dictionary](../../data/data_dictionary.md). These attributions describe the fitted model’s use of recorded categories. They cannot establish a biological mechanism, a causal effect, or fairness.

## Cases at the cutoff

| Case | Rank | Raw forest probability | Calibrated score | Selected for review |
| --- | ---: | ---: | ---: | --- |
| A | 2,856 | 8.97% | 10.80% | Yes |
| B | 2,857 | 9.99% | 10.80% | No |

Both cases land on the same isotonic calibration plateau. The 1,510 records with this exact calibrated score span ranks 2,476–3,985. The pipeline fills the review list in lexicographic source-row-ID order within the tie group. That rule put Case A at the final review slot even though Case B had a higher raw forest score. The waterfall plots explain the raw predictions, including how each record differs from the forest’s reference prediction. The review decision comes from the calibrated ranking and its tie-break.

Relative to the forest’s baseline score of 3.99%, age at listing was the largest upward contribution in both cases (+2.42 percentage points for A and +2.20 points for B). The recorded race/ethnicity indicator also pushed both raw scores upward. Region and dialysis-at-listing status were among the strongest upward contributions for Case A. Dialysis duration moved the score upward for Case B and slightly downward for Case A, showing how the same feature can contribute differently across records. The contributions describe each model prediction relative to its reference score.

## Presentation script

**Model comparison.** “We compared the two Baseline B classifiers on the same held-out records. The Random Forest had higher ROC-AUC and average precision. Adverse events occurred in roughly 4% of records, so the precision–recall curve helps show the challenge of finding those events when false alerts also matter.”

**What moved the scores.** “Age and functional status stand out in both models. Lower functional status often moved the Random Forest score up. Dialysis history and BMI also show up in the explanations. These charts describe how the model used the information recorded at listing. Contributions from region and race or ethnicity make the subgroup findings especially important when we interpret the ranking.”

**Calibration.** “The reliability chart compares predicted risk with the actual event rate in groups of held-out records. Isotonic edged out the raw forest on the validation Brier score by a very small margin. It also produced ties in the review ranking, which matters when capacity is fixed.”

**Cutoff and ranking.** “For this research scenario we weighted a missed adverse event ten times as heavily as a false alert. That gave us room for 2,856 reviews in the held-out cohort. The list captured 516 of 3,517 observed adverse events, about 15%. The top full decile captured 978 events, or 2.78 times what we’d expect from choosing the same number of records at random.”

**Boundary cases.** “These two records sit on either side of the last review slot. The forest gives Case B a slightly higher raw score, but calibration maps both records to 10.80%. The row-order tie-break decides which one fits in the queue. Treat these two records as tied on the score we actually use to rank.”
