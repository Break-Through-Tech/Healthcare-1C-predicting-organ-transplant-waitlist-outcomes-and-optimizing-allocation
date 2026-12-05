# Project and data

## What the project is trying to do

The project explores whether information available for people on an organ-transplant waitlist can help rank candidates by risk of a defined adverse outcome within 365 days. The evaluated classifiers are research baselines. The reviewed evidence does not show that they make allocation decisions or improve clinical outcomes.

For endpoint details and the intended project scope, see the [project overview](../Challenge-Project-Overview.md) and [data dictionary](../data/data_dictionary.md).

## Cohort at a glance

| Quantity | Value | How to interpret it |
|---|---:|---|
| Source rows reported by a saved preprocessing run | 494,862 | Saved notebook output; the raw extract was not inspected for this pack. |
| Processed modeling cohort | 439,887 | Cohort used in the model notebooks. |
| Processed features | 51 | Numeric feature set reported by the saved analysis. |
| 365-day adverse cases | 17,587 (3.9981%) | Positive class in the modeling target. |
| Held-out test records | 87,978 | Stratified 20% test split. |
| Adverse cases in the test split | 3,517 | Approximately 4.0% of the test cohort. |

The source-row and processed-cohort counts differ by 54,975. The reviewed artifacts do not provide a complete row-by-row accounting of that difference, so it should not be attributed to a specific filter without further verification.

The all-follow-up `event_adverse` count in the data dictionary is a different quantity from the modeling target's 365-day positive count. Keep those definitions separate in slides.

## Feature-set comparison

| Baseline | Features | Purpose |
|---|---:|---|
| A | 30 | Excludes gender, race/ethnicity, and region variables; used as a clinical-feature comparison. |
| B | 51 | Includes the full processed feature set, including demographic variables. |

This comparison is useful for discussing the effect of feature inclusion in these experiments. It does not show that demographic features are appropriate for deployment or that excluding them alone ensures fairness.

## Challenges and documented responses

| Project stage | Challenge visible in the evidence | What the project did | What still needs attention |
|---|---|---|---|
| Data access and preparation | The project depends on a restricted source extract and a processed modeling cohort. The preprocessing notebook looks for `data/kidney_waitlist_analytic.csv.gz`, while the [data README](../data/README.md) directs restricted data to `data/restricted/`. | A preprocessing workflow and saved cohort summaries are present. | Align the documented and implemented local paths; explain the 54,975-row difference from source to modeling cohort. No raw rows were examined or copied for this pack. |
| Data quality | A saved feature audit reports 832 duplicate feature vectors. | The logistic modeling notebooks report these duplicates as retained. | Confirm whether these are repeated people or coincidentally identical feature vectors, and ensure the split strategy prevents the same person crossing train and test if repeated records exist. |
| Rare outcomes | Only about 4% of the cohort is positive, so accuracy can look high while missing all positive cases. | The evaluation reports average precision, ROC-AUC, recall, and threshold-based confusion matrices in addition to accuracy. | Keep positive-class recall and false-alarm workload visible; do not present accuracy alone. |
| Model comparison | A simpler linear model may miss nonlinear relationships, while a more complex model is harder to interpret. | Logistic regression and random-forest baselines were compared with 30- and 51-feature sets. | Treat the best result as best among these saved candidates, not as a clinically validated winner. |
| Fairness and interpretation | Aggregate performance can hide differences across groups, and feature attribution is easy to over-interpret. | The notebooks include subgroup audits and coefficient/SHAP/permutation-importance analyses. | Investigate group gaps, data quality, uncertainty, and clinical meaning; feature associations do not establish cause or fairness. |

## Reproducibility notes

- The model notebooks use a stratified 80/20 split with `random_state=42`.
- Logistic-regression searches report 200 configurations and 5-fold cross-validation; random-forest searches report 8 sampled configurations and 3-fold cross-validation.
- The model evaluation snapshot contains saved outputs from a run; its successful imports do not by themselves prove that every evaluation cell completed.
- The repository's local setup instructions are in [README_LOCAL_SETUP.md](../README_LOCAL_SETUP.md). Follow the repository's data-access rules rather than copying restricted source data into this presentation folder.

