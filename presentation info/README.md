# Presentation information pack

This folder gathers presentation-ready findings from the repository's notebooks, aggregate outputs, and project documentation. It is intended for a mixed technical and nontechnical audience.

## Start here

1. [Project and data](01_project_and_data.md) — the prediction task, cohort, feature sets, and data-preparation challenges.
2. [Model results](02_model_results.md) — comparable ranking metrics and what happens at different decision thresholds.
3. [Fairness and limitations](03_fairness_and_limitations.md) — subgroup results, interpretation cautions, and what remains unvalidated.
4. [Presentation guide](04_presentation_guide.md) — a suggested narrative, slide sequence, and careful wording.
5. [Assets and provenance](assets/README.md) — copied figures and tables, source locations, and version cautions.

## Main takeaway

Among the saved candidate runs, Random Forest Baseline B has the strongest ranking metrics. Its test average precision is about 0.107 against an event prevalence of about 0.040. That is a useful ranking signal, not evidence that the model is ready to guide clinical decisions. At the default 0.50 threshold, every saved model predicts no adverse cases; lowering the threshold finds more cases but creates many false alarms. Subgroup results also show meaningful performance differences.

## Important boundaries

- The target is a 365-day adverse waitlist outcome as defined in the project materials; this pack does not establish that the model improves allocation, outcomes, or lives saved.
- The project benchmark targets are project goals, not proof of clinical acceptability.
- The evaluation uses a stratified random train/test split. External, prospective, and temporal validation are not established in the reviewed materials.
- No row-level source data or fitted model binaries were copied into this folder.
- Different output revisions exist. Do not combine values from `assets/repository-current/` and `assets/repository-previous/` as if they were one run.

## Source material

The summary draws on the [project overview](../Challenge-Project-Overview.md), [data README](../data/README.md), [data dictionary](../data/data_dictionary.md), saved model metadata in [models/](../models/), and the [preprocessing](../notebooks/data%20exploration_and_preprocessing.ipynb), [modeling](../notebooks/logistic_regression_modeling_Baseline%20A.ipynb), [evaluation](../notebooks/random_forest_evaluation.ipynb), [explainability](../notebooks/random_forest_explainability.ipynb), and [comparison/fairness](../notebooks/model_comparison_fairness_winning_decision.ipynb) notebooks. The [model-selection artifact](../artifacts/model_selection_and_justification.md) and [calibration/cutoff artifact](../artifacts/calibration_ranking_and%20_cutoff.md) were also reviewed; their stronger clinical claims are not treated as established evidence here.

