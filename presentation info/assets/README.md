# Asset guide and provenance

This directory contains copies of aggregate figures, tables, metadata, and one saved evaluation notebook for presentation support. Files were copied; the source files were not edited.

## Repository outputs: current root set

`repository-current/` contains the root-level aggregate outputs used for this pack's subgroup examples and model-comparison snapshot:

- `master_model_overlaid_curves.png`
- `master_model_comparison_benchmark.csv`
- `subgroup_fairness_error_breakdown.png`
- `subgroup_fairness_audit_results.csv`
- `calibration_curves.png`
- `threshold_comparison.png`
- The two Logistic Regression cutoff figures

## Repository outputs: previous nested set

`repository-previous/` contains corresponding files from `outputs/evaluation_outputs/`. These are a distinct saved revision (the copied source outputs are dated Dec. 4, while the root-level outputs are dated Dec. 5, 2026). Values are close but not identical; preserve the distinction and do not mix the versions in one table or slide without rerunning the analysis.

## Tables and provenance files

- `tables/` contains selected-threshold test results, threshold cross-validation tables, and model-search cross-validation results.
- `provenance/` contains aggregate dataset-analysis and dataset-metadata JSON files.
- The two benchmark/subgroup CSV pairs above are copied from separate source locations and can be compared directly.

## Evaluation snapshot

`attached-snapshots/random_forest_evaluation_snapshot.ipynb` is a copy of the accessible [Random Forest evaluation notebook](../../notebooks/random_forest_evaluation.ipynb). Its saved import-success message only confirms dependency imports in that cell; it is not proof that a complete evaluation run finished. A prior inventory recorded 10 user-supplied aggregate figure snapshots, but no standalone image files or copyable paths for those attachments were available in the active workspace. The available repository figure variants are preserved in the current/previous folders instead.

## Data handling and use

- No raw row-level data or fitted model binaries are included.
- The tables and figures are aggregate outputs; check their notebook provenance before quoting them.
- Some notebooks and artifact documents contain stronger clinical or deployment claims than the evidence supports. Use the cautions in [Fairness, interpretation, and limitations](../03_fairness_and_limitations.md).
- The Logistic B 0.04 cutoff graphic's displayed confusion matrix implies about 61.4% accuracy, not the 62.0% printed in its trade-off graphic. See [Model results](../02_model_results.md).

