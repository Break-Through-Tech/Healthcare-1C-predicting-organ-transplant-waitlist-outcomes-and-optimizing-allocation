# Presentation dashboard integration

The frontend now presents aggregate research findings through three pages: Home,
Model Performance, and Model Explainability. Existing theme, sidebar, metric-card
styling, callback navigation, Streamlit, and Plotly are reused. No patient form,
synthetic scoring button, or inference endpoint is exposed. `services.py` remains
as historical inference code but is not imported by the dashboard.

## Evidence and experiments

| Section | Source | Interpretation |
| --- | --- | --- |
| Dataset overview | README and processed metadata | 494,862 original; 439,887 modeling records |
| Performance | `models/logistic_regression_baseline_b_metadata.json`, `models/random_forest_baseline_b_metadata.json` | Original uncalibrated Baseline B, same recorded source hashes and 80/20 stratified split, seed 42 |
| Feature influence | Saved output in `notebooks/logistic_regression_feature_importance.ipynb` | LR Baseline B mean absolute SHAP: INIT_AGE 0.257088; FUNC_STATUS_PERCENT_MAPPED 0.248743; ETHCAT_1 0.065620; log-odds units |
| Risk ranking | `outputs/issue_39/results_summary.json` | Separate development-fitted, sigmoid-calibrated RF; 28.89% capture, 2.89x lift |
| Review capacity | `outputs/person_2/summary.json` | Separate inner-fit, isotonic-calibrated RF; 87,978 test records, 2,856 reviewed, 516 events, 14.7% recall |

The last two experiments must not be merged: person_2's own top-decile result is
27.81% capture and 2.78x lift. The review fraction was selected using validation
data and hypothetical FN:FP costs of 10:1. It is not clinical policy.

The three SHAP values are transcribed from existing aggregate notebook output;
tests check the values against the saved output. No new explanations are computed.
No reusable saved RF SHAP chart was found. The frontend does not read notebooks,
processed records, restricted data, patient prediction exports, or pickle files.
It needs only Streamlit, Plotly, pandas, and the documented aggregate JSON files.

## Validation

`python -m unittest discover -s tests -v` checks saved metrics and SHAP provenance,
all three pages, the Home navigation button, each chart metric selection, rendered
ranking/capacity cards, and absence of patient inputs. Navigation is tested with
pickle loading blocked. Missing or malformed aggregate files show a readable
availability error rather than invented results.

Live raw-input inference remains outside this presentation dashboard: the original
upstream fitted imputation, clipping, mapping, and scaling parameters were not
saved as a reusable transformer. No ML artifacts, research notebooks, datasets,
or training pipelines are changed by this frontend simplification.
