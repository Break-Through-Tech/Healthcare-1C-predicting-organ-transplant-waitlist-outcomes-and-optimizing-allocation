# Kidney Waitlist Risk Prediction for MediMate Foundation

**Healthcare 1C | Break Through Tech AI Studio | Fall 2026**

Predicting adverse kidney transplant waitlist outcomes and exploring explainable, equitable allocation support with MediMate Foundation. Host context and challenge goals are described in the [project brief](Challenge-Project-Overview.md).

## Team members

Complete and confirm this table before final submission. Add one row for every team member; placeholders indicate information that has not been verified.

| Name              | GitHub                                   | Project contributions                                                                                                     |
| ----------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Niket Sheth       | [@nsheth49](https://github.com/nsheth49) | Data preprocessing, automated hyperparameter tuning for Logistic Regression model, and Random Forest model explainibility |
| Adetola Adediran  | [@](https://github.com/)                 | Add here                                                                                                                      |
| Danielle Nyame    | [@dnyame1](https://github.com/dnyame1)   | Logistic regression calibration, threshold evaluation, and decile-lift analysis documented in the existing README         |
| Mosopefoluwa John | [@](https://github.com/)                 | Model comparison and selection report, as credited in `evaluations/MODEL_SELECTION_AND_JUSTIFICATION.md`.                 |
| Azhan Talukder    | [@a-z-h-a-n](https://github.com/a-z-h-a-n)                 | Data preprocessing, Feature Selection, and SHAP analysis on Logistic regression                                           |

## Project highlights

- Built logistic regression and Random Forest baselines using 439,887 processed records and two predictor sets: 30 features in Baseline A and 51 in Baseline B.
- Random Forest Baseline B achieved held-out ROC AUC of **0.7001** and average precision of **0.1075**, compared with **0.6834** and **0.0855** for Logistic Regression Baseline B.
- Demonstrated that approximately 96% accuracy can conceal **zero adverse-outcome recall** at the default 0.50 threshold.
- A separate calibrated Random Forest experiment captured **28.89% of observed adverse events in the highest-risk decile**, a **2.89x lift** over overall prevalence.
- Created a Streamlit presentation dashboard covering aggregate model performance, explainability, and risk-ranking findings.

## Project overview and business relevance

Kidney transplant candidates face uncertain wait times and the possibility of death or removal because they become too sick for transplantation. MediMate Foundation's challenge asks who is at risk, how long candidates may wait, and whether predictions can be explained and evaluated across demographic and geographic groups.

The implemented classification workflow estimates the processed `adverse_365` target and compares interpretable linear models with nonlinear ensembles. Calibration, threshold analysis, SHAP explanations, subgroup evaluation, and survival-analysis work extend the investigation. Optimizing actual organ allocation remains a broader project goal rather than a demonstrated operational outcome.

For MediMate, these analyses could inform transparent patient navigation, research priorities, and discussions about supportive-care review capacity. The dashboard communicates research results; the project has not established improved patient outcomes or validated an allocation policy.

## Repository organization and code highlights

```text
app/                Streamlit dashboard and aggregate-result readers
data/               Data-access guidance, dictionary, and dataset locations
docs/               Project documentation and EDA images used here
evaluations/        Evaluation notebooks, comparison reports, and figures
models/             Model artifacts, metadata, CV results, and dependencies
notebooks/          EDA, preprocessing, training, calibration, and explanations
outputs/            Saved calibration, threshold, lift, and ranking results
processed_output/   Processed feature matrix, labels, and dataset metadata
scripts/            Reproducible evaluation and research-ranking scripts
tests/              Dashboard checks
requirements.txt    Full project dependency entry point
```

| File or function                                                                                                                                                        | Purpose                                                                                                                    |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| [Healthcare1C.ipynb](notebooks/Healthcare1C.ipynb)                                                                                                                      | EDA, date validation, listing-time feature engineering, missingness handling, encoding, and transformations.               |
| [Logistic Regression Baseline A](notebooks/logistic_regression_training_Baseline%20A.ipynb) and [Baseline B](notebooks/logistic_regression_training_Baseline%20B.ipynb) | Validate processed inputs, search regularization settings, and save fitted pipelines and evaluation metadata.              |
| [Random Forest Baseline A](notebooks/random_forest_training_Baseline_A.ipynb) and [Baseline B](notebooks/random_forest_training_Baseline_B.ipynb)                       | Train and compare nonlinear ensemble baselines.                                                                            |
| [model_calibration_threshold_analysis.ipynb](notebooks/model_calibration_threshold_analysis.ipynb)                                                                      | Logistic regression probability evaluation, threshold sweeps, and decile lift.                                             |
| [logistic_regression_feature_importance.ipynb](notebooks/logistic_regression_feature_importance.ipynb)                                                                  | Explain model behavior using feature importance and SHAP.                                                                  |
| [issue39_random_forest_evaluation.py](scripts/issue39_random_forest_evaluation.py)                                                                                      | Refit recorded RF hyperparameters, evaluate calibration, select validation-based thresholds, and export aggregate results. |
| [patient_ranking.py](scripts/patient_ranking.py)                                                                                                                        | Research ranking and capacity analysis; `rank_records()` sorts by risk with a deterministic record-ID tie break.           |
| [streamlit_app.py](app/streamlit_app.py) and [research.py](app/research.py)                                                                                             | Present saved aggregate findings; `performance()`, `ranking()`, and `review()` load their corresponding summaries.         |

## Data exploration

### Sources, size, and structure

| Dataset/stage                                    | Size                              | Structure and use                                                                                                                                                                  |
| ------------------------------------------------ | --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Restricted OPTN kidney waitlist analytic extract | 494,862 records; 38 columns       | Listing-level structured records, with 33 source fields and five derived outcome/follow-up fields. Listing dates span January 2015–June 2026, with follow-up through July 3, 2026. |
| Processed classification dataset                 | 439,887 rows; 51 numeric features | `X_processed.csv`, `y_processed.csv`, and `dataset_metadata.json`; 17,587 positives (approximately 4%) for `adverse_365`.                                                          |
| Brazilian fallback dataset                       | 48,153 rows; 53 columns           | Separate population covering 2000–2017; use only when primary-data access is unavailable. Requires `cp1252` encoding and different endpoint mappings.                              |

Sources: [data guide](data/README.md), [data dictionary](data/data_dictionary.md), and [processed-data analysis](models/processed_dataset_analysis.json). The project identifies OPTN national transplant data as the primary source. The restricted extract was supplied through the AI Studio data-access channel. The fallback's original source and reuse license remain undocumented in the repository.

The raw extract's adverse endpoint occurs in 69,743 records (14.1%), while the processed `adverse_365` endpoint has approximately 4% prevalence. These represent different endpoint/cohort stages. The notebook removes 59 invalid-date rows, then retains known outcomes with valid follow-up and either an adverse event within 365 days, at least one year of observation, or an early transplant. This yields 439,887 eligible rows. The target marks death or removal as too sick within 365 days; early transplantation is a negative competing outcome.

### Preprocessing, cleaning, and assumptions

- **Dates:** The preprocessing notebook excludes 59 records with end dates before listing dates. It retains 790 internally consistent same-day outcomes; survival methods may require additional duration handling.
- **Features available at listing:** Dialysis status and duration are derived relative to the initial listing date. Identifiers and outcome-derived fields must be excluded from predictors to reduce leakage.
- **Missing values:** The notebook documents median imputation for cleaned cPRA and functional status, plus BMI and cPRA missingness indicators. In its modeling subset, cPRA missingness is 23.21% for females and 24.96% for males, with regional variation from 18.11% to 27.29%.
- **Encoding and transformations:** Categorical features are one-hot encoded. The notebook documents IQR-based outlier capping, functional-status mapping/binning, a reflected log transformation for age, and `log1p` for dialysis duration.
- **Scaling:** Logistic regression saves a pipeline with `StandardScaler` fitted inside training cross-validation folds. Feed processed columns directly into that pipeline without an additional external scaler.
- **Provenance:** Earlier preprocessing fit boundaries and reusable raw-to-feature transformations are incompletely documented. The processed analysis reports no missing or infinite feature values and 832 duplicate feature rows; identical feature rows alone do not establish duplicate patients.

### Annotated EDA visualizations

These figures are exported from the saved output of [Healthcare1C.ipynb](notebooks/Healthcare1C.ipynb), without rerunning restricted records.

![Counts of observed outcome categories in the preprocessing notebook](docs/images/eda_outcome_distribution.png)

**Figure 1 — Outcome imbalance.** The uneven category counts show why overall accuracy alone is insufficient. This plot shows the notebook's observed outcome categories, rather than the processed binary 365-day target. Evaluation therefore emphasizes average precision, recall, and calibration alongside ROC AUC.

![Distribution of log-transformed dialysis duration at listing](docs/images/eda_dialysis_duration.png)

**Figure 2 — Dialysis duration transformation.** This histogram shows `log1p(dialysis_years_at_listing)`. The notebook reports original skewness of approximately 1.21; the transformation compresses long durations while retaining zero-duration values. The horizontal scale is transformed duration, not years. Feature engineering must use information available at listing.

## Model development

### Methods and tool choices

**Logistic regression** provides a regularized linear benchmark with interpretable coefficients. **Random Forest** can capture nonlinear relationships and interactions that a linear decision function may miss. Baseline A excludes demographic predictors; Baseline B includes all processed features. This comparison probes predictive differences, but demographic exclusion does not establish fairness.

The workflow uses pandas and NumPy for tabular processing, scikit-learn for training and metrics, Matplotlib/Seaborn for research plots, SHAP for explanations, and Streamlit/Plotly for presentation. Survival-analysis work appears in the comparison notebook/report; its endpoint, censoring, and competing-event implementation require confirmation before presenting it as a validated deliverable.

### Training and evaluation pipeline

1. Load processed features and labels; validate numeric values, row alignment, feature order, and source metadata.
2. Create a stratified 80/20 split with random seed 42: **351,909 training rows** and **87,978 test rows**, including **3,517 test positives**.
3. Train A/B variants. Logistic regression searches 200 candidates with five-fold training CV; Random Forest searches eight candidates with three-fold CV. Both select by average precision.
4. Refit selected settings on training data and save model artifacts, feature contracts, CV results, and test metrics.
5. Evaluate ranking, class-specific errors, calibration, and operating thresholds. Issue #20 uses logistic regression out-of-fold training probabilities; Issue #39 uses a separate development/validation refit and three-fold sigmoid calibration.
6. Inspect feature explanations and subgroup errors, keeping results tied to their exact model fit and split.

## Results and key findings

### Original saved classifier comparison

| Model                 | Features | Test ROC AUC | Test average precision | Adverse recall at 0.50 |
| --------------------- | -------: | -----------: | ---------------------: | ---------------------: |
| Logistic Regression A |       30 |       0.6779 |                 0.0809 |                     0% |
| Logistic Regression B |       51 |       0.6834 |                 0.0855 |                     0% |
| Random Forest B       |       51 |       0.7001 |                 0.1075 |                     0% |

Source: saved metadata in [models/](models/), including [RF B](models/random_forest_baseline_b_metadata.json) and [LR B](models/logistic_regression_baseline_b_metadata.json). Average precision is the reported precision-recall summary; it is not necessarily numerically identical to trapezoidal PR AUC.

Random Forest B improves average precision by approximately **25.8% relative to LR B**, but discrimination remains below the challenge goals of ROC AUC ≥0.78 and PR AUC ≥0.65. At 0.50, all three models predict no positives and miss all 3,517 test adverse outcomes. Approximately 96% accuracy reflects class imbalance.

### Separate Random Forest calibration and cutoff experiment

| Measure                                                          |    Issue #39 result |
| ---------------------------------------------------------------- | ------------------: |
| Highest-risk decile event capture                                |              28.89% |
| Highest-risk decile lift                                         |               2.89x |
| Validation-selected cutoff under hypothetical FN:FP cost of 10:1 |               0.065 |
| Test recall at that cutoff                                       |              22.52% |
| Test precision at that cutoff                                    |              12.75% |
| Test true positives / false negatives / false positives          | 792 / 2,725 / 5,419 |
| Raw / sigmoid-calibrated test Brier score                        | 0.037272 / 0.037381 |

Source: [Issue #39 results and limitations](outputs/issue_39/README.md). This is a development-fitted model, distinct from the original saved classifier. Sigmoid calibration slightly worsened held-out Brier score and log loss; it did not demonstrate improved probability quality. The cost ratio is hypothetical and the cutoff is exploratory.

![Held-out Random Forest risk-decile lift](outputs/issue_39/decile_lift.png)

**Figure 3 — Ranking usefulness.** The highest-risk tenth contains 28.89% of observed events. Enrichment supports further research into review prioritization; it does not show that an intervention prevents those events.

The [comparison and fairness report](evaluations/MODEL_SELECTION_AND_JUSTIFICATION.md) additionally reports Cox PH C-index 0.6731 and subgroup results. Its rounded classifier values and fit provenance differ from some saved metadata. Results above retain their separate experiment provenance. The Cox notebook treats non-adverse outcomes as censored; it does not fit a dedicated competing-risk estimator. Confidence intervals are not reported.

## Setup and installation

### 1. Clone and create an environment

Run these commands in a terminal. Python 3.11 is a starting point based on the RF metadata; artifact Python and package versions differ across experiments. Use the documented requirements for each workflow; a single clean training environment has not been verified.

```powershell
git clone https://github.com/Break-Through-Tech/Healthcare-1C-predicting-organ-transplant-waitlist-outcomes-and-optimizing-allocation.git
cd Healthcare-1C-predicting-organ-transplant-waitlist-outcomes-and-optimizing-allocation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

On macOS/Linux, activate with `source .venv/bin/activate` instead. A short checkout path can help avoid Windows path-length problems.

### 2. Explore the aggregate dashboard

```powershell
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. Visit **Home**, **Model Performance**, and **Model Explainability**. The dashboard reads aggregate summaries in `models/`, `outputs/issue_39/`, and `outputs/person_2/`; it does not require restricted records or live model inference. Keep these result files in their repository locations. See [integration notes](app/INTEGRATION.md).

### 3. Install notebook dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -m jupyter lab
```

The root requirements include modeling, notebook, SHAP, survival, and dashboard packages. Recorded pins differ from some artifact versions; a clean installation and full rerun have **not** been verified for this document. If resolution fails, retain the error and reconcile the dependency files with the relevant model metadata. The upstream preprocessing notebook also uses Colab-specific functionality and `imbalanced-learn`; For local use, install `imbalanced-learn`, omit Google Drive mounting, and replace `/content/drive/` paths with local data and export paths..

### 4. Prepare authorized data

Follow [data/README.md](data/README.md) to obtain the restricted extract and manifest through the team's approved channel. Place them in `data/restricted/`. Do not commit or redistribute restricted records.

For existing classifier notebooks, obtain or regenerate the approved processed files:

```text
processed_output/
    X_processed.csv
    y_processed.csv
    dataset_metadata.json
```

Preserve row alignment and feature order. Run preprocessing cells in order with local paths. The final cell exports indexed feature and target CSVs compressed with gzip and a metadata JSON. Decompress the CSVs into the filenames above before training; use a fresh export directory because existing feature files cause the export cell to skip saving. Without authorized data, readers can inspect saved aggregate figures and use the dashboard.

### 5. Run training and analysis

In JupyterLab, select the environment created above. Run each chosen notebook from top to bottom:

1. `notebooks/Healthcare1C.ipynb` for EDA/preprocessing after adapting its data paths and Colab-specific cells.
2. The logistic regression and Random Forest A/B training notebooks listed in the code table.
3. `notebooks/model_calibration_threshold_analysis.ipynb` for logistic regression threshold and calibration analysis.
4. Feature-importance/explainability notebooks, then evaluation notebooks as needed.

Training writes artifacts and metadata to `models/`. For the separate RF calibration experiment, run from the repository root:

```powershell
python scripts/issue39_random_forest_evaluation.py --repo-root . --fn-cost 10 --fp-cost 1 --calibration sigmoid
```

This command refits the model and writes results to `outputs/issue_39/`; it can replace existing experiment outputs. Review feature/source hashes before comparing reruns. Only load model pickle files from trusted sources, using compatible environments.

### 6. Check the dashboard

```powershell
python -m unittest discover -s tests -v
```

These checks cover dashboard behavior and saved aggregate values. They do not validate the full preprocessing/training pipeline or clinical performance. A full clean-environment reproduction is not documented. Issue #39 records a successful evaluation with scikit-learn 1.8.0, while original artifact metadata records 1.9.1.

## Discussion and reflection

**What worked:** A simple linear baseline made limitations visible, while Random Forest improved risk ranking. Explicit threshold analysis exposed the failure hidden behind majority-class accuracy. Saved aggregate outputs and the dashboard made findings accessible without requiring patient-level access.

**What did not work:** The default 0.50 cutoff detected no adverse outcomes in the original models. Lower cutoffs recovered events while producing many false positives. Sigmoid recalibration failed to improve the RF experiment's proper scoring metrics. Current results therefore support continued investigation rather than a ready operational policy.

**Why these limitations matter:** Rare events make precision and recall highly sensitive to the operating point. Missingness varies across groups, preprocessing provenance is incomplete, and repeat-patient leakage has not been audited. A single split and repeated inspection of its test results limit confidence in generalization. Including demographics may improve ranking while preserving unequal subgroup errors; subgroup metrics require uncertainty estimates and stakeholder interpretation.

**Team reflection:** We are delighted to work on this project and gained valuable new experience, but there were challenges along the way that we had to navigate to achieve the success. One of the key obstacles was lack of clear and consistent communication on Discord. It is totally understandable that everyone has other committments that they need to fulfill as well, but we often faced delays in responses despite having discussions about improving it during lab sessions. Although we noticed improvements in our communication, we believe that if we had done it earlier, we would have made the project even more amazing and most likely had a functioning final product. Another challenge that we faced a lot was finding available times and delegating tasks. We believe that we could've done better in terms of accountability and fulfilling our responsibilities on time, but we are still content with the progress and work we produced at the end of the day. For future, in terms of the project itself, we are looking forward to fixing a significant mistake we made: we did not save the settings that we used to train the model and the trained/saved model expects all inputs to have gone through those settings/transformations. This caused difficulties in making the frontend, so we would fix it and then work on the frontent where patients can interact and input their information to get appropriate results. For soft skills, we want to continue working on communication and being responsible for our tasks, and keeping in mind that others might be waiting for the required work to get done so they can start their tasks.

## Next steps

- Reconcile endpoint/cohort definitions and produce a fully documented raw-to-model pipeline with training-only fitted preprocessing.
- Consolidate dependency versions and verify reproduction in a clean environment.
- Evaluate patient-group and temporal splits, external cohorts, and confidence intervals.
- Audit subgroup discrimination, calibration, and error rates; investigate differences without assuming causal explanations.
- Select research operating points using stakeholder-defined costs, minimum recall, and review capacity.
- Confirm survival endpoints, right-censoring, and competing-event methods; distinguish implemented results from proposed extensions.
- Add an approved synthetic example, complete the roster, and confirm the final host deliverables and software license.

## License and acknowledgments

**Software license:** Not applicable.

**Data permissions:** Software licensing does not grant permission to redistribute restricted OPTN data. Follow the [data handling rules](data/README.md) and source delivery terms.

Developed by Healthcare 1C through Break Through Tech AI Studio with MediMate Foundation challenge context. Challenge advisor: Elizabeth Parnell
