# Local Setup and Notebook Run Guide

This supplemental guide explains how to set up the current repository and run its notebooks on your own computer. It is separate from the root [README](README.md), which remains unchanged.

> **Research use only.** This project is not a clinical decision-support system. Its outputs are not medical advice and must not be used to make decisions about individual patients or organ allocation.

## Repository contents

| Path | Purpose |
| --- | --- |
| [`notebooks/`](notebooks/) | Data preparation, model training, evaluation, and analysis notebooks |
| [`processed_output/`](processed_output/) | Processed feature, target, and dataset metadata files used by the modeling notebooks |
| [`models/`](models/) | Saved model artifacts, metadata, cross-validation results, and model-specific notes |
| [`scripts/`](scripts/) | Optional command-line analysis scripts |
| [`data/README.md`](data/README.md) | Data access, storage, and handling guidance |
| [`data/data_dictionary.md`](data/data_dictionary.md) | Dataset field definitions |
| [`requirements.txt`](requirements.txt) | Python dependencies for notebooks and scripts |
| [`models/requirements.txt`](models/requirements.txt) | Pinned core scientific Python dependencies |

## Prerequisites

- Python 3.13 is recommended; the saved model metadata was produced with Python 3.13.7.
- Git.
- Authorized access to the restricted source dataset if you intend to rerun preprocessing.

The raw source data is not included in the repository. Read [`data/README.md`](data/README.md) and follow the approved access process before obtaining or using it.

## Set up a local environment

Clone the repository and change into its root directory:

```shell
git clone https://github.com/adetola-adediran/Healthcare-1C-predicting-organ-transplant-waitlist-outcomes-and-optimizing-allocation.git
cd Healthcare-1C-predicting-organ-transplant-waitlist-outcomes-and-optimizing-allocation
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS or Linux

```shell
python3.13 -m venv .venv
source .venv/bin/activate
```

With the virtual environment active, install the repository dependencies and register its Python kernel:

```shell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name healthcare-1c --display-name "Python (Healthcare 1C)"
jupyter lab
```

In JupyterLab, select **Python (Healthcare 1C)** as the notebook kernel. In VS Code, select the `.venv` Python interpreter and use it as the notebook kernel.

## Data setup and privacy

The processed feature and target files in [`processed_output/`](processed_output/) are included in the repository. You can use them to train and evaluate the models without obtaining the restricted raw data.

If you need to rerun preprocessing:

1. Follow the access and storage directions in [`data/README.md`](data/README.md).
2. The current preprocessing notebook searches for `data/kidney_waitlist_analytic.csv.gz`, while the data guide recommends storing restricted files in `data/restricted/`. The notebook does not currently discover that recommended location automatically.
3. Do not copy restricted data to an unapproved or unignored location just to satisfy the notebook. Before running it, configure the notebook's local input-path/root-discovery code to read from the approved secure location. Do not commit raw or patient-level data.
4. The preprocessing notebook sets `REBUILD = False` by default. Existing processed files are therefore preserved. Set it to `True` only when you intentionally want to regenerate them.

## Run the notebooks

Open notebooks from the repository root, choose the environment kernel above, and use **Restart Kernel and Run All** for each notebook. Follow this sequence so required artifacts exist before downstream analysis.

### 1. Prepare data (optional when using the checked-in processed files)

- [Data exploration and preprocessing](<notebooks/data exploration_and_preprocessing.ipynb>)

### MediMate presentation dashboard

```powershell
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
python -m unittest discover -s tests -v
```

The three sidebar pages follow a 2-3 minute presentation flow:

1. **Home (30 seconds):** objective, adverse-outcome target, dataset counts, and model introductions.
2. **Model Performance (45 seconds):** original Baseline B metric cards, selectable comparison chart, and why the default cutoff missed adverse events.
3. **Model Explainability (60 seconds):** saved Logistic Regression SHAP importance, Issue #39 ranking, and the separate person_2 review-capacity scenario.

This dashboard displays existing aggregate research results only. Patient forms,
synthetic prediction demos, and live inference have been removed from navigation.
No trained model, fitted transformer, scikit-learn, or SHAP installation is needed.
The earlier inference helper remains in `app/services.py` for reference but is not
imported or called by the dashboard. No restricted patient-level files are read.

Keep the two Baseline B metadata JSON files in `models/` and the summary JSONs in
`outputs/issue_39/` and `outputs/person_2/`. SHAP chart values are transcribed from
saved notebook output, not recomputed. Experiment provenance is shown on screen;
see [integration notes](app/INTEGRATION.md). All results are research findings,
not medical advice or an approved clinical decision system.

On Windows, if the long checkout path causes import errors, use a shorter checkout
and recreate the virtual environment, or use this existing environment workaround:

```powershell
$env:PYTHONPATH = '\\?\' + (Get-Location).Path + '\.venv\Lib\site-packages'
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

These instructions describe the committed notebook workflow. A clean-environment execution of the full workflow has not been verified as part of this documentation update.
Run this only if you have authorized raw data and have resolved the input-path note above. It writes processed features, targets, and dataset metadata to `processed_output/`.

### 2. Train or reuse the baseline models

Run the four training notebooks if you want to reproduce training:

- [Logistic regression Baseline A](<notebooks/logistic_regression_modeling_Baseline A.ipynb>)
- [Logistic regression Baseline B](<notebooks/logistic_regression_modeling_Baseline B.ipynb>)
- [Random forest Baseline A](notebooks/random_forest_modeling_Baseline_A.ipynb)
- [Random forest Baseline B](notebooks/random_forest_modeling_Baseline_B.ipynb)

Training saves model files, metadata, and cross-validation results in `models/`. The repository already contains these artifacts, so you can skip retraining when you only want to run the evaluation and explanation notebooks. Retraining can take a while, especially for the random-forest searches.

   Use `models/requirements.txt` for the model workflow or `app/requirements.txt` for the frontend. The root requirements additionally include notebook tools. The feature-importance notebook needs `shap`; the upstream preprocessing notebook imports `imbalanced-learn` and Google Colab-specific functionality. Recorded versions may require a compatible Python environment; consult model metadata if package resolution fails.
### 3. Evaluate and explain the models

After confirming the processed files and model artifacts are available, run the notebooks you need:

- [Logistic regression evaluation](notebooks/logistic_regression_evaluation.ipynb)
- [Random forest evaluation](notebooks/random_forest_evaluation.ipynb)
- [Logistic regression calibration and threshold optimization](notebooks/logistic_regression_calibration_and_threshold_optimization.ipynb)
- [Logistic regression feature importance](notebooks/logistic_regression_feature_importance.ipynb)
- [Random forest explainability](notebooks/random_forest_explainability.ipynb)

### 4. Optional model comparison and survival analysis

- [Model comparison, fairness, and winning decision](notebooks/model_comparison_fairness_winning_decision.ipynb)

This notebook also requires `processed_output/survival_outcomes.csv`. That file is not tracked in the repository and is not produced by the current preprocessing notebook, so this analysis is not runnable from a fresh clone unless you obtain or create that input separately.

## Optional command-line evaluation

The project includes Jupyter notebooks, fitted scikit-learn models, and the local MediMate Streamlit demonstration described above. The model input contract and loading example are in [models/README.md](models/README.md). Saved model metadata defines the exact feature order and positive class. Raw patient records cannot be passed directly to the processed-feature models.
Run scripts from the repository root after installing the dependencies and ensuring their required model artifacts are available. For example:

```shell
python scripts/issue39_random_forest_evaluation.py --repo-root . --fn-cost 10 --fp-cost 1 --calibration sigmoid
```

See [`scripts/README.md`](scripts/README.md) for script-specific arguments and outputs.

## Outputs

- `processed_output/`: processed feature and target data plus dataset metadata.
- `models/`: saved estimators, model metadata, and cross-validation results.
- `outputs/`: figures and tables generated by analysis notebooks and scripts.

Notebook outputs are reproducible only when the required inputs, environment, and execution order are consistent. Review each notebook's cells and output paths before overwriting existing results.

## Important limitations

- The source data is restricted. Do not commit, publish, or share raw or patient-level data or results that could identify individuals.
- Model metrics and subgroup analyses are exploratory and do not establish clinical validity, fairness, or readiness for deployment.
- Threshold selection and model comparisons depend on the evaluation design described in the notebooks; a reported score should not be interpreted as evidence that the model is suitable for clinical use.
- Saved artifacts are research outputs. Validate data provenance, preprocessing, and model performance independently before drawing conclusions.

For project background and implementation details, see [`models/README.md`](models/README.md) and [`Challenge-Project-Overview.md`](Challenge-Project-Overview.md).
