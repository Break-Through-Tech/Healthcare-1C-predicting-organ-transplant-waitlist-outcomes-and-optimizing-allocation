"""Inference boundary: trusted local artifacts only; never read patient datasets."""
from pathlib import Path
import hashlib
import json
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

ROOT = Path(__file__).resolve().parents[1]
RAW_BLOCKER = (
    "Raw-input prediction is unavailable: the original preprocessing notebook did not "
    "save its fitted imputation, clipping, mapping, and upstream scaling transformer. "
    "The saved model's scaler cannot replace that transformer. No score has been generated."
)


def metadata(root=ROOT):
    result = {}
    for family in ('random_forest', 'logistic_regression'):
        for baseline in ('a', 'b'):
            key = f'{family}_baseline_{baseline}'
            path = root / 'models' / f'{key}_metadata.json'
            if path.exists():
                result[key] = json.loads(path.read_text(encoding='utf-8'))
    return result


def load_model(key, root=ROOT):
    """Never deserialize uploads or arbitrary user-selected paths."""
    metas = metadata(root)
    if key == 'calibrated_rf_b':
        meta = metas['random_forest_baseline_b'].copy()
        summary = json.loads((root / 'outputs/person_2/summary.json').read_text())
        if summary['source_sha256'] != meta['source_sha256']:
            raise ValueError('Calibration source hashes do not match Baseline B.')
        if summary['calibration_method'] not in ('isotonic', 'sigmoid'):
            raise ValueError('Unsupported saved calibration method.')
        path = root / 'outputs/person_2/ranking_model.pkl'
        meta['calibration'] = summary['calibration_method']
        meta['experiment'] = 'person_2: separate inner fit/calibration/validation split'
    else:
        if key not in metas:
            raise ValueError('Unknown model identifier.')
        meta = metas[key].copy()
        path = root / 'models' / f'{key}_best.pkl'
        meta['calibration'] = 'No saved calibration applied'
        meta['experiment'] = 'Original baseline: stratified 80/20, seed 42'
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        with path.open('rb') as handle:
            model = pickle.load(handle)
    if list(model.feature_names_in_) != meta['feature_columns']:
        raise ValueError('Artifact feature order differs from metadata.')
    if list(model.classes_) != [0, 1]:
        raise ValueError('Unexpected class encoding.')
    meta['version'] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return model, meta


def processed_frame(payload, features):
    if not isinstance(payload, dict) or set(payload) != set(features):
        raise ValueError('Provide exactly the feature names in the selected schema; no extra or missing fields.')
    if any(isinstance(v, (bool, str)) or not isinstance(v, (float, int)) for v in payload.values()):
        raise ValueError('Every processed feature must be a numeric value, not text or null.')
    frame = pd.DataFrame([[payload[f] for f in features]], columns=features, dtype=float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Missing and nonfinite processed values are unsupported.')
    for prefix in ('ABO_', 'INIT_STAT_', 'A2A2B_STATUS_', 'FUNC_STATUS_SCALE_', 'GENDER_', 'ETHCAT_', 'REGION_'):
        cols = [c for c in features if c.startswith(prefix)]
        if cols and (not frame[cols].isin([0, 1]).all().all() or frame[cols].sum(axis=1).iloc[0] != 1):
            raise ValueError(f'{prefix} must contain exactly one active numeric indicator.')
    for col in ('dialysis_at_listing', 'BMI_TCR_MISSING', 'INIT_CPRA_MISSING'):
        if col in frame and frame[col].iloc[0] not in (0, 1):
            raise ValueError(f'{col} must be 0 or 1.')
    return frame


def predict(model, frame):
    score = float(model.predict_proba(frame)[0, list(model.classes_).index(1)])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Model returned an invalid score.')
    return score


def synthetic_demo(features):
    """Construct a numeric test vector; never imply a raw-patient conversion."""
    values = dict.fromkeys(features, 0.0)
    for name in ('ABO_O', 'INIT_STAT_4010', 'A2A2B_STATUS_not_applicable',
                 'FUNC_STATUS_SCALE_adult_karnofsky', 'GENDER_F', 'ETHCAT_1', 'REGION_1'):
        if name in values:
            values[name] = 1.0
    return processed_frame(values, features)


def explain(model, frame):
    """Use LinearExplainer as in the notebook, without restricted background rows."""
    import shap
    if hasattr(model, 'named_steps'):
        scaler, estimator = list(model.named_steps.values())
        transformed = scaler.transform(frame)
        # Zero in model-scaled space represents the fitted training mean.
        background = np.zeros((1, frame.shape[1]))
        result = shap.LinearExplainer(estimator, background)(transformed)
        values = np.asarray(result.values)[0]
        base = float(np.asarray(result.base_values).ravel()[0])
        units = 'log odds relative to the fitted training mean (single reference)'
    elif hasattr(model, 'estimators_') and hasattr(model, 'feature_importances_'):
        result = shap.TreeExplainer(model)(frame)
        values = np.asarray(result.values)[0]
        if values.ndim == 2:
            values = values[:, 1]
        base = float(np.asarray(result.base_values).reshape(1, -1)[0, -1])
        units = 'uncalibrated model output; tree-path-dependent reference'
    else:
        raise ValueError('SHAP for the calibrated wrapper is unsupported. Select the original RF separately; its explanation does not explain the calibrated score.')
    if values.shape != (frame.shape[1],):
        raise ValueError('Unsupported SHAP dimensions.')
    return pd.DataFrame({'Feature': frame.columns, 'Contribution': values}), base, units


def evaluation_table(root=ROOT):
    rows = []
    for key, meta in metadata(root).items():
        m = meta['test_metrics']
        rows.append({'Model': key, 'Experiment': 'Original baseline', 'AP': m['average_precision'],
                     'ROC-AUC': m['roc_auc'], 'Recall': m['adverse_recall_at_0_5'],
                     'Cutoff': meta['decision_threshold'], 'Log loss': m.get('log_loss'),
                     'Test rows': meta['test_rows'], 'Source': f'models/{key}_metadata.json'})
    return pd.DataFrame(rows)
