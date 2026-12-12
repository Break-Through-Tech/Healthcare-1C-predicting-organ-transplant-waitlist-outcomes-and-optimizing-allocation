"""Aggregate artifacts only: no model loading, inference, or patient data."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_json(relative, root=ROOT):
    return json.loads((root / relative).read_text(encoding='utf-8'))


def performance(root=ROOT):
    rows = []
    for family, label in [('logistic_regression', 'Logistic Regression'), ('random_forest', 'Random Forest')]:
        meta = read_json(f'models/{family}_baseline_b_metadata.json', root)
        metrics = meta['test_metrics']
        rows.append({'Model': label, 'Average Precision': metrics['average_precision'],
                     'ROC-AUC': metrics['roc_auc'], 'Recall at 0.50': metrics['adverse_recall_at_0_5']})
    return pd.DataFrame(rows)


def ranking(root=ROOT):
    return read_json('outputs/issue_39/results_summary.json', root)


def review(root=ROOT):
    return read_json('outputs/person_2/summary.json', root)


def shap_importance():
    # Aggregate values transcribed from saved Baseline B notebook output.
    return pd.DataFrame({'Feature': ['Age at listing', 'Functional status', 'Encoded ethnicity category (ETHCAT_1)'],
                         'Mean absolute SHAP': [0.257088, 0.248743, 0.065620]})
