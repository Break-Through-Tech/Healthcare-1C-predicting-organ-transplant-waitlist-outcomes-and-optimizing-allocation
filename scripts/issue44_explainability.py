"""Render Milestone 3 explainability and presentation figures from repo artifacts."""
import hashlib
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/person_2"
OUT = ROOT / "outputs/issue_44"
NAVY, TEAL, RED = "#172b4d", "#007873", "#b73a35"
LABELS = {
    "INIT_AGE": "Age at listing",
    "BMI_TCR_CLEAN": "BMI",
    "dialysis_at_listing": "Dialysis at listing",
    "dialysis_years_at_listing": "Years on dialysis",
    "BMI_TCR_MISSING": "BMI missing",
    "INIT_CPRA_MISSING": "cPRA missing",
    "INIT_CPRA_CLEAN_MAPPED": "cPRA",
    "FUNC_STATUS_PERCENT_MAPPED": "Functional status (%)",
    "FUNC_STATUS_SCALE_adult_karnofsky": "Adult Karnofsky scale",
    "FUNC_STATUS_SCALE_missing": "Functional status scale missing",
    "FUNC_STATUS_SCALE_not_applicable": "Functional status scale not applicable",
    "FUNC_STATUS_SCALE_pediatric_lansky": "Pediatric Lansky scale",
    "FUNC_STATUS_SCALE_unknown": "Functional status scale unknown",
    "A2A2B_STATUS_eligible": "A2/A2B eligible",
    "A2A2B_STATUS_unknown": "A2/A2B eligibility unknown",
    "INIT_STAT_4010": "Active listing",
    "INIT_STAT_4099": "Temporarily inactive listing",
    "ETHCAT_1": "Race/ethnicity indicator 1",
    "ETHCAT_2": "Race/ethnicity indicator 2",
    "GENDER_F": "Recorded sex: female",
    "GENDER_M": "Recorded sex: male",
}


def read_csv(name):
    return pd.read_csv(SOURCE / f"{name}.csv", dtype={"record_id": str})


def load_model(path):
    """Load only the trusted, versioned model artifacts from this repository."""
    with (ROOT / path).open("rb") as handle:
        return pickle.load(handle)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def importance(values, names, title, xlabel, filename):
    top = pd.Series(values, index=names)
    top = top.loc[top.abs().nlargest(10).index].iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(top.index, top, color=np.where(top >= 0, TEAL, RED))
    ax.axvline(0, color=NAVY, linewidth=0.8)
    ax.set(title=title, xlabel=xlabel)
    save(fig, filename)
    return top.iloc[::-1]


def evaluation_figures(x_test, held, logistic, original_forest, summary, policy):
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    y = held.observed_outcome
    for name, score, color in [
        ("Logistic Regression B", logistic.predict_proba(x_test)[:, 1], NAVY),
        ("Random Forest B", original_forest.predict_proba(x_test)[:, 1], TEAL),
    ]:
        fpr, tpr, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        roc.plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(y, score):.3f})")
        pr.plot(recall, precision, color=color, label=f"{name} (AP {average_precision_score(y, score):.3f})")
    roc.plot([0, 1], [0, 1], "--", color="0.5", label="Chance")
    pr.axhline(y.mean(), linestyle="--", color="0.5", label="Event prevalence")
    roc.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    pr.set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision")
    roc.legend(loc="lower right", fontsize=10)
    pr.legend(loc="upper right", fontsize=10)
    fig.suptitle("Held-out model comparison", weight="bold")
    save(fig, "held_out_model_comparison")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (method, bins), color in zip(read_csv("reliability_bins").groupby("method"),
                                     [TEAL, NAVY, RED]):
        ax.plot(bins.mean_predicted, bins.observed_rate, "o-", label=method.title(), color=color)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "--", color="0.5", label="Perfect calibration")
    ax.set(xlim=(0, lim), ylim=(0, lim), title="How closely do predicted risks match outcomes?",
           xlabel="Mean predicted risk", ylabel="Observed event rate")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=10)
    save(fig, "held_out_calibration")

    fig, (cost, gains) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    ratio = policy["fn_cost"]
    curve = read_csv(f"validation_cutoff_cost_{ratio:g}")
    cost.plot(curve.fraction, curve.cost, color=NAVY)
    cost.scatter(policy["selected_fraction"], policy["validation_cost"], color=RED, zorder=3,
                 label=f'Selected N = {policy["validation_n"]:,}')
    cost.set(title=f"Validation tradeoff ({ratio:g}:1 cost ratio)",
             xlabel="Records selected for review", ylabel="Weighted error cost")
    cost.legend(fontsize=10)
    deciles = read_csv("decile_lift")
    gains.plot(np.r_[0, deciles.cumulative_n / len(held)],
               np.r_[0, deciles.cumulative_capture], "o-", color=TEAL, label="Ranked by risk")
    gains.plot([0, 1], [0, 1], "--", color="0.5", label="Random review")
    test = summary["test_result"]
    gains.scatter(test["fraction"], test["recall"], color=RED, zorder=3,
                  label=f'Selected N = {summary["selected_test_n"]:,}')
    gains.set(title="Adverse events captured on the test set",
              xlabel="Records selected for review", ylabel="Events captured")
    gains.legend(fontsize=10)
    for ax in (cost, gains):
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    gains.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "review_capacity_and_gains")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "text.color": NAVY,
        "axes.labelcolor": NAVY, "axes.titlepad": 12,
    })
    summary = json.loads((SOURCE / "summary.json").read_text())
    policy = json.loads((SOURCE / "locked_policy.json").read_text())
    for filename, expected in summary["source_sha256"].items():
        contents = (ROOT / "processed_output" / filename).read_bytes()
        lf = contents.replace(b"\r\n", b"\n")
        hashes = {hashlib.sha256(data).hexdigest() for data in (lf, lf.replace(b"\n", b"\r\n"))}
        if expected not in hashes:
            raise ValueError(f"Unexpected dataset version: {filename}")
    ranking = read_csv("patient_ranking_test")
    held = read_csv("held_out_predictions").set_index("record_id")
    if not held.index.is_unique:
        raise ValueError("Held-out records must have unique row IDs")
    n = summary["selected_test_n"]
    if (summary["winning_architecture"], summary["calibration_method"], policy["method"]) != (
        "Random Forest Baseline B", "isotonic", "isotonic"
    ):
        raise ValueError("Expected the Milestone 3 isotonic Random Forest policy")
    expected_rank = held.reset_index().sort_values(["isotonic", "record_id"],
                                                    ascending=[False, True])
    if (not 0 < n < len(ranking)
            or not np.array_equal(ranking.record_id, expected_rank.record_id)
            or not np.array_equal(ranking["rank"], np.arange(1, len(ranking) + 1))
            or not np.array_equal(ranking.selected_for_review, ranking["rank"] <= n)):
        raise ValueError("Ranking and selected capacity do not match the held-out policy")
    np.testing.assert_allclose(ranking.risk_score, expected_rank.isotonic, atol=1e-12)
    boundary = ranking.iloc[n - 1:n + 1]
    sample = held.sample(n=min(384, len(held)), random_state=44)
    explain_ids = list(dict.fromkeys([*sample.index, *boundary.record_id]))
    X = pd.read_csv(ROOT / "processed_output/X_processed.csv", index_col=0)
    X.index = X.index.astype(str)
    calibrated = load_model("outputs/person_2/ranking_model.pkl")
    (classifier,) = calibrated.calibrated_classifiers_
    forest = classifier.estimator.estimator
    logistic = load_model("models/logistic_regression_baseline_b_best.pkl")
    original = load_model("models/random_forest_baseline_b_best.pkl")
    features = list(forest.feature_names_in_)
    names = [LABELS.get(name, name.replace("REGION_", "Region ").replace("_", " "))
             for name in features]
    x_test = X.loc[held.index, features]
    x_explain = X.loc[explain_ids, features]
    positive = list(forest.classes_).index(1)
    raw = forest.predict_proba(x_explain)[:, positive]
    np.testing.assert_allclose(raw, held.loc[explain_ids, "raw"], atol=1e-10)
    np.testing.assert_allclose(calibrated.predict_proba(x_explain)[:, positive],
                               held.loc[explain_ids, "isotonic"], atol=1e-10)
    explanation = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")(
        x_explain, check_additivity=False
    )[:, :, positive]
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1),
                               raw, atol=1e-7, rtol=0)
    explanation.feature_names = names

    coefficients = importance(logistic.named_steps["logistic"].coef_[0], names,
                              "Logistic Regression B | strongest coefficients",
                              "Change in log odds per training standard deviation",
                              "logistic_coefficients")
    impurity = importance(forest.feature_importances_, names, "Ranking Random Forest | feature importance",
                          "Share of total impurity reduction", "forest_feature_importance")
    positions = [explain_ids.index(record_id) for record_id in sample.index]
    global_shap = explanation[positions]
    ax = shap.plots.beeswarm(global_shap, show=False, max_display=10, plot_size=(10.5, 6))
    ax.set(title="What moves the Random Forest score?",
           xlabel="Contribution to raw adverse-event probability (percentage points)")
    ax.xaxis.set_major_formatter(PercentFormatter(1, symbol=""))
    save(ax.figure, "forest_shap_beeswarm")
    top_shap = pd.Series(np.abs(global_shap.values).mean(axis=0), index=names).nlargest(10)

    cases = []
    for label, row in zip(("A", "B"), boundary.itertuples(index=False)):
        index = explain_ids.index(row.record_id)
        case = explanation[index]
        # Hide the individual feature values from the presentation export.
        display = shap.Explanation(values=100 * case.values, base_values=100 * case.base_values,
                                   feature_names=names)
        ax = shap.plots.waterfall(display, max_display=8, show=False)
        fig = ax.figure
        fig.set_size_inches(10.5, 6)
        fig.subplots_adjust(top=0.78)
        fig.suptitle(
            f"Case {label} | Rank {row.rank:,} | Calibrated risk {row.risk_score:.2%}",
            y=0.99, weight="bold",
        )
        fig.axes[0].set_xlabel("Raw forest probability before calibration")
        fig.axes[0].xaxis.set_major_formatter(PercentFormatter(100))
        fig.axes[1].set_xticks([100 * case.base_values], [f"Baseline {case.base_values:.2%}"])
        fig.axes[2].set_xticks([100 * raw[index]], [f"Raw score {raw[index]:.2%}"])
        fig.axes[1].tick_params(axis="x", pad=21)
        contributions = pd.Series(case.values, index=names)
        cases.append({
            "case": label, "rank": row.rank, "selected": bool(row.selected_for_review),
            "raw_probability": float(raw[index]), "calibrated_probability": row.risk_score,
            "baseline_probability": float(case.base_values),
            "top_increases": contributions[contributions > 0].nlargest(3).to_dict(),
            "top_decreases": contributions[contributions < 0].nsmallest(3).to_dict(),
        })
        save(fig, f"case_{label.lower()}_waterfall")
    evaluation_figures(x_test, held, logistic, original, summary, policy)
    print(json.dumps({"logistic": coefficients.to_dict(), "forest": impurity.to_dict(),
                      "mean_abs_shap": top_shap.to_dict(), "cases": cases,
                      "boundary_score_ties": int((ranking.risk_score == boundary.risk_score.iloc[0]).sum())},
                     indent=2))


if __name__ == "__main__":
    main()
