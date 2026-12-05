"""Reproducible research calibration and capacity analysis for RF Baseline B.

Run: .venv/Scripts/python.exe scripts/patient_ranking.py
No test outcomes are used to select calibration or capacity.
"""
from pathlib import Path
import sys

# Windows installations under this repository exceed legacy MAX_PATH.
ROOT = Path(__file__).resolve().parents[1]
if sys.platform == "win32":
    sys.path.insert(0, "\\\\?\\" + str(ROOT / ".venv/Lib/site-packages"))

import argparse
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def rank_records(ids, scores):
    """Exact-N order; ties use the source row identifier, never outcomes."""
    frame = pd.DataFrame({"record_id": np.asarray(ids).astype(str), "risk_score": scores})
    if not frame.record_id.is_unique or not np.isfinite(scores).all():
        raise ValueError("Unique row identifiers and finite scores are required")
    return frame.sort_values(["risk_score", "record_id"], ascending=[False, True]).reset_index(drop=True)


def capacity_curve(ranked, labels, fn_cost):
    y = labels.reindex(ranked.record_id).to_numpy()
    if pd.isna(y).any():
        raise ValueError("Ranking and outcomes do not align")
    tp = np.r_[0, np.cumsum(y)].astype(int)
    n = np.arange(len(y) + 1)
    fp, fn = n - tp, int(y.sum()) - tp
    return pd.DataFrame({"n": n, "fraction": n / len(y), "tp": tp, "fp": fp,
                         "fn": fn, "tn": len(y) - int(y.sum()) - fp,
                         "cost": fn_cost * fn + fp,
                         "recall": tp / y.sum(),
                         "precision": np.divide(tp, n, out=np.zeros(len(n)), where=n > 0)})


def metrics(y, p):
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
            "average_precision": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "mean_risk": float(np.mean(p)), "observed_rate": float(np.mean(y)),
            "risk_sd": float(np.std(p))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fn-cost", type=float, default=10)
    parser.add_argument("--max-fraction", type=float, default=1.0)
    parser.add_argument("--rank-input", type=Path, help="Processed candidate CSV; first column is a unique row ID")
    parser.add_argument("--capacity", type=int, help="Exact review capacity for --rank-input")
    args = parser.parse_args()
    if args.fn_cost <= 1 or not 0 < args.max_fraction <= 1:
        parser.error("fn-cost must exceed 1; max-fraction must be in (0, 1]")
    out = ROOT / "outputs/person_2"
    out.mkdir(parents=True, exist_ok=True)
    if args.rank_input:
        if args.capacity is None or args.capacity < 0:
            parser.error("--rank-input requires a nonnegative --capacity")
        with (out / "ranking_model.pkl").open("rb") as handle:
            scorer = pickle.load(handle)
        candidates = pd.read_csv(args.rank_input, index_col=0)
        candidates = candidates[list(scorer.feature_names_in_)]
        if not np.isfinite(candidates.to_numpy()).all():
            raise ValueError("All processed features must be finite")
        ranking = rank_records(candidates.index, scorer.predict_proba(candidates)[:, 1])
        ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
        ranking["selected_for_review"] = ranking["rank"] <= args.capacity
        ranking.to_csv(out / "candidate_priority_list.csv", index=False)
        print(f"Saved {len(ranking)} ranked records; selected {ranking.selected_for_review.sum()}")
        return
    meta = json.loads((ROOT / "models/random_forest_baseline_b_metadata.json").read_text())
    for filename, expected in meta["source_sha256"].items():
        with (ROOT / "processed_output" / filename).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Source hash mismatch: {filename}")
    X = pd.read_csv(ROOT / "processed_output/X_processed.csv", index_col=0)
    y = pd.read_csv(ROOT / "processed_output/y_processed.csv", index_col=0).iloc[:, 0]
    X.index = X.index.astype(str)
    y.index = y.index.astype(str)
    assert X.index.equals(y.index) and X.index.is_unique
    assert set(y.unique()) == {0, 1} and np.isfinite(X.to_numpy()).all()
    X = X[meta["feature_columns"]]
    train, test = train_test_split(X.index, test_size=meta["test_size"],
                                   random_state=meta["random_state"], stratify=y)
    fit, remaining = train_test_split(train, test_size=0.4, random_state=42, stratify=y.loc[train])
    cal, val = train_test_split(remaining, test_size=0.5, random_state=43, stratify=y.loc[remaining])
    splits = {"fit": fit, "calibration": cal, "validation": val, "test": test}
    assert sum(map(len, splits.values())) == len(X)
    assert len(set().union(*(set(v) for v in splits.values()))) == len(X)
    pd.concat([pd.DataFrame({"record_id": v, "split": k}) for k, v in splits.items()]).to_csv(out / "split_manifest.csv", index=False)
    with (ROOT / "models/random_forest_baseline_b_best.pkl").open("rb") as handle:
        original = pickle.load(handle)  # Trusted project artifact only.
    model = clone(original).set_params(n_jobs=-1)
    print("Fitting forest on inner training split", flush=True)
    model.fit(X.loc[fit], y.loc[fit])
    candidates = {"raw": model}
    for method in ["sigmoid", "isotonic"]:
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        calibrated.fit(X.loc[cal], y.loc[cal])
        candidates[method] = calibrated
    validation_scores = {k: m.predict_proba(X.loc[val])[:, 1] for k, m in candidates.items()}
    validation_metrics = pd.DataFrame([{"method": k, **metrics(y.loc[val], p)} for k, p in validation_scores.items()])
    # Stable ordering keeps raw if scores are exactly tied.
    chosen = validation_metrics.sort_values("brier", kind="stable").iloc[0]["method"]
    print(f"Validation-selected probability method: {chosen}", flush=True)
    validation_metrics.to_csv(out / "calibration_validation_metrics.csv", index=False)
    ranked_val = rank_records(val, validation_scores[chosen])
    ratios = sorted(set([5., 10., 20., 50., args.fn_cost]))
    policies = []
    for ratio in ratios:
        curve = capacity_curve(ranked_val, y, ratio)
        eligible = curve[curve.fraction <= args.max_fraction]
        best = eligible.loc[eligible.cost.idxmin()]  # Smallest N on ties.
        policies.append({"fn_cost": ratio, "fp_cost": 1, "validation_n": int(best.n),
                         "selected_fraction": float(best.fraction), "validation_cost": float(best.cost)})
        curve.to_csv(out / f"validation_cutoff_cost_{ratio:g}.csv", index=False)
    policy_table = pd.DataFrame(policies)
    policy = next(p for p in policies if p["fn_cost"] == args.fn_cost)
    # Freeze decisions before accessing test outcomes for evaluation.
    (out / "locked_policy.json").write_text(json.dumps({"method": chosen, **policy,
        "max_fraction": args.max_fraction, "status": "provisional_research_scenario",
        "selection": "minimum validation FN_cost*FN + FP; smallest N on ties"}, indent=2))
    test_scores = {k: m.predict_proba(X.loc[test])[:, 1] for k, m in candidates.items()}
    test_metrics = pd.DataFrame([{"method": k, **metrics(y.loc[test], p)} for k, p in test_scores.items()])
    test_metrics.to_csv(out / "calibration_test_metrics.csv", index=False)
    pd.DataFrame({"record_id": test, "observed_outcome": y.loc[test].to_numpy(),
                  **test_scores}).to_csv(out / "held_out_predictions.csv", index=False)
    pd.DataFrame([metrics(y.loc[test], original.predict_proba(X.loc[test])[:, 1])]).to_csv(out / "original_saved_model_test_reference.csv", index=False)
    ranking = rank_records(test, test_scores[chosen])
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    selected_n = min(int(np.ceil(policy["selected_fraction"] * len(test))), int(np.floor(args.max_fraction * len(test))))
    ranking["selected_for_review"] = ranking["rank"] <= selected_n
    ranking.to_csv(out / "patient_ranking_test.csv", index=False)  # No outcomes in priority list.
    curve_test = capacity_curve(ranking, y, args.fn_cost)
    selected = curve_test.iloc[selected_n].to_dict()
    test_policy_rows = []
    for p in policies:
        n = min(int(np.ceil(p["selected_fraction"] * len(test))), int(np.floor(args.max_fraction * len(test))))
        row = capacity_curve(ranking, y, p["fn_cost"]).iloc[n].to_dict()
        test_policy_rows.append({**p, **{"test_" + k: v for k, v in row.items()}})
    pd.DataFrame(test_policy_rows).to_csv(out / "cost_sensitivity_test.csv", index=False)
    pd.DataFrame([selected]).to_csv(out / "selected_cutoff_test.csv", index=False)
    ordered_y = y.reindex(ranking.record_id).to_numpy()
    deciles = []
    for d, positions in enumerate(np.array_split(np.arange(len(ranking)), 10), 1):
        end = positions[-1] + 1
        events = int(ordered_y[positions].sum())
        cumulative = int(ordered_y[:end].sum())
        deciles.append({"decile": d, "n": len(positions), "events": events,
            "event_rate": events / len(positions), "lift": events / len(positions) / y.loc[test].mean(),
            "cumulative_n": end, "cumulative_events": cumulative,
            "cumulative_capture": cumulative / y.loc[test].sum(),
            "random_expected_events": end * y.loc[test].mean(),
            "cumulative_lift": cumulative / (end * y.loc[test].mean())})
    deciles = pd.DataFrame(deciles)
    deciles.to_csv(out / "decile_lift.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    reliability_rows = []
    for name, p in test_scores.items():
        observed, predicted = calibration_curve(y.loc[test], p, n_bins=10, strategy="quantile")
        reliability_rows.extend({"method": name, "bin": i + 1, "mean_predicted": pred,
                                 "observed_rate": obs}
                                for i, (pred, obs) in enumerate(zip(predicted, observed)))
        ax[0].plot(predicted, observed, "o-", label=name)
        ax[1].hist(p, bins=40, histtype="step", label=name)
    ax[0].plot([0, .3], [0, .3], "--", color="gray")
    ax[0].set(xlabel="Mean predicted risk", ylabel="Observed event rate", title="Held-out reliability (quantile bins)")
    ax[1].set(xlabel="Predicted 365-day adverse risk", ylabel="Records", title="Probability spread")
    for a in ax: a.legend()
    pd.DataFrame(reliability_rows).to_csv(out / "reliability_bins.csv", index=False)
    fig.tight_layout(); fig.savefig(out / "calibration_curves.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for ratio in ratios:
        c = capacity_curve(ranked_val, y, ratio)
        ax[0].plot(c.fraction * 100, c.cost / len(val), label=f"FN:FP = {ratio:g}:1")
    ax[0].axvline(policy["selected_fraction"] * 100, linestyle="--", color="black")
    ax[0].set(xlabel="Validation records selected (%)", ylabel="Weighted cost per record", title="Capacity selection on validation only")
    ax[0].legend()
    ax[1].plot(np.r_[0, deciles.cumulative_n / len(test)] * 100, np.r_[0, deciles.cumulative_capture] * 100, "o-", label=chosen)
    ax[1].plot([0, 100], [0, 100], "--", label="Random selection")
    ax[1].set(xlabel="Test records selected (%)", ylabel="Adverse events captured (%)", title="Cumulative decile gains")
    ax[1].legend(); fig.tight_layout(); fig.savefig(out / "cutoff_and_lift.png", dpi=160); plt.close(fig)
    with (out / "ranking_model.pkl").open("wb") as handle: pickle.dump(candidates[chosen], handle)
    summary = {"winning_architecture": "Random Forest Baseline B", "calibration_method": chosen,
               "split_sizes": {k: len(v) for k, v in splits.items()}, "cost_ratio": args.fn_cost,
               "selected_test_n": selected_n, "test_result": selected,
               "top_decile": deciles.iloc[0].to_dict(),
               "source_sha256": meta["source_sha256"], "seed": 42}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
