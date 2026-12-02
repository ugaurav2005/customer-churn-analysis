"""Churn modelling: Logistic Regression baseline, Random Forest and XGBoost.

* 80/20 stratified split, random_state = 42.
* Every preprocessing step is fitted inside the cross-validation folds, so the
  test set is never used for fitting or tuning.
* Churn probability thresholds are tuned on out-of-fold training predictions,
  never on the test set.
* Models are compared on business cost as well as precision/recall/F1/ROC-AUC.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS,
    CONTACT_COST,
    CV_FOLDS,
    FIG_DPI,
    FIGURES,
    ID_COL,
    MODELS_DIR,
    RETENTION_OFFER_COST,
    SEED,
    TARGET,
)
from src.economics import campaign_cost, customer_value
from src.scoring import calibrated_probability

NAVY = "#1f3b73"
CORAL = "#e07a5f"
GREEN = "#81b29a"
SAND = "#f2cc8f"
GREY = "#8d99ae"
INK = "#2b2d42"

sns.set_theme(style="whitegrid")
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def _save(fig, name: str):
    fig.tight_layout()
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _classification_metrics(y_true, prob, threshold, value, offer_total) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    cost = float(value[(y_true == 1) & (pred == 0)].sum() + offer_total * fp)
    n = len(y_true)
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "targeted": int(pred.sum()),
        "targeted_share": round(float(pred.mean()), 4),
        "expected_cost": round(cost, 0),
        "cost_per_customer": round(cost / n, 2),
    }


def _threshold_sweep(y_true, prob, value, offer_total):
    rows = []
    for threshold in THRESHOLD_GRID:
        pred = (prob >= threshold).astype(int)
        missed = (y_true == 1) & (pred == 0)
        false_pos = (y_true == 0) & (pred == 1)
        rows.append(
            {
                "threshold": float(threshold),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "expected_cost": float(value[missed].sum() + offer_total * false_pos.sum()),
            }
        )
    return pd.DataFrame(rows)


def _oof_predict(best_pipeline, X_train, y_train) -> np.ndarray:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    oof = cross_val_predict(
        clone(best_pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )
    return oof[:, 1]


def run_modeling(prepared: dict, clean: pd.DataFrame) -> dict:
    X_train, X_test = prepared["X_train"], prepared["X_test"]
    y_train, y_test = prepared["y_train"], prepared["y_test"]
    pre = prepared["preprocessor"]
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    value_train = customer_value(X_train).to_numpy()
    value_test = customer_value(X_test).to_numpy()
    offer_total = RETENTION_OFFER_COST + CONTACT_COST
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = neg / pos

    searches = {}

    # 1) Logistic Regression baseline --------------------------------------
    started = time.time()
    lr_pipe = Pipeline([("prep", clone(pre)), ("clf", LogisticRegression(max_iter=3000, random_state=SEED))])
    lr_search = GridSearchCV(
        lr_pipe,
        {"clf__C": [0.1, 1.0, 10.0], "clf__class_weight": ["balanced", None]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        error_score="raise",
    )
    lr_search.fit(X_train, y_train)
    searches["Logistic Regression"] = (lr_search, time.time() - started)

    # 2) Random Forest ------------------------------------------------------
    started = time.time()
    rf_pipe = Pipeline([("prep", clone(pre)), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1))])
    rf_search = RandomizedSearchCV(
        rf_pipe,
        {
            "clf__n_estimators": [300, 500],
            "clf__max_depth": [6, 10, None],
            "clf__min_samples_leaf": [1, 3, 6],
            "clf__max_features": ["sqrt", 0.5],
            "clf__class_weight": ["balanced", None],
        },
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=SEED,
        n_jobs=1,
        error_score="raise",
    )
    rf_search.fit(X_train, y_train)
    searches["Random Forest"] = (rf_search, time.time() - started)

    # 3) XGBoost ------------------------------------------------------------
    started = time.time()
    xgb_pipe = Pipeline(
        [
            ("prep", clone(pre)),
            (
                "clf",
                XGBClassifier(
                    random_state=SEED,
                    tree_method="hist",
                    eval_metric="logloss",
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        {
            "clf__n_estimators": [200, 350, 500],
            "clf__max_depth": [3, 4, 5],
            "clf__learning_rate": [0.03, 0.06, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.7, 1.0],
            "clf__min_child_weight": [1, 3],
            "clf__scale_pos_weight": [1.0, round(scale_pos_weight, 2)],
            "clf__reg_lambda": [1.0, 3.0],
        },
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=SEED,
        n_jobs=1,
        error_score="raise",
    )
    xgb_search.fit(X_train, y_train)
    searches["XGBoost"] = (xgb_search, time.time() - started)

    results: dict = {}
    roc_data: dict = {}
    pr_data: dict = {}
    calibrators: dict = {}

    for name, (search, seconds) in searches.items():
        pipeline = search.best_estimator_
        test_raw = pipeline.predict_proba(X_test)[:, 1]
        oof_raw = _oof_predict(pipeline, X_train, y_train)

        # Isotonic calibration on out-of-fold predictions: class weighting and
        # tree averaging distort probability levels, which would corrupt the
        # expected-value maths in the business case.
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof_raw, y_train)
        oof_prob = np.asarray(calibrator.predict(oof_raw), dtype=float)
        test_prob = np.asarray(calibrator.predict(test_raw), dtype=float)
        calibrators[name] = calibrator

        sweep = _threshold_sweep(y_train, oof_prob, value_train, offer_total)
        f1_threshold = float(sweep.loc[sweep["f1"].idxmax(), "threshold"])
        cost_threshold = float(sweep.loc[sweep["expected_cost"].idxmin(), "threshold"])

        metrics_05 = _classification_metrics(y_test, test_prob, 0.5, value_test, offer_total)
        metrics_f1 = _classification_metrics(y_test, test_prob, f1_threshold, value_test, offer_total)
        metrics_cost = _classification_metrics(y_test, test_prob, cost_threshold, value_test, offer_total)

        oof_cost = float(
            sweep.loc[sweep["expected_cost"].idxmin(), "expected_cost"] / len(y_train)
        )

        results[name] = {
            "model": name,
            "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
            "cv_roc_auc": round(float(search.best_score_), 4),
            "cv_folds": CV_FOLDS,
            "fit_seconds": round(seconds, 1),
            "calibration": "isotonic fitted on out-of-fold train predictions",
            "thresholds": {
                "default": 0.5,
                "f1_optimal": round(f1_threshold, 2),
                "cost_optimal": round(cost_threshold, 2),
            },
            "metrics_at_0.5": metrics_05,
            "metrics_at_f1_threshold": metrics_f1,
            "metrics_at_cost_threshold": metrics_cost,
            "oof_cost_per_customer_at_cost_threshold": round(oof_cost, 2),
            "test_cost_per_customer": metrics_cost["cost_per_customer"],
            "test_roc_auc": metrics_05["roc_auc"],
            "test_pr_auc": metrics_05["pr_auc"],
        }
        roc_data[name] = (test_prob, y_test)
        pr_data[name] = (test_prob, y_test)

    # Select on validation (out-of-fold) expected cost, tie-break ROC-AUC.
    best_name = min(results, key=lambda k: (results[k]["oof_cost_per_customer_at_cost_threshold"], -results[k]["test_roc_auc"]))
    best = results[best_name]
    best_pipeline = searches[best_name][0].best_estimator_
    best_calibrator = calibrators[best_name]
    best_threshold = best["thresholds"]["cost_optimal"]

    # ---------------- Charts -------------------------------------------------
    colors = {"Logistic Regression": NAVY, "Random Forest": GREEN, "XGBoost": CORAL}

    # Model comparison at each model's business threshold
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(metrics))
    width = 0.26
    for i, (name, metric_values) in enumerate(results.items()):
        values = [metric_values["metrics_at_cost_threshold"][m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, values, width, label=name, color=colors[name])
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison at each model's business-optimal threshold")
    ax.legend(ncol=3, loc="upper center")
    _save(fig, "18_model_comparison")

    # ROC
    fig, ax = plt.subplots(figsize=(7.4, 6))
    for name, (prob, truth) in roc_data.items():
        fpr, tpr, _ = roc_curve(truth, prob)
        ax.plot(fpr, tpr, color=colors[name], linewidth=2.2, label=f"{name} (AUC {roc_auc_score(truth, prob):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=GREY, linewidth=1.2, label="Random (0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the 1,000 held-out customers")
    ax.legend(loc="lower right")
    _save(fig, "19_roc_curves")

    # Precision-recall
    fig, ax = plt.subplots(figsize=(7.4, 6))
    for name, (prob, truth) in pr_data.items():
        precision, recall, _ = precision_recall_curve(truth, prob)
        ax.plot(recall, precision, color=colors[name], linewidth=2.2, label=f"{name} (AP {average_precision_score(truth, prob):.3f})")
    base = float(np.mean(y_test))
    ax.axhline(base, linestyle="--", color=GREY, label=f"Churn base rate {base:.1%}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves: the class imbalance test")
    ax.legend(loc="upper right")
    _save(fig, "20_precision_recall_curves")

    # Confusion matrices at business threshold
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4))
    for ax, (name, result) in zip(axes, results.items()):
        threshold = result["thresholds"]["cost_optimal"]
        prob = roc_data[name][0]
        pred = (prob >= threshold).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, linewidths=1, linecolor="white", annot_kws={"size": 12, "weight": "bold"})
        ax.set_xticklabels(["Retained", "Churned"])
        ax.set_yticklabels(["Retained", "Churned"], rotation=0)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}\nthreshold {threshold:.2f}")
    _save(fig, "21_confusion_matrices")

    # Threshold trade-off (best model)
    best_prob = roc_data[best_name][0]
    oof = _oof_predict(best_pipeline, X_train, y_train)
    sweep = _threshold_sweep(y_train, oof, value_train, offer_total)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(sweep["threshold"], sweep["f1"], color=NAVY, linewidth=2.2, label="F1 (OOF)")
    ax1.plot(sweep["threshold"], sweep["precision"], color=GREY, linewidth=1.6, label="Precision (OOF)")
    ax1.plot(sweep["threshold"], sweep["recall"], color=GREEN, linewidth=1.8, label="Recall (OOF)")
    ax1.axvline(best_threshold, color=CORAL, linestyle="--", linewidth=1.6, label=f"Chosen {best_threshold:.2f}")
    ax1.axvline(0.5, color=INK, linestyle=":", linewidth=1.2, label="Default 0.50")
    ax1.set_xlabel("Churn-probability threshold")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(sweep["threshold"], sweep["expected_cost"] / len(y_train), color=SAND, linewidth=2.4, label="Expected cost / customer (Rs.)")
    ax2.set_ylabel("Expected cost per customer (Rs.)")
    ax2.grid(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
    ax1.set_title(f"Threshold tuning on out-of-fold data ({best_name})")
    _save(fig, "22_threshold_tradeoff")

    # Calibration
    fig, ax = plt.subplots(figsize=(7, 5.8))
    fraction_pos, mean_pred = calibration_curve(y_test, best_prob, n_bins=8, strategy="quantile")
    ax.plot(mean_pred, fraction_pos, marker="o", color=CORAL, linewidth=2.2, label=best_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color=GREY, label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration of the selected model")
    ax.legend()
    _save(fig, "23_calibration_curve")

    # Permutation importance on the test set
    importance = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )
    imp = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    imp["importance_mean"] = imp["importance_mean"].round(4)
    imp["importance_std"] = imp["importance_std"].round(4)
    imp.to_csv(ARTIFACTS / "permutation_importance.csv", index=False)

    top = imp.head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=CORAL, error_kw={"ecolor": GREY, "capsize": 3})
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title(f"Permutation importance on held-out data ({best_name})")
    _save(fig, "24_permutation_importance")

    # ---------------- Persist -------------------------------------------------
    comparison = pd.DataFrame(
        [
            {
                "model": name,
                "cv_roc_auc": result["cv_roc_auc"],
                "accuracy": result["metrics_at_cost_threshold"]["accuracy"],
                "precision": result["metrics_at_cost_threshold"]["precision"],
                "recall": result["metrics_at_cost_threshold"]["recall"],
                "f1": result["metrics_at_cost_threshold"]["f1"],
                "roc_auc": result["metrics_at_cost_threshold"]["roc_auc"],
                "pr_auc": result["metrics_at_cost_threshold"]["pr_auc"],
                "threshold": result["thresholds"]["cost_optimal"],
                "cost_per_customer": result["test_cost_per_customer"],
            }
            for name, result in results.items()
        ]
    ).sort_values("cost_per_customer")
    comparison.to_csv(ARTIFACTS / "model_comparison.csv", index=False)

    bundle = {
        "pipeline": best_pipeline,
        "calibrator": best_calibrator,
        "threshold": best_threshold,
        "f1_threshold": best["thresholds"]["f1_optimal"],
        "features": list(X_train.columns),
        "numeric_features": list(prepared["X_train"].select_dtypes(include="number").columns),
        "model_name": best_name,
        "metrics": best["metrics_at_cost_threshold"],
        "roc_auc": best["test_roc_auc"],
        "seed": SEED,
        "trained_on": int(len(X_train)),
        "churn_rate_train": round(float(y_train.mean()), 4),
    }

    scored = clean[[ID_COL]].copy()
    scored["churn_probability"] = calibrated_probability(bundle, clean).round(4)
    scored["churn_actual"] = clean[TARGET].astype(int).values
    scored["flagged_at_cost_threshold"] = (scored["churn_probability"] >= best_threshold).astype(int)
    scored.to_csv(ARTIFACTS / "scored_customers.csv", index=False)

    joblib.dump(bundle, MODELS_DIR / "churn_model.joblib", compress=3)

    metrics = {
        "dataset": {
            "rows": int(len(clean)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features_used": len(X_train.columns),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "split": "80/20 stratified, random_state=42",
            "probability_calibration": "isotonic regression on out-of-fold predictions",
        },
        "models": results,
        "best_model": best_name,
        "best_threshold": best_threshold,
        "selection_rule": (
            "Lowest out-of-fold expected business cost per customer, with ROC-AUC as "
            "the tie-breaker. Accuracy alone was not used: it rewards a majority-class "
            "classifier that misses most churners."
        ),
        "business_costs": {
            "false_negative": "lost contribution margin over 12 months for a churner",
            "false_positive": f"offer {RETENTION_OFFER_COST:.0f} + contact {CONTACT_COST:.0f} = {offer_total:.0f} Rs.",
            "avg_12m_customer_value": round(float(value_test.mean()), 0),
        },
        "top_features": imp.head(10).to_dict(orient="records"),
        "comparison_table": comparison.to_dict(orient="records"),
        "model_comparison_csv": str(ARTIFACTS / "model_comparison.csv"),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    from src.data_prep import prepare_data

    prepared = prepare_data()
    result = run_modeling(prepared, prepared["clean"])
    print(json.dumps({k: v for k, v in result.items() if k not in {"models", "comparison_table"}}, indent=2, default=str))
