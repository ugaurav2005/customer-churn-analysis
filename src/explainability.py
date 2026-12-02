"""Model explainability with SHAP: global drivers and individual reason codes."""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import ARTIFACTS, FIG_DPI, FIGURES, ID_COL, MODELS_DIR, SEED, TARGET
from src.scoring import calibrated_probability

NAVY = "#1f3b73"
CORAL = "#e07a5f"
GREEN = "#81b29a"
GREY = "#8d99ae"
INK = "#2b2d42"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)


def _pretty(name: str) -> str:
    return name.split("__", 1)[-1].replace("_", " ")


def _values_and_base(sv) -> tuple[np.ndarray, float]:
    values = np.asarray(sv.values, dtype=float)
    if values.ndim == 3:  # Random Forest returns one matrix per class
        values = values[:, :, 1]
    base = np.asarray(sv.base_values, dtype=float)
    if base.ndim == 2:
        base = base[:, 1]
    return values, float(np.mean(base))


def _display_values(names, transformed_row, raw_row) -> list:
    """Show raw feature values (not standardised ones) in reason codes."""
    shown = []
    for index, name in enumerate(names):
        base_name = name.split("__", 1)[-1]
        value = raw_row[base_name] if base_name in raw_row.index else transformed_row[index]
        shown.append(float(value))
    return shown


def _explain_customer(values, base, row, display_row, names, probability, customer_id, threshold) -> dict:
    contributions = values
    pairs = [
        {
            "feature": _pretty(name),
            "value": round(float(shown), 3) if shown == shown else None,
            "impact": round(float(contribution), 4),
        }
        for name, shown, contribution in zip(names, display_row, contributions)
    ]
    pairs.sort(key=lambda item: item["impact"])
    pushes = [p for p in reversed(pairs) if p["impact"] > 0][:3]
    holds = [p for p in pairs if p["impact"] < 0][:3]
    return {
        "customer_id": customer_id,
        "churn_probability": round(float(probability), 4),
        "threshold": threshold,
        "decision": "retention offer" if probability >= threshold else "no action",
        "base_log_odds_value": round(base, 4),
        "top_risk_increasing": pushes,
        "top_risk_reducing": holds,
        "narrative": (
            f"Customer {customer_id} has a {probability:.0%} churn probability. "
            + "The strongest risk signals are "
            + ", ".join(f"{p['feature']} = {p['value']}" for p in pushes)
            + ". The main protective signals are "
            + ", ".join(f"{p['feature']} = {p['value']}" for p in holds)
            + "."
        ),
    }


def run_explainability(prepared: dict, metrics: dict) -> dict:
    bundle = joblib.load(MODELS_DIR / "churn_model.joblib")
    pipeline = bundle["pipeline"]
    model_name = bundle["model_name"]
    threshold = float(bundle["threshold"])

    X_test, y_test = prepared["X_test"], prepared["y_test"]
    preprocessor = pipeline.named_steps["prep"]
    estimator = pipeline.named_steps["clf"]

    X_transformed = preprocessor.transform(X_test)
    names = list(preprocessor.get_feature_names_out())
    probabilities = calibrated_probability(bundle, X_test)

    if isinstance(estimator, (RandomForestClassifier, XGBClassifier)):
        explainer = shap.TreeExplainer(estimator)
    else:
        explainer = shap.LinearExplainer(estimator, X_transformed)
    shap_values = explainer(X_transformed)
    values, base = _values_and_base(shap_values)

    # 25. Global beeswarm -----------------------------------------------------
    sample = min(1200, len(X_transformed))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_transformed), size=sample, replace=False)
    plt.figure(figsize=(10.5, 6.6))
    shap.summary_plot(values[idx], X_transformed[idx], feature_names=[_pretty(n) for n in names], show=False, max_display=12)
    fig = plt.gcf()
    fig.suptitle(f"SHAP global explanation ({model_name})", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(FIGURES / "25_shap_global_beeswarm.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # 26. Global importance bar ----------------------------------------------
    importance = (
        pd.DataFrame({"feature": [_pretty(n) for n in names], "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["share"] = (importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()).round(4)
    importance["mean_abs_shap"] = importance["mean_abs_shap"].round(4)
    importance.to_csv(ARTIFACTS / "shap_global_importance.csv", index=False)

    top = importance.head(12).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.barh(top["feature"], top["mean_abs_shap"], color=CORAL)
    for i, row in enumerate(top.itertuples()):
        ax.annotate(f" {row.share:.1%}", (row.mean_abs_shap, i), va="center", fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value| (impact on churn log-odds)")
    ax.set_title("What drives churn predictions, in business terms")
    ax.margins(x=0.16)
    fig.tight_layout()
    fig.savefig(FIGURES / "26_shap_global_bar.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # 27. Individual explanation ---------------------------------------------
    highest = int(np.argmax(probabilities))
    explanation = shap.Explanation(
        values=values[highest],
        base_values=base,
        data=X_transformed[highest],
        feature_names=[_pretty(n) for n in names],
    )
    plt.figure(figsize=(10.5, 6.2))
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.suptitle("Why one specific customer is flagged as high risk", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(FIGURES / "27_shap_individual_waterfall.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # Example explanations for the app ---------------------------------------
    test_index = list(X_test.index)
    examples = []
    chosen = [highest]
    # add a representative low-risk customer
    chosen.append(int(np.argmin(probabilities)))
    for row_idx in chosen:
        display_row = _display_values(names, X_transformed[row_idx], X_test.iloc[row_idx])
        examples.append(
            _explain_customer(
                values[row_idx],
                base,
                X_transformed[row_idx],
                display_row,
                names,
                probabilities[row_idx],
                str(prepared["clean"].loc[test_index[row_idx], ID_COL]),
                threshold,
            )
        )

    summary = {
        "model": model_name,
        "method": "SHAP TreeExplainer" if isinstance(estimator, (RandomForestClassifier, XGBClassifier)) else "SHAP LinearExplainer",
        "top_global_drivers": importance.head(10).to_dict(orient="records"),
        "base_value_mean_log_odds": round(base, 4),
        "examples": examples,
        "interpretation_note": (
            "SHAP values are additive on the model's log-odds scale; they explain the model, "
            "not causal effects. Correlated features (e.g. tenure and orders) share credit."
        ),
    }
    (ARTIFACTS / "explainability_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    from src.data_prep import prepare_data

    prepared = prepare_data()
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps(run_explainability(prepared, metrics), indent=2, default=str)[:4000])
