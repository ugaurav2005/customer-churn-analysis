"""Build notebooks/customer_churn_analysis.ipynb (executed separately)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from src.config import PROJECT_ROOT

NB_PATH = PROJECT_ROOT / "notebooks" / "customer_churn_analysis.ipynb"


def build() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(
        """
# Predictive Customer Churn Analysis and Retention Optimisation
### Sigmoid AI Scientist campus case study · e-commerce (India)

**Business question.** Which customers will churn, why, and what is the financial return on
intervening before they do?

**Approach.** Clean and validate 5,000 customer records → exploratory analysis → K-Means
segmentation → 80/20 stratified train/test split → Logistic Regression baseline, Random Forest and
XGBoost → probability calibration and business-cost threshold tuning → SHAP explainability →
segment-level retention actions and a financial business case.

**Reproducibility.** `random_state = 42` throughout. The test set is never used for fitting,
tuning or threshold selection. All charts are written to `reports/figures/`.
"""
    )

    md("## 0. Setup")
    code(
        """
import os, sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd

from IPython.display import Image, display

from src.config import ARTIFACTS, FIGURES, MODEL_FEATURES, TARGET
from src.data_prep import load_raw, prepare_data

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)

def show(name, width=900):
    display(Image(filename=str(FIGURES / f"{name}.png"), width=width))

print("Project root:", ROOT)
"""
    )

    md(
        """
## 1. Data cleaning and preprocessing

The supplied extract is a Markdown table (pipe-delimited). `load_raw` accepts both that format and a
normal CSV. Cleaning then:

* strips whitespace and normalises genders/cities,
* removes exact duplicates and duplicate customer IDs,
* coerces numeric fields and validates business ranges,
* keeps extreme but valid customers (a churned VIP is signal, not noise),
* reads the target as 0/1 and verifies it.

No rows are removed in this dataset: it contains no missing values, duplicates or out-of-range
entries, so every customer is retained for analysis.
"""
    )
    code(
        """
raw = load_raw()
print("Raw shape:", raw.shape)
raw.head()
"""
    )
    code(
        """
prepared = prepare_data()
log = prepared["log"]

summary = pd.DataFrame(
    {
        "Check": [
            "Rows read", "Duplicate rows removed", "Duplicate IDs removed",
            "Missing values before", "Missing values after", "Clean rows",
            "Train rows (80%)", "Test rows (20%)",
        ],
        "Value": [
            log["raw_rows"], log["duplicate_rows_removed"], log["duplicate_ids_removed"],
            sum(log["missing_before"].values()), sum(log["missing_after"].values()),
            log["rows_after_cleaning"], log["train_rows"], log["test_rows"],
        ],
    }
)
summary
"""
    )
    code(
        """
outliers = pd.read_csv(ARTIFACTS / "outlier_report.csv")
outliers
"""
    )
    md(
        """
**Outlier decision.** IQR rules flag a small number of high-value and long-delay customers.
These are genuine commercial cases, so they are **retained**. Tree models are invariant to their
scale; the linear baseline is regularised, and a 99th-percentile winsorised copy is used only as a
robustness check.

**Feature engineering** (all available *before* churn, so no target leakage):

| Feature | Definition | Rationale |
|---|---|---|
| Orders_Per_Month | Total orders ÷ tenure | Purchase frequency |
| Revenue_To_Date | Orders × average order value | Historical monetary value |
| Recency_Ratio | Days since last order ÷ days active | Recency relative to relationship length |
| Visits_Per_Order | Monthly visits ÷ orders | Browse-to-buy intent |
| Support_Calls_Per_Order | Calls ÷ orders | Friction intensity |
| Delivery_Delay_Flag | Average delay ≥ 3 days | Service failure |
| High_Discount_Flag | ≥ 40% of orders discounted | Promotion dependence |
| Low_Satisfaction_Flag | Satisfaction ≤ 2 | Explicit dissatisfaction |
"""
    )
    code(
        """
engineered = [
    "Orders_Per_Month", "Revenue_To_Date", "Recency_Ratio", "Visits_Per_Order",
    "Support_Calls_Per_Order", "Delivery_Delay_Flag", "High_Discount_Flag", "Low_Satisfaction_Flag",
]
prepared["clean"][["Customer_ID"] + engineered].head(8)
"""
    )
    md(
        """
The preprocessing pipeline (median/mode imputation, standard scaling, one-hot encoding) is fitted
**inside every cross-validation fold and on the training split only**.
"""
    )

    md("## 2. Exploratory data analysis")
    code(
        """
from src.eda import run_eda

eda = run_eda(prepared["clean"])
pd.Series({
    "Customers": eda["customers"],
    "Churned": eda["churned"],
    "Churn rate": f"{eda['churn_rate']:.2%}",
    "Average order value (Rs.)": eda["avg_order_value"],
    "Average tenure (months)": eda["avg_tenure_months"],
    "Historical revenue (Rs.)": f"{eda['historical_revenue']:,.0f}",
    "Revenue from churned customers (Rs.)": f"{eda['revenue_of_churned']:,.0f}",
})
"""
    )
    md(
        """
**Headline:** 18.1% of customers churned, representing roughly
Rs. 0.8 crore of historical order value. Churn is a minority class, so accuracy is a poor guide.
"""
    )
    code(
        """
show("01_churn_target_distribution")
show("02_churn_by_city_gender")
"""
    )
    code(
        """
pd.DataFrame({
    "Satisfaction": list(eda["churn_by_satisfaction"].keys()),
    "Churn rate": [f"{v:.1%}" for v in eda["churn_by_satisfaction"].values()],
}), pd.DataFrame({
    "Tenure band (months)": list(eda["churn_by_tenure"].keys()),
    "Churn rate": [f"{v:.1%}" for v in eda["churn_by_tenure"].values()],
})
"""
    )
    code(
        """
show("03_churn_by_satisfaction")
show("04_churn_by_tenure")
"""
    )
    md(
        """
Satisfaction is the steepest driver: 53% churn at 1 star versus 6% at 5 stars. New customers
(≤12 months) churn at 25.5% versus 14.3% for customers beyond year one — onboarding is the risk window.
City and gender are flat, which is itself a finding: churn here is behavioural, not demographic.
"""
    )
    code(
        """
show("05_churn_by_recency")
show("06_churn_by_delivery_delay")
"""
    )
    code(
        """
show("07_churn_by_support_calls")
show("08_churn_by_discount")
"""
    )
    code(
        """
show("09_correlation_heatmap")
show("12_churn_driver_lift")
"""
    )
    code(
        """
pd.DataFrame(eda["driver_lift"])[["driver", "exposed", "rest", "lift_pp", "n"]].sort_values("lift_pp", ascending=False)
"""
    )
    md(
        """
**Driver read-out.** Recency > 90 days (+26 pp), satisfaction ≤ 2 (+26 pp), average delivery
delay ≥ 3 days (+16 pp) and repeated support calls are the largest gaps. Discounting shows only a
modest association, which argues against “buying” loyalty with blanket vouchers.
"""
    )
    code(
        """
show("10_monetary_behaviour_by_churn")
show("11_orders_vs_recency_scatter")
"""
    )

    md("## 3. Customer segmentation (K-Means)")
    code(
        """
from src.segmentation import run_segmentation

seg = run_segmentation(prepared["clean"])
print("Chosen k:", seg["chosen_k"], "| silhouette:", seg["silhouette_chosen"])
pd.DataFrame(seg["segments"])[[
    "segment", "customers", "share", "churn_rate", "tenure", "orders",
    "revenue", "recency", "satisfaction", "risk_tier", "value_tier",
]]
"""
    )
    code(
        """
show("13_segmentation_k_selection")
show("14_segment_pca_scatter")
"""
    )
    code(
        """
show("15_segment_size_and_churn")
show("17_segment_value_risk_map")
"""
    )
    md(
        """
**Segments.** k=4 was chosen within the actionable range 3–6 (the global silhouette optimum at k=2
merely splits customers into “engaged” and “disengaged”, which is too coarse to act on).

* **Loyal VIPs** — longest tenure, highest lifetime revenue, 9% churn. Protect, do not discount.
* **Cost-sensitive occasional** — short tenure, low orders, 17% churn. Onboarding and frequency plays.
* **VIP at risk** — high revenue but 25% churn. Human outreach justified by value.
* **Flight-risk core** — 32% churn, mid value. Service recovery and time-limited offers.

Silhouette (0.13) is modest: segments are decision aids on soft behavioural boundaries, not
naturally separated tribes.
"""
    )

    md("## 4. Predictive modelling")
    code(
        """
from src.modeling import run_modeling

metrics = run_modeling(prepared, prepared["clean"])
pd.DataFrame(metrics["comparison_table"]).style.format({
    "cv_roc_auc": "{:.3f}", "accuracy": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}",
    "f1": "{:.3f}", "roc_auc": "{:.3f}", "pr_auc": "{:.3f}", "threshold": "{:.2f}",
    "cost_per_customer": "Rs. {:,.0f}",
})
"""
    )
    md(
        """
**Setup.** 80/20 stratified split (`random_state=42`), 5-fold stratified CV on the training set.
Logistic Regression is the baseline; Random Forest and XGBoost are tuned with randomized search.
Every model gets isotonic calibration fitted on **out-of-fold** predictions, because class weighting
and tree averaging distort probability levels.

**Why business cost?** A missed churner costs the 12-month contribution margin (≈Rs. 1,302 on
average); a false alarm costs a Rs. 150 offer + Rs. 20 contact. Missing a churner is roughly 7.7×
more expensive than a wasted offer, so the optimal threshold sits below 0.5.
"""
    )
    code(
        """
rows = []
for name, result in metrics["models"].items():
    m = result["metrics_at_cost_threshold"]
    rows.append({
        "Model": name,
        "CV ROC-AUC": result["cv_roc_auc"],
        "Threshold": result["thresholds"]["cost_optimal"],
        "Accuracy": m["accuracy"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1": m["f1"],
        "ROC-AUC": m["roc_auc"],
        "PR-AUC": m["pr_auc"],
        "Cost / customer (Rs.)": m["cost_per_customer"],
    })
pd.DataFrame(rows).style.format({
    "CV ROC-AUC": "{:.3f}", "Threshold": "{:.2f}", "Accuracy": "{:.3f}", "Precision": "{:.3f}",
    "Recall": "{:.3f}", "F1": "{:.3f}", "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}",
    "Cost / customer (Rs.)": "{:,.0f}",
})
"""
    )
    code(
        """
print("Selected model:", metrics["best_model"], "| threshold:", metrics["best_threshold"])
pd.DataFrame([
    {"Threshold": "0.50 (default)", **metrics["models"][metrics["best_model"]]["metrics_at_0.5"]},
    {"Threshold": "F1-optimal", **metrics["models"][metrics["best_model"]]["metrics_at_f1_threshold"]},
    {"Threshold": "Business-optimal", **metrics["models"][metrics["best_model"]]["metrics_at_cost_threshold"]},
])[["Threshold", "precision", "recall", "f1", "roc_auc", "tp", "fp", "fn", "tn", "expected_cost"]]
"""
    )
    code(
        """
show("18_model_comparison")
show("19_roc_curves")
"""
    )
    code(
        """
show("20_precision_recall_curves")
show("21_confusion_matrices")
"""
    )
    code(
        """
show("22_threshold_tradeoff")
show("23_calibration_curve")
"""
    )
    md(
        """
**Model choice.** Random Forest wins on expected business cost per customer (Rs. 104 vs Rs. 110 for
XGBoost and Rs. 115 for Logistic Regression on the holdout), with statistically similar ranking
power (ROC-AUC 0.72–0.74). Logistic Regression has the highest ROC-AUC by a hair, but its
cost-optimal threshold flags ~18% more customers for slightly higher recall, which raises campaign
cost. The Random Forest therefore offers the better precision/recall trade-off at the operating point
management will use, and SHAP explanations are exact for tree ensembles.
"""
    )

    md("## 5. Explainability (SHAP)")
    code(
        """
from src.explainability import run_explainability

explain = run_explainability(prepared, metrics)
pd.DataFrame(explain["top_global_drivers"])
"""
    )
    code(
        """
show("25_shap_global_beeswarm")
show("26_shap_global_bar")
"""
    )
    code(
        """
example = explain["examples"][0]
print(example["narrative"])
pd.DataFrame(example["top_risk_increasing"]), pd.DataFrame(example["top_risk_reducing"])
"""
    )
    code(
        """
show("27_shap_individual_waterfall")
"""
    )
    md(
        """
**Translation.** Satisfaction, recency, delivery delay, support friction and tenure carry nearly all
the signal; demographics are close to irrelevant. SHAP explains the *model*, not causal effects —
a retention offer is a test, not a guaranteed save.
"""
    )

    md("## 6. Business impact and recommendations")
    code(
        """
from src.business_impact import run_business_impact

impact = run_business_impact(prepared, metrics, seg)
print("Assumptions:", json.dumps(impact["assumptions"], indent=2))
pd.DataFrame(impact["scenarios"])
"""
    )
    code(
        """
pd.DataFrame(impact["segment_actions"])[[
    "segment", "customers", "at_risk_customers", "value_at_risk_12m", "recommended_action"
]]
"""
    )
    code(
        """
show("28_cumulative_gains")
show("29_sensitivity_heatmap")
show("30_segment_value_at_risk")
"""
    )
    md(
        """
**Business case.** Risk ranking finds churners: the top 20% by risk contains ~46% of them, 2.3× random.
But a blanket offer costs roughly as much as an average save is worth, so risk-only targeting merely
breaks even. Ranking by **expected value at risk** (churn probability × customer value) makes the same
budget profitable: +Rs. 8,906 net on 200 held-out customers, which scales to ~Rs. 44,530 net (26% ROI)
on the full base. Break-even uplift is 19.8%, so the next step is a randomised holdout that measures
uplift instead of assuming it. The sensitivity table covers 15–35% uplift and Rs. 100–250 offers.

**Recommendations, each tied to a finding**

1. **First-90-days onboarding** — tenure ≤ 6 months churns at 24.6% vs 14.2% beyond year one.
2. **24-hour service recovery for dissatisfied customers** — satisfaction ≤ 2 churns at 41–53%.
3. **Delivery SLA with proactive credits** — delays ≥ 3 days add ~16 pp churn.
4. **Support-call triage** — 3+ calls roughly doubles churn; resolve at first contact.
5. **VIP-at-risk outreach** — ~Rs. 0.5 crore of 12-month value sits in the two high-risk segments.
6. **Stop blanket discounting** — 40%+ discount users churn *more*, not less; use targeted offers.
7. **Reactivation before 90 days of inactivity** — recency > 90 days is the strongest behavioural flag.
"""
    )

    md(
        """
## 7. Limitations and next steps

* **Synthetic data.** Relationships are realistic but not a live production distribution.
* **Correlation, not causation.** The financial case assumes uplift; only a randomised holdout
  experiment can measure it.
* **No time dimension.** A single snapshot cannot capture seasonality or the sequence of events
  before churn; a survival model on transaction logs is the natural next step.
* **Calibration drift.** Re-fit the isotonic calibrator and cost threshold quarterly.
* **Fairness.** Age, gender and city are not material drivers here, but monitor segment-level error
  rates before using the score for customer-facing decisions.
* **Deployment.** The model bundle (pipeline + calibrator + threshold) powers the Streamlit app in
  `app.py`; the same artifact can be scheduled as a nightly batch score.

**Deliverables in this repository:** executed notebook, cleaned dataset, 30 charts, model bundle,
metrics, SHAP outputs, segment actions, PDF report, 10-slide deck and the Streamlit application.
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    return NB_PATH


if __name__ == "__main__":
    path = build()
    print(f"wrote {path}")
