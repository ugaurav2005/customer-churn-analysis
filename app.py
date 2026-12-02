"""Streamlit app: Customer Churn Intelligence for an Indian e-commerce business.

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.scoring import calibrated_probability

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
MODELS = ARTIFACTS / "models"

NAVY = "#1f3b73"
CORAL = "#e07a5f"
GREEN = "#81b29a"
SAND = "#f2cc8f"
GREY = "#8d99ae"

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1250px;}
      html, body, [class*="css"] {font-family: 'Segoe UI', 'Inter', system-ui, sans-serif;}
      h1, h2, h3 {letter-spacing: -0.2px;}
      [data-testid="stMetric"] {
          background: #ffffff; border: 1px solid #e6e9ef; border-radius: 12px;
          padding: 14px 16px; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
      }
      [data-testid="stMetricLabel"] {color: #5b6472;}
      .hero {
          background: linear-gradient(120deg, #1f3b73 0%, #2f5597 60%, #3d6bb3 100%);
          color: white; padding: 26px 30px; border-radius: 16px; margin-bottom: 18px;
      }
      .hero h1 {color: white; font-size: 2.0rem; margin: 0 0 6px 0;}
      .hero p {color: #dbe4f5; margin: 0; font-size: 0.98rem;}
      .pill {display:inline-block; background:rgba(255,255,255,0.16); border-radius:999px;
             padding:4px 12px; margin-right:8px; font-size:0.8rem; color:#eef2fb;}
      .insight {background:#f7f9fc; border-left: 4px solid #e07a5f; padding: 12px 16px;
                border-radius: 8px; color:#2b2d42; font-size:0.95rem;}
      .small {color:#6b7280; font-size:0.85rem;}
      div[data-testid="stSidebarNav"] {display:none;}
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_artifacts() -> None:
    required = [
        ARTIFACTS / "metrics.json",
        ARTIFACTS / "business_impact.json",
        ARTIFACTS / "segmentation_summary.json",
        MODELS / "churn_model.joblib",
        DATA / "customers_clean.csv",
    ]
    if all(path.exists() for path in required):
        return
    with st.spinner("First run: cleaning data, training models and building artifacts (about 3 minutes)..."):
        from src.run_pipeline import main as run_pipeline

        run_pipeline()
    st.cache_data.clear()
    st.cache_resource.clear()


ensure_artifacts()


@st.cache_data(show_spinner=False)
def read_json(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / path)


@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(MODELS / "churn_model.joblib")


@st.cache_resource(show_spinner=False)
def get_shap_explainer(model_name: str):
    bundle = load_bundle()
    pipeline = bundle["pipeline"]
    pre = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, (RandomForestClassifier, XGBClassifier)):
        return shap.TreeExplainer(clf), pre, "tree"
    background = read_csv("data/processed/train.csv").drop(columns=["Customer_ID", "Churn"]).head(300)
    return shap.LinearExplainer(clf, pre.transform(background)), pre, "linear"


def figure(name: str):
    path = FIGURES / f"{name}.png"
    return path if path.exists() else None


def currency(value: float) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "-"
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:.2f} L"
    return f"₹{value:,.0f}"


metrics = read_json("metrics.json")
business = read_json("business_impact.json")
segmentation = read_json("segmentation_summary.json")
explain = read_json("explainability_summary.json")
eda = read_json("eda_summary.json")
prep_log = read_json("preprocessing_log.json")
bundle = load_bundle()
scored = read_csv("artifacts/scored_customers.csv")
test = read_csv("data/processed/test.csv")
comparison = read_csv("artifacts/model_comparison.csv")
segment_profiles = read_csv("artifacts/segment_profiles.csv")
segment_actions = pd.read_csv(ARTIFACTS / "segment_actions.csv")
clean = read_csv("data/processed/customers_clean.csv")

best_name = metrics["best_model"]
best_metrics = metrics["models"][best_name]["metrics_at_cost_threshold"]
threshold = metrics["best_threshold"]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📉 Churn Intelligence")
    st.caption("E-commerce retention analytics · Sigmoid case study")
    st.metric("Customers scored", f"{len(scored):,}")
    st.metric("Observed churn rate", f"{eda['churn_rate']:.1%}")
    st.markdown(
        "<div style='font-size:0.8rem;color:#5b6472'>Selected model</div>"
        f"<div style='font-size:1.25rem;font-weight:600;color:#2b2d42;margin:2px 0 14px 0'>{best_name}</div>",
        unsafe_allow_html=True,
    )
    st.metric("ROC-AUC (holdout)", f"{best_metrics['roc_auc']:.3f}")
    st.divider()
    st.markdown("**Deployed threshold**")
    st.caption(f"Churn probability ≥ {threshold:.2f} triggers a retention action.")
    st.divider()
    st.caption(
        "Data: 5,000 synthetic customers, 80/20 stratified split (seed 42). "
        "Model, figures and metrics are committed to the repository."
    )
    st.markdown("[GitHub repository](https://github.com/ugaurav2005/customer-churn-analysis)")

st.markdown(
    f"""
    <div class="hero">
      <div style="margin-bottom:10px">
        <span class="pill">Binary classification</span>
        <span class="pill">{best_name}</span>
        <span class="pill">ROC-AUC {best_metrics['roc_auc']:.3f}</span>
      </div>
      <h1>Customer Churn Intelligence</h1>
      <p>Who will leave, why, what each segment is worth, and what retention actually returns.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "Summary",
        "EDA",
        "Segments",
        "Model",
        "Score customer",
        "Explainability",
        "Business impact",
        "Data & method",
    ]
)

# ---------------------------------------------------------------------------
# 1. Executive summary
# ---------------------------------------------------------------------------
with tabs[0]:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers analysed", f"{eda['customers']:,}")
    col2.metric("Churn rate", f"{eda['churn_rate']:.1%}")
    col3.metric("12-month value at risk", currency(business["full_base_planning"]["value_at_risk_total"]))
    col4.metric("Net campaign benefit", currency(business["full_base_planning"]["net_benefit"]), f"ROI {business['full_base_planning']['roi'] * 100:.0f}%")
    st.caption(
        f"{eda['churned']:,} customers churned (an {eda['churn_rate']:.1%} minority class). Value at risk is the "
        "12-month contribution margin of predicted churners; net benefit is the value-weighted top-20% campaign."
    )

    st.markdown("#### What the data says")
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown(
            f"""
            <div class="insight">
            <b>Satisfaction and recency dominate.</b> Customers rating 1–2 churn at
            {eda['churn_by_satisfaction']['1']:.0%}–{eda['churn_by_satisfaction']['2']:.0%},
            versus {eda['churn_by_satisfaction']['5']:.0%} for a 5-star rating. Customers inactive for
            90+ days churn at {eda['churn_by_recency']['90+']:.0%}. Delivery delays and repeated support
            calls add risk on top; city and gender barely matter.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        top = explain["top_global_drivers"][:5]
        st.markdown("**Top SHAP drivers**")
        st.dataframe(
            pd.DataFrame(top)[["feature", "mean_abs_shap", "share"]].rename(
                columns={"feature": "Driver", "mean_abs_shap": "Mean |SHAP|", "share": "Share of impact"}
            ),
            hide_index=True,
        )
    with right:
        f = figure("28_cumulative_gains")
        if f:
            st.image(str(f), caption="Top 20% of customers by risk captures most churners.", width="stretch")
        st.caption(
            f"Top 20% captures {business['holdout']['capture_at_top_20pct']:.0%} of churners "
            f"({business['holdout']['lift_vs_random_top_20pct']:.1f}x random targeting)."
        )

    st.markdown("#### Three moves management can fund this quarter")
    rec_cols = st.columns(3)
    cards = [
        ("Fix the first 90 days", "New customers churn at 24.6% vs 14.2% after year one.", "Onboarding + first-delivery SLA"),
        ("Close the satisfaction gap", "1–2 star customers are ~6x more likely to churn.", "Service recovery within 24h"),
        ("Protect VIPs at risk", f"{business['segment_actions'][0]['at_risk_customers']:,} high-value customers flagged.", "Human outreach, not discounts"),
    ]
    for col, (title, body, action) in zip(rec_cols, cards):
        with col:
            st.markdown(f"**{title}**")
            st.caption(body)
            st.markdown(f"`{action}`")

# ---------------------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown("#### Exploratory analysis")
    st.caption(
        "Churn rate is compared across segments; annotations show the rate and the number of customers. "
        "Charts are generated by `src/eda.py` and stored in `reports/figures/`."
    )
    charts = {
        "01_churn_target_distribution": "Churn is a minority class: accuracy alone would be misleading.",
        "02_churn_by_city_gender": "Geography and gender show no material churn difference.",
        "03_churn_by_satisfaction": "Satisfaction has the steepest, most monotonic relationship with churn.",
        "04_churn_by_tenure": "The first year is the highest-risk window; loyalty compounds.",
        "05_churn_by_recency": "Recency is the strongest behavioural warning signal.",
        "06_churn_by_delivery_delay": "Delays above 3 days roughly double churn risk.",
        "07_churn_by_support_calls": "Repeated support contacts signal unresolved problems.",
        "08_churn_by_discount": "Heavy discount use links to slightly higher churn, not lower.",
        "09_correlation_heatmap": "No severe multicollinearity; |r| stays below 0.45.",
        "10_monetary_behaviour_by_churn": "Churners have placed fewer orders but similar basket sizes.",
        "11_orders_vs_recency_scatter": "Churned customers cluster in the high-recency / low-orders corner.",
        "12_churn_driver_lift": "Exposed-vs-rest comparison in business language.",
    }
    choice = st.selectbox("Chart", list(charts), format_func=lambda key: key.replace("_", " ").title())
    f = figure(choice)
    if f:
        st.image(str(f), width="stretch")
    st.markdown(f"<div class='insight'>{charts[choice]}</div>", unsafe_allow_html=True)

    st.markdown("##### Churn rate by driver")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Satisfaction score**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Satisfaction": list(eda["churn_by_satisfaction"].keys()),
                    "Churn rate": [f"{v:.1%}" for v in eda["churn_by_satisfaction"].values()],
                }
            ),
            hide_index=True,
        )
        st.markdown("**Tenure (months)**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Tenure band": list(eda["churn_by_tenure"].keys()),
                    "Churn rate": [f"{v:.1%}" for v in eda["churn_by_tenure"].values()],
                }
            ),
            hide_index=True,
        )
    with col_b:
        st.markdown("**Recency (days since last order)**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Recency band": list(eda["churn_by_recency"].keys()),
                    "Churn rate": [f"{v:.1%}" for v in eda["churn_by_recency"].values()],
                }
            ),
            hide_index=True,
        )
        st.markdown("**Support calls**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Calls": list(eda["churn_by_support_calls"].keys()),
                    "Churn rate": [f"{v:.1%}" for v in eda["churn_by_support_calls"].values()],
                }
            ),
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# 3. Segments
# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown(f"#### Customer segments (K-Means, k={segmentation['chosen_k']})")
    st.caption(
        f"Silhouette {segmentation['silhouette_chosen']:.3f} on behavioural and value features. "
        "The data has soft boundaries, so segments are decision aids, not natural laws."
    )
    show = segment_profiles[
        ["segment", "customers", "share", "churn_rate", "tenure", "orders", "revenue", "recency", "satisfaction", "discount", "risk_tier", "value_tier"]
    ].rename(
        columns={
            "segment": "Segment",
            "customers": "Customers",
            "share": "Share",
            "churn_rate": "Churn rate",
            "tenure": "Tenure (m)",
            "orders": "Orders",
            "revenue": "Lifetime revenue",
            "recency": "Recency (d)",
            "satisfaction": "Satisfaction",
            "discount": "Discount use %",
            "risk_tier": "Risk tier",
            "value_tier": "Value tier",
        }
    )
    st.dataframe(
        show.style.format(
            {
                "Share": "{:.1%}",
                "Churn rate": "{:.1%}",
                "Tenure (m)": "{:.1f}",
                "Orders": "{:.1f}",
                "Lifetime revenue": "₹{:,.0f}",
                "Recency (d)": "{:.0f}",
                "Satisfaction": "{:.2f}",
                "Discount use %": "{:.0f}",
            }
        ),
        hide_index=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        f = figure("17_segment_value_risk_map")
        if f:
            st.image(str(f), width="stretch")
    with col2:
        f = figure("15_segment_size_and_churn")
        if f:
            st.image(str(f), width="stretch")

    st.markdown("##### Segment-specific retention actions")
    st.dataframe(
        segment_actions[
            ["segment", "customers", "at_risk_customers", "value_at_risk_12m", "recommended_action"]
        ].rename(
            columns={
                "segment": "Segment",
                "customers": "Customers",
                "at_risk_customers": "Flagged at risk",
                "value_at_risk_12m": "12-month value at risk",
                "recommended_action": "Recommended action",
            }
        ).style.format({"12-month value at risk": "₹{:,.0f}"}),
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# 4. Model performance
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown("#### Model performance on the 1,000 held-out customers")
    st.caption(metrics["selection_rule"])
    st.dataframe(
        comparison.rename(
            columns={
                "model": "Model",
                "cv_roc_auc": "CV ROC-AUC",
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "threshold": "Threshold",
                "cost_per_customer": "Cost / customer",
            }
        ).style.format(
            {
                "CV ROC-AUC": "{:.3f}",
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1": "{:.3f}",
                "ROC-AUC": "{:.3f}",
                "PR-AUC": "{:.3f}",
                "Threshold": "{:.2f}",
                "Cost / customer": "₹{:,.0f}",
            }
        ),
        hide_index=True,
    )
    st.markdown(
        f"<div class='insight'>Accuracy is reported for completeness only. With an 18% churn rate, a model "
        f"that predicts “nobody churns” scores 82% accuracy while catching zero churners. Selection is based on "
        f"<b>expected business cost per customer</b>, with ROC-AUC as the tie-breaker.</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        f = figure("19_roc_curves")
        if f:
            st.image(str(f), width="stretch")
    with col2:
        f = figure("20_precision_recall_curves")
        if f:
            st.image(str(f), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        f = figure("21_confusion_matrices")
        if f:
            st.image(str(f), width="stretch")
    with col2:
        f = figure("22_threshold_tradeoff")
        if f:
            st.image(str(f), width="stretch")

    st.markdown("##### Threshold what-if (holdout data)")
    test_scored = scored[scored["Customer_ID"].isin(test["Customer_ID"])].copy()
    y_true = test_scored["churn_actual"].to_numpy()
    prob = test_scored["churn_probability"].to_numpy()
    chosen = st.slider("Churn-probability threshold", 0.05, 0.90, float(threshold), 0.01)
    pred = (prob >= chosen).astype(int)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{precision_score(y_true, pred, zero_division=0):.3f}")
    c2.metric("Recall", f"{recall_score(y_true, pred, zero_division=0):.3f}")
    c3.metric("F1", f"{f1_score(y_true, pred, zero_division=0):.3f}")
    c4.metric("Customers flagged", f"{pred.sum():,} of {len(pred):,}")
    st.caption(
        f"Deployed threshold {threshold:.2f} targets {best_metrics['targeted']:,} of 1,000 holdout customers "
        f"and catches {best_metrics['tp']} of {best_metrics['tp'] + best_metrics['fn']} churners."
    )

    f = figure("23_calibration_curve")
    if f:
        st.image(str(f), caption="Predicted probabilities track observed churn, so threshold economics are meaningful.", width="stretch")

# ---------------------------------------------------------------------------
# 5. Score a customer
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown("#### Score a single customer")
    st.caption("Defaults are the dataset medians. The score uses the same features and preprocessing as training.")

    medians = clean[["Age", "Tenure_Months", "Total_Orders", "Avg_Order_Value", "Days_Since_Last_Order", "Discount_Usage_Pct", "Website_Visits_Per_Month", "Customer_Support_Calls", "Avg_Delivery_Delay_Days", "Satisfaction_Score"]].median()

    with st.form("score_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 100, int(medians["Age"]))
            tenure = st.number_input("Tenure (months)", 0, 120, int(medians["Tenure_Months"]))
            orders = st.number_input("Total orders", 0, 200, int(medians["Total_Orders"]))
            aov = st.number_input("Average order value (₹)", 100.0, 5000.0, float(round(medians["Avg_Order_Value"], 2)), step=25.0)
        with c2:
            recency = st.number_input("Days since last order", 0, 365, int(medians["Days_Since_Last_Order"]))
            discount = st.slider("Share of orders using a discount (%)", 0, 100, int(medians["Discount_Usage_Pct"]))
            visits = st.number_input("Website visits / month", 0, 60, int(medians["Website_Visits_Per_Month"]))
            calls = st.number_input("Support calls", 0, 20, int(medians["Customer_Support_Calls"]))
        with c3:
            delay = st.number_input("Average delivery delay (days)", 0.0, 30.0, float(round(medians["Avg_Delivery_Delay_Days"], 1)), step=0.1)
            satisfaction = st.slider("Satisfaction score", 1, 5, int(medians["Satisfaction_Score"]))
            gender = st.selectbox("Gender", ["Female", "Male"])
            city = st.selectbox("City", sorted(clean["City"].dropna().unique()))
        submitted = st.form_submit_button("Score churn risk", type="primary")

    if submitted:
        from src.data_prep import engineer_features
        from src.economics import customer_value

        raw = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Gender": gender,
                    "City": city,
                    "Tenure_Months": tenure,
                    "Total_Orders": orders,
                    "Avg_Order_Value": aov,
                    "Days_Since_Last_Order": recency,
                    "Discount_Usage_Pct": discount,
                    "Website_Visits_Per_Month": visits,
                    "Customer_Support_Calls": calls,
                    "Avg_Delivery_Delay_Days": delay,
                    "Satisfaction_Score": satisfaction,
                }
            ]
        )
        raw = engineer_features(raw)
        row = raw[bundle["features"]].copy()
        numeric_cols = [c for c in bundle["features"] if c not in ("Gender", "City")]
        row[numeric_cols] = row[numeric_cols].astype(float)

        probability = float(calibrated_probability(bundle, row)[0])
        value = float(customer_value(raw).iloc[0])
        risk = "High" if probability >= threshold else ("Medium" if probability >= threshold / 2 else "Low")
        d1, d2, d3 = st.columns(3)
        d1.metric("Churn probability", f"{probability:.1%}")
        d2.metric("Risk band", risk)
        d3.metric("12-month customer value", currency(value))
        st.progress(min(probability, 1.0), text=f"Deployed threshold: {threshold:.2f}")

        if probability >= threshold:
            st.warning("At risk: trigger the retention play for this segment before the next purchase cycle.")
        else:
            st.success("Not flagged: keep the customer in low-cost automated engagement.")

# ---------------------------------------------------------------------------
# 6. Explainability
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown("#### Why the model makes its calls")
    st.caption(explain["method"] + " · " + explain["interpretation_note"])
    col1, col2 = st.columns([1.2, 1])
    with col1:
        f = figure("25_shap_global_beeswarm")
        if f:
            st.image(str(f), width="stretch")
    with col2:
        f = figure("26_shap_global_bar")
        if f:
            st.image(str(f), width="stretch")

    st.markdown("##### Global drivers")
    st.dataframe(
        pd.DataFrame(explain["top_global_drivers"])[["feature", "mean_abs_shap", "share"]].rename(
            columns={"feature": "Feature", "mean_abs_shap": "Mean |SHAP|", "share": "Share"}
        ).style.format({"Mean |SHAP|": "{:.3f}", "Share": "{:.1%}"}),
        hide_index=True,
    )

    example = explain["examples"][0]
    st.markdown(f"##### Example: customer `{example['customer_id']}`")
    st.markdown(f"<div class='insight'>{example['narrative']}</div>", unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Risk-increasing signals**")
        st.dataframe(pd.DataFrame(example["top_risk_increasing"]), hide_index=True)
    with e2:
        st.markdown("**Protective signals**")
        st.dataframe(pd.DataFrame(example["top_risk_reducing"]), hide_index=True)
    f = figure("27_shap_individual_waterfall")
    if f:
        st.image(str(f), width="stretch")

# ---------------------------------------------------------------------------
# 7. Business impact
# ---------------------------------------------------------------------------
with tabs[6]:
    st.markdown("#### The retention business case")
    assumptions = business["assumptions"]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Avg 12-month value", currency(assumptions["average_12m_customer_value"]))
    a2.metric("Cost per targeted customer", currency(assumptions["total_cost_per_targeted_customer"]))
    a3.metric("Assumed retention uplift", f"{assumptions['assumed_retention_uplift']:.0%}")
    a4.metric("Contribution margin", f"{assumptions['gross_margin_on_orders']:.0%}")

    st.markdown(
        f"<div class='insight'>Ranking by <b>expected value at risk</b> (churn probability × customer value) and "
        f"targeting the top 20% (≈{business['full_base_planning']['targeted_customers']:,} customers) returns "
        f"<b>{currency(business['full_base_planning']['net_benefit'])}</b> net of campaign cost "
        f"(ROI {business['full_base_planning']['roi'] * 100:.0f}%). Ranking by risk alone only breaks even "
        f"({currency(business['holdout']['top_20pct_risk']['net_benefit'])} on the holdout): the offer costs about as much "
        f"as the average save is worth. Break-even uplift is {business['full_base_planning']['break_even_uplift']:.0%}.</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        f = figure("28_cumulative_gains")
        if f:
            st.image(str(f), width="stretch")
    with col2:
        f = figure("29_sensitivity_heatmap")
        if f:
            st.image(str(f), width="stretch")

    st.markdown("##### Scenario comparison")
    scale = business["full_base_planning"]["scale_factor"]
    scenario = pd.DataFrame(
        [
            {
                "Scenario": row["Scenario"],
                "Targeted (holdout)": row["Targeted"],
                "Expected saves": round(row["Expected saves"], 1),
                "Net benefit (5,000 base)": currency(row["Net benefit"] * scale),
                "ROI": f"{row['ROI'] * 100:.0f}%",
            }
            for row in business["scenarios"]
        ]
    )
    st.dataframe(scenario, hide_index=True)
    st.caption(
        "Economics are estimated on the 1,000 held-out customers, then scaled to 5,000. Uplift is an "
        "assumption; the sensitivity heatmap covers 15%–35% uplift and ₹100–₹250 offers."
    )

    st.markdown("##### Value at risk by segment")
    st.dataframe(
        segment_actions[["segment", "customers", "at_risk_customers", "value_at_risk_12m", "risk_tier", "value_tier"]].rename(
            columns={
                "segment": "Segment",
                "customers": "Customers",
                "at_risk_customers": "At risk",
                "value_at_risk_12m": "12-month value at risk",
                "risk_tier": "Risk",
                "value_tier": "Value",
            }
        ).style.format({"12-month value at risk": "₹{:,.0f}"}),
        hide_index=True,
    )
    st.markdown("##### Recommendations and the finding behind each")
    st.dataframe(
        segment_actions[["segment", "recommended_action"]].rename(
            columns={"segment": "Segment", "recommended_action": "Action"}
        ),
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# 8. Data & method
# ---------------------------------------------------------------------------
with tabs[7]:
    st.markdown("#### Data, cleaning and method")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{prep_log['rows_after_cleaning']:,}")
    c2.metric("Duplicates removed", f"{prep_log['duplicate_rows_removed'] + prep_log['duplicate_ids_removed']:,}")
    c3.metric("Missing values", f"{sum(prep_log['missing_after'].values()):,}")
    c4.metric("Features used", f"{metrics['dataset']['features_used']}")

    with st.expander("Preprocessing log", expanded=False):
        st.json(prep_log)
    with st.expander("Business assumptions", expanded=False):
        st.json(assumptions)

    st.markdown("##### Cleaned dataset preview")
    st.dataframe(clean.head(200), hide_index=True)

    st.download_button(
        "Download cleaned dataset (CSV)",
        data=clean.to_csv(index=False).encode("utf-8"),
        file_name="customers_clean.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download scored customers (CSV)",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="scored_customers.csv",
        mime="text/csv",
    )
    report_path = ROOT / "reports" / "Customer_Churn_Case_Study_Report.pdf"
    if report_path.exists():
        st.download_button(
            "Download case-study report (PDF)",
            data=report_path.read_bytes(),
            file_name="Customer_Churn_Case_Study_Report.pdf",
            mime="application/pdf",
        )

    st.markdown(
        """
        **Method.** Clean → validate → engineer behavioural ratios → 80/20 stratified split →
        preprocessing fitted inside every CV fold → Logistic Regression, Random Forest and XGBoost with
        randomized/grid search → threshold tuned on out-of-fold predictions → SHAP → segment actions → economics.

        **Known limitations.** Synthetic data; correlation is not causation; SHAP explains the model, not the
        world; uplift is assumed rather than measured with an A/B test.
        """
    )
