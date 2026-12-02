"""Build the detailed PDF case-study report from the generated artifacts."""
from __future__ import annotations

import json

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import ARTIFACTS, FIGURES, REPORTS

NAVY = colors.HexColor("#1f3b73")
CORAL = colors.HexColor("#e07a5f")
GREEN = colors.HexColor("#81b29a")
LIGHT = colors.HexColor("#f3f6fb")
GREY = colors.HexColor("#6b7280")
LINE = colors.HexColor("#d8dee9")

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm
CONTENT_W = PAGE_W - 2 * MARGIN

BASE = getSampleStyleSheet()
STYLES = {
    "CoverKicker": ParagraphStyle("CoverKicker", parent=BASE["Normal"], fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#c9d7f0")),
    "CoverTitle": ParagraphStyle("CoverTitle", parent=BASE["Title"], fontName="Helvetica-Bold", fontSize=28, leading=34, textColor=colors.white, spaceAfter=10),
    "CoverSub": ParagraphStyle("CoverSub", parent=BASE["Normal"], fontName="Helvetica", fontSize=12, leading=17, textColor=colors.HexColor("#e3ebf9")),
    "H1": ParagraphStyle("H1", parent=BASE["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=6, spaceAfter=8),
    "H2": ParagraphStyle("H2", parent=BASE["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=NAVY, spaceBefore=10, spaceAfter=5),
    "Body": ParagraphStyle("Body", parent=BASE["BodyText"], fontName="Helvetica", fontSize=9.4, leading=13.2, textColor=colors.HexColor("#2b2d42"), alignment=TA_LEFT, spaceAfter=4),
    "Bullet": ParagraphStyle("Bullet", parent=BASE["BodyText"], fontName="Helvetica", fontSize=9.6, leading=14, leftIndent=12, bulletIndent=3, spaceAfter=3),
    "Small": ParagraphStyle("Small", parent=BASE["BodyText"], fontName="Helvetica", fontSize=8, leading=10.5, textColor=GREY),
    "Caption": ParagraphStyle("Caption", parent=BASE["BodyText"], fontName="Helvetica-Oblique", fontSize=8, leading=10.5, textColor=GREY, spaceBefore=2, spaceAfter=8),
    "Cell": ParagraphStyle("Cell", parent=BASE["BodyText"], fontName="Helvetica", fontSize=7.6, leading=9.4, textColor=colors.HexColor("#2b2d42")),
    "CellHead": ParagraphStyle("CellHead", parent=BASE["BodyText"], fontName="Helvetica-Bold", fontSize=7.6, leading=9.4, textColor=colors.white),
    "Callout": ParagraphStyle("Callout", parent=BASE["BodyText"], fontName="Helvetica", fontSize=9.6, leading=14, textColor=NAVY),
}


def _p(text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, STYLES[style])


def _bullets(items: list[str]) -> list:
    return [Paragraph(item, STYLES["Bullet"], bulletText="•") for item in items]


def _image(name: str, width_cm: float = 12.6, max_height_cm: float = 6.8) -> Image:
    path = FIGURES / f"{name}.png"
    with PILImage.open(path) as img:
        w, h = img.size
    width = width_cm * cm
    height = width * h / w
    if height > max_height_cm * cm:
        height = max_height_cm * cm
        width = height * w / h
    return Image(str(path), width=width, height=height)


def _figure(name: str, caption: str, width_cm: float = 12.6, max_height_cm: float = 6.8):
    return KeepTogether([_image(name, width_cm, max_height_cm), _p(caption, "Caption")])


def _table(df: pd.DataFrame, widths: list[float], font_size: float = 7.6, align_right: list[int] | None = None):
    head = [Paragraph(str(c), STYLES["CellHead"]) for c in df.columns]
    rows = [head]
    for row in df.itertuples(index=False):
        rows.append([Paragraph(str(value), ParagraphStyle("c", parent=STYLES["Cell"], fontSize=font_size, leading=font_size + 1.8)) for value in row])
    table = Table(rows, colWidths=[w * cm for w in widths], repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    table.setStyle(TableStyle(style))
    return table


def _callout(text: str):
    box = Table([[Paragraph(text, STYLES["Callout"])]], colWidths=[CONTENT_W])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef3fb")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.2, CORAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return box


def _inr(value: float) -> str:
    value = float(value)
    sign = "-" if value < 0 else ""
    amount = abs(value)
    if amount >= 1e7:
        return f"{sign}Rs. {amount / 1e7:.2f} crore"
    if amount >= 1e5:
        return f"{sign}Rs. {amount / 1e5:.2f} lakh"
    return f"{sign}Rs. {amount:,.0f}"


def _header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 1.05 * cm, PAGE_W, 1.05 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 7.6)
        canvas.drawString(MARGIN, PAGE_H - 0.72 * cm, "CUSTOMER CHURN ANALYSIS  ·  SIGMOID AI SCIENTIST CASE STUDY")
        canvas.setFont("Helvetica", 7.6)
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.72 * cm, "E-commerce retention analytics")
        canvas.setStrokeColor(LINE)
        canvas.line(MARGIN, 1.35 * cm, PAGE_W - MARGIN, 1.35 * cm)
        canvas.setFillColor(GREY)
        canvas.setFont("Helvetica", 7.6)
        canvas.drawString(MARGIN, 0.9 * cm, "Synthetic data · for assessment practice")
        canvas.drawRightString(PAGE_W - MARGIN, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build() -> str:
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    business = json.loads((ARTIFACTS / "business_impact.json").read_text(encoding="utf-8"))
    eda = json.loads((ARTIFACTS / "eda_summary.json").read_text(encoding="utf-8"))
    seg = json.loads((ARTIFACTS / "segmentation_summary.json").read_text(encoding="utf-8"))
    explain = json.loads((ARTIFACTS / "explainability_summary.json").read_text(encoding="utf-8"))
    prep = json.loads((ARTIFACTS / "preprocessing_log.json").read_text(encoding="utf-8"))
    segment_actions = pd.read_csv(ARTIFACTS / "segment_actions.csv")
    comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
    profiles = pd.read_csv(ARTIFACTS / "segment_profiles.csv")

    best = metrics["best_model"]
    bm = metrics["models"][best]["metrics_at_cost_threshold"]
    b05 = metrics["models"][best]["metrics_at_0.5"]
    threshold = metrics["best_threshold"]
    planning = business["full_base_planning"]
    assumptions = business["assumptions"]
    holdout = business["holdout"]

    story: list = []

    # ------------------------------------------------------------------ Cover
    cover = Table(
        [
            [Paragraph("SIGMOID · AI SCIENTIST CAMPUS CASE STUDY", STYLES["CoverKicker"])],
            [Paragraph("Predictive Customer Churn Analysis and Retention Optimisation", STYLES["CoverTitle"])],
            [Paragraph("A decision-ready machine-learning and unit-economics analysis for an Indian e-commerce business: who will churn, why, which customers matter most, and what retention returns.", STYLES["CoverSub"])],
        ],
        colWidths=[CONTENT_W],
    )
    cover.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 22),
                ("RIGHTPADDING", (0, 0), (-1, -1), 22),
                ("TOPPADDING", (0, 0), (-1, 0), 26),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 26),
                ("TOPPADDING", (0, 1), (-1, -1), 8),
            ]
        )
    )
    story.append(Spacer(1, 3.2 * cm))
    story.append(cover)
    story.append(Spacer(1, 1.6 * cm))

    meta = pd.DataFrame(
        {
            "Item": ["Prepared by", "Date", "Dataset", "Target", "Split", "Selected model", "Operating threshold", "Deliverables"],
            "Detail": [
                "Senior AI Scientist (case-study submission)",
                "December 2026",
                "5,000 synthetic e-commerce customers, 14 fields",
                "Churn (1 = churned, 0 = retained); 18.1% base rate",
                "80:20 stratified, random_state = 42",
                f"{best} (isotonic-calibrated probabilities)",
                f"{threshold:.2f} (business-cost optimal on out-of-fold predictions)",
                "Executed notebook, 30 charts, model bundle, PDF report, 10-slide deck, Streamlit app",
            ],
        }
    )
    story.append(_table(meta, [4.0, 13.4], font_size=8.2))
    story.append(Spacer(1, 1.0 * cm))
    story.append(_p("The analysis is reproducible from the repository with <b>python -m src.run_pipeline</b>; the Streamlit app reads the same committed artifacts.", "Small"))
    story.append(PageBreak())

    # --------------------------------------------------------- Executive summary
    story.append(_p("Executive summary", "H1"))
    story.append(
        _p(
            f"<b>18.1% of 5,000 customers churned.</b> That is 906 customers and roughly "
            f"{_inr(eda['revenue_of_churned'])} of historical order value. Churn is not evenly spread: "
            "it is concentrated among dissatisfied, recently inactive customers and those who experienced "
            "delivery delays or repeated support friction. Geography and gender are effectively irrelevant."
        )
    )
    story.append(
        _callout(
            f"<b>Headline result.</b> A {best} model ranks customers by churn risk with ROC-AUC "
            f"{bm['roc_auc']:.3f}. At the business-optimal threshold of {threshold:.2f}, it captures "
            f"{bm['tp']} of {bm['tp'] + bm['fn']} churners ({bm['recall']:.0%} recall) while flagging "
            f"{bm['targeted']} of 1,000 held-out customers. Targeting the top 20% captures "
            f"{holdout['capture_at_top_20pct']:.0%} of churners, {holdout['lift_vs_random_top_20pct']:.1f}× random."
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(_p("What the data shows", "H2"))
    story.extend(
        _bullets(
            [
                f"<b>Satisfaction is the strongest signal.</b> Customers rating 1–2 churn at "
                f"{eda['churn_by_satisfaction']['1']:.0%}–{eda['churn_by_satisfaction']['2']:.0%}; a 5-star customer churns at {eda['churn_by_satisfaction']['5']:.0%}.",
                f"<b>Recency is the earliest warning.</b> Customers inactive for 90+ days churn at {eda['churn_by_recency']['90+']:.0%} versus {eda['churn_rate']:.1%} overall.",
                f"<b>Service experience compounds risk.</b> Average delivery delays of 3+ days and 3+ support calls roughly double churn.",
                f"<b>Onboarding is the risk window.</b> Customers in their first year churn at {eda['tenure_first_year_vs_later'][0]:.1%} versus {eda['tenure_first_year_vs_later'][1]:.1%} later.",
                "<b>Discounts do not create loyalty.</b> Heavy discount users churn slightly more, so blanket vouchers are an expensive default.",
                "<b>Demographics do not explain churn.</b> City churn ranges only 17.0%–19.4%; gender differs by 0.3 pp.",
            ]
        )
    )
    story.append(_p("What management should do", "H2"))
    story.extend(
        _bullets(
            [
                f"<b>Fund a value-weighted retention programme.</b> Targeting the top 20% by expected value at risk "
                f"returns {_inr(planning['net_benefit'])} net ({planning['roi'] * 100:.0f}% ROI) under stated assumptions. "
                f"Ranking by risk alone only breaks even, so the offer budget must follow value as well as risk. "
                f"Break-even uplift is {planning['break_even_uplift']:.0%}.",
                "<b>Fix service before buying loyalty.</b> 24-hour service recovery for dissatisfied customers, a delivery SLA with proactive credits, and first-contact resolution for repeat callers.",
                "<b>Protect value, not volume.</b> Assign human outreach to VIP-at-risk customers; use low-cost automation for low-value segments.",
                "<b>Measure uplift, not opens.</b> Hold out a randomised control group so the next business case uses measured incremental retention.",
            ]
        )
    )
    story.append(_p("Contents", "H2"))
    contents = [
        "1. Business problem, data and method",
        "2. Data cleaning and preprocessing",
        "3. Exploratory analysis: what drives churn",
        "4. Customer segmentation and segment economics",
        "5. Predictive modelling and evaluation",
        "6. Explainability: from SHAP to reason codes",
        "7. Retention recommendations",
        "8. Business impact and sensitivity",
        "9. Limitations, governance and next steps",
        "Appendix: feature dictionary, artefacts and reproduction",
    ]
    for item in contents:
        story.append(_p(item, "Bullet"))
    story.append(PageBreak())

    # ------------------------------------------------------- 1. Problem & data
    story.append(_p("1. Business problem, data and method", "H1"))
    story.append(
        _p(
            "The company acquires customers aggressively but loses them after the first few purchases. "
            "Marketing spend is rising while repeat revenue is not. Management needs three connected answers: "
            "<b>who is likely to churn</b>, <b>why</b>, and <b>which interventions pay for themselves</b>. "
            "This report treats churn as a binary classification problem and connects the model to a "
            "segment-level retention plan and a financial business case."
        )
    )
    story.append(_p("1.1 Analytical workflow", "H2"))
    workflow = pd.DataFrame(
        {
            "Stage": ["1. Ingest", "2. Clean & validate", "3. Explore", "4. Segment", "5. Model", "6. Explain", "7. Monetise"],
            "Work": [
                "Load the pipe-delimited extract; parse types",
                "Deduplicate, validate ranges, engineer behavioural features",
                "Churn rate, driver cuts, correlations, 12 charts",
                "K-Means on behaviour and value; profile each segment",
                "Logistic Regression, Random Forest, XGBoost; 5-fold tuning",
                "Permutation importance and SHAP global + individual",
                "Threshold economics, gains, sensitivity, segment actions",
            ],
            "Guardrail": [
                "No silent value changes",
                "No valid row removed; outliers retained",
                "Descriptive only, no target leakage",
                "Uses no target variable",
                "Preprocessing fitted inside CV; test untouched",
                "Explains the model, not causality",
                "Assumptions stated and stress-tested",
            ],
        }
    )
    story.append(_table(workflow, [3.2, 7.3, 6.9], font_size=7.8))
    story.append(Spacer(1, 0.2 * cm))

    story.append(_p("1.2 Dataset", "H2"))
    story.append(
        _p(
            "The dataset contains one row per customer with 13 explanatory fields and the binary target. "
            "It is synthetic but deliberately messy enough to require judgement: high-value customers, "
            "long delivery delays and heavy discount users create genuine outliers."
        )
    )
    fields = pd.DataFrame(
        {
            "Field": ["Customer_ID", "Age", "Gender", "City", "Tenure_Months", "Total_Orders", "Avg_Order_Value", "Days_Since_Last_Order", "Discount_Usage_Pct", "Website_Visits_Per_Month", "Customer_Support_Calls", "Avg_Delivery_Delay_Days", "Satisfaction_Score", "Churn"],
            "Type": ["ID", "Numeric", "Categorical", "Categorical", "Numeric", "Numeric", "Numeric (Rs.)", "Numeric", "Numeric (%)", "Numeric", "Numeric", "Numeric", "Ordinal 1–5", "Binary target"],
            "Role": ["Identifier only", "Control", "Control", "Control", "Relationship length", "Frequency", "Monetary value", "Recency", "Promotion dependence", "Engagement", "Service friction", "Service quality", "Stated satisfaction", "Target"],
        }
    )
    story.append(_table(fields, [4.6, 3.4, 9.4], font_size=7.6))
    story.append(Spacer(1, 0.25 * cm))

    story.append(_p("1.3 Data quality", "H2"))
    quality = pd.DataFrame(
        {
            "Check": ["Rows", "Columns", "Missing values", "Exact duplicate rows", "Duplicate customer IDs", "Out-of-range values", "Target values", "Train / test rows", "Train / test churn rate"],
            "Result": ["5,000", "14", "0", "0", "0", "0", "Only 0 and 1", f"{metrics['dataset']['train_rows']:,} / {metrics['dataset']['test_rows']:,}", f"{metrics['dataset']['train_churn_rate']:.2%} / {metrics['dataset']['test_churn_rate']:.2%}"],
        }
    )
    story.append(_table(quality, [6.4, 11.0], font_size=7.8))
    story.append(
        _p(
            "Because the extract is clean, no records are dropped. The pipeline still implements "
            "deduplication, median/mode imputation and range validation so that a dirtier production "
            "extract is handled without code changes. The split is stratified to preserve the 18% churn "
            "rate in both partitions.",
            "Body",
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------ 2. Cleaning/features
    story.append(_p("2. Data cleaning, preprocessing and feature engineering", "H1"))
    story.append(_p("2.1 Cleaning decisions", "H2"))
    story.extend(
        _bullets(
            [
                "<b>Text normalisation.</b> Cities and genders are mapped to canonical values (e.g. Bangalore → Bengaluru), so one-hot encoding does not split a real category into duplicates.",
                "<b>Range validation.</b> Age, tenure, satisfaction (1–5), discount (0–100%) and other fields are checked against business domains; invalid values become nulls and are imputed, never silently used.",
                "<b>Duplicates.</b> Exact duplicate rows and duplicate customer IDs are removed, keeping the first record.",
                "<b>Outliers are retained.</b> IQR rules flag roughly 9% of rows across fields, but these are legitimate VIPs, long-delay customers and heavy discount users. Removing them would delete the customers the business most needs to understand.",
                "<b>No target leakage.</b> Customer_ID is excluded. Every engineered ratio uses only information observable before churn.",
            ]
        )
    )
    story.append(_p("2.2 Outlier audit", "H2"))
    outliers = pd.read_csv(ARTIFACTS / "outlier_report.csv")
    outlier_show = outliers[["feature", "lower_fence", "upper_fence", "outliers", "outlier_pct", "action"]].copy()
    outlier_show.columns = ["Feature", "Lower fence", "Upper fence", "Rows", "% of base", "Action"]
    outlier_show["Action"] = ["Retained" if "retained" in str(v) else str(v) for v in outlier_show["Action"]]
    story.append(_table(outlier_show, [4.6, 2.4, 2.4, 1.6, 1.8, 4.6], font_size=7.2))
    story.append(
        _p(
            "Tree ensembles are invariant to monotone feature scaling, so retaining outliers does not "
            "distort them. The linear baseline is regularised, and a 99th-percentile winsorised copy is "
            "used as a robustness check. The model comparison confirms that the ranking conclusion does "
            "not depend on a handful of extreme customers.",
            "Body",
        )
    )

    story.append(_p("2.3 Feature engineering", "H2"))
    features = pd.DataFrame(
        {
            "Feature": ["Orders_Per_Month", "Revenue_To_Date", "Recency_Ratio", "Visits_Per_Order", "Support_Calls_Per_Order", "Delivery_Delay_Flag", "High_Discount_Flag", "Low_Satisfaction_Flag"],
            "Definition": ["Total orders ÷ tenure (months)", "Total orders × average order value", "Days since last order ÷ days active", "Monthly visits ÷ total orders", "Support calls ÷ total orders", "1 if average delay ≥ 3 days", "1 if ≥ 40% of orders discounted", "1 if satisfaction ≤ 2"],
            "Why it matters": ["Separates frequent buyers from one-off buyers", "Captures monetary value independent of tenure", "Normalises recency for relationship length", "Browse intent relative to purchase frequency", "Friction intensity, not raw call volume", "Turns a continuous delay into a service failure", "Detects promotion dependence", "Explicit dissatisfaction flag"],
        }
    )
    story.append(_table(features, [4.5, 6.1, 6.8], font_size=7.4))
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        _p(
            "Preprocessing is a scikit-learn <b>ColumnTransformer</b>: median imputation and standard "
            "scaling for numeric fields, most-frequent imputation and one-hot encoding for Gender and City. "
            "It is fitted on the training split and inside every cross-validation fold, which prevents "
            "test-set information from leaking into scaling or imputation.",
            "Body",
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ 3. EDA
    story.append(_p("3. Exploratory analysis: what drives churn", "H1"))
    story.append(
        _p(
            f"Churn is a minority class: {eda['churned']:,} of {eda['customers']:,} customers "
            f"({eda['churn_rate']:.1%}). A trivial “everyone stays” model would score 81.9% accuracy "
            "while catching zero churners, which is why the business case is built on recall, precision "
            "and expected cost rather than accuracy."
        )
    )
    story.append(_figure("01_churn_target_distribution", "Figure 1 — Target distribution. The 18.1% churn rate sets the baseline for every metric."))
    story.append(_p("3.1 Satisfaction and tenure", "H2"))
    story.append(
        _p(
            f"Satisfaction has the steepest, most monotonic relationship with churn: "
            f"{eda['churn_by_satisfaction']['1']:.0%} at 1 star, {eda['churn_by_satisfaction']['2']:.0%} at 2, "
            f"{eda['churn_by_satisfaction']['3']:.0%} at 3, {eda['churn_by_satisfaction']['4']:.0%} at 4 and "
            f"{eda['churn_by_satisfaction']['5']:.0%} at 5. Tenure shows the onboarding risk: "
            f"{eda['churn_by_tenure'].get('1-6', 0):.1%} churn in the first six months versus "
            f"{eda['churn_by_tenure'].get('49-60', 0):.1%} after four years. The relationship is not just "
            "age: early customers have fewer sunk costs, fewer saved preferences and less habitual use."
        )
    )
    story.append(_figure("03_churn_by_satisfaction", "Figure 2 — Satisfaction is the strongest stated signal; the churn rate falls monotonically from 1 to 5 stars."))
    story.append(_figure("04_churn_by_tenure", "Figure 3 — Churn declines with tenure. The first year is the commercially important window."))

    story.append(_p("3.2 Recency, delivery and support", "H2"))
    story.append(
        _p(
            f"Recency is the strongest behavioural warning: customers inactive for 90+ days churn at "
            f"{eda['churn_by_recency']['90+']:.0%}, roughly 2.3× the base rate. Delivery delays show a "
            f"clear dose-response pattern, rising from {eda['churn_by_delay']['<=1']:.1%} at one day or less "
            f"to {eda['churn_by_delay']['5+']:.1%} beyond five days. Support calls matter too: customers with "
            "three or more calls churn at roughly double the rate of customers who never call. These are "
            "operational failures the company can fix, unlike demographics."
        )
    )
    story.append(_figure("05_churn_by_recency", "Figure 4 — Recency: the clearest early-warning indicator available before churn."))
    story.append(_figure("06_churn_by_delivery_delay", "Figure 5 — Delivery delay: a service failure with a measurable churn cost."))
    story.append(_figure("07_churn_by_support_calls", "Figure 6 — Repeat support contact signals unresolved problems."))

    story.append(_p("3.3 What does not matter, and the correlation structure", "H2"))
    story.append(
        _p(
            f"City churn ranges from {min(eda['churn_by_city'].values()):.1%} to {max(eda['churn_by_city'].values()):.1%} "
            f"and gender differs by {abs(eda['churn_by_gender']['Male'] - eda['churn_by_gender']['Female']) * 100:.1f} pp. "
            "Neither is a useful targeting variable. Discount usage is a weak signal: heavy discount users churn "
            "slightly more, suggesting that discounts attract deal-seekers rather than build loyalty. "
            "The correlation matrix shows no severe multicollinearity (|r| < 0.45), so the linear baseline is stable."
        )
    )
    story.append(_figure("09_correlation_heatmap", "Figure 7 — Correlation structure; no pair of predictors is redundant enough to destabilise the model."))

    story.append(_p("3.4 Driver lift in business language", "H2"))
    story.append(
        _p(
            "The lift chart compares churn for customers with a condition against everyone else. "
            "It is deliberately simple: a retention manager can read it without knowing what a log-odds is. "
            "Recency > 90 days and satisfaction ≤ 2 add roughly 26 percentage points; delivery delay ≥ 3 days "
            "adds about 16; tenure ≤ 6 months adds about 8."
        )
    )
    story.append(_figure("12_churn_driver_lift", "Figure 8 — Churn-rate differences between exposed and non-exposed customers."))
    story.append(_figure("11_orders_vs_recency_scatter", "Figure 9 — Churned customers concentrate in the high-recency, low-order corner."))

    # ----------------------------------------------------------- 4. Segmentation
    story.append(_p("4. Customer segmentation and segment economics", "H1"))
    story.append(
        _p(
            "Segmentation uses K-Means on nine standardised behavioural and value features: tenure, orders, "
            "average order value, recency, discount usage, visits, support calls, delivery delay and satisfaction. "
            "The target is deliberately excluded. Clusters are chosen by silhouette score within the "
            "business-actionable range k = 3–6; the global optimum at k = 2 only separates “engaged” from "
            "“disengaged”, which is too coarse for differentiated actions."
        )
    )
    story.append(_figure("13_segmentation_k_selection", "Figure 13 — Elbow and silhouette diagnostics. k = 4 offers the best actionable separation."))
    story.append(
        _p(
            f"<b>Result: k = {seg['chosen_k']} with silhouette {seg['silhouette_chosen']:.3f}.</b> The modest "
            "silhouette is expected on soft behavioural data; segments should be treated as decision aids, "
            "not natural tribes. Their value is that each one implies a different economic play."
        )
    )
    story.append(_figure("14_segment_pca_scatter", "Figure 14 — Segments in the first two principal components."))
    story.append(PageBreak())

    profile_show = profiles[["segment", "customers", "share", "churn_rate", "tenure", "orders", "revenue", "recency", "satisfaction"]].copy()
    profile_show.columns = ["Segment", "Customers", "Share", "Churn", "Tenure (m)", "Orders", "Lifetime revenue", "Recency (d)", "Satisfaction"]
    profile_show["Share"] = profile_show["Share"].map(lambda v: f"{v:.1%}")
    profile_show["Churn"] = profile_show["Churn"].map(lambda v: f"{v:.1%}")
    profile_show["Lifetime revenue"] = profile_show["Lifetime revenue"].map(lambda v: f"{v:,.0f}")
    for col in ["Tenure (m)", "Orders", "Recency (d)", "Satisfaction"]:
        profile_show[col] = profile_show[col].map(lambda v: f"{v:.1f}")
    story.append(_p("4.1 Segment profiles", "H2"))
    story.append(_table(profile_show, [4.6, 1.7, 1.5, 1.5, 1.8, 1.4, 2.6, 1.7, 1.7], font_size=7.4))
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        _p(
            f"Two segments carry the commercial tension. <b>Loyal VIPs</b> are 33% of the base and generate "
            f"the highest lifetime revenue per customer ({_inr(profiles.loc[profiles.segment == 'Loyal VIPs', 'revenue'].iloc[0]) if (profiles.segment == 'Loyal VIPs').any() else 'high value'}) "
            "with low churn; they should be protected with service quality, not discounts. <b>VIP at risk</b> and "
            "<b>Flight-risk core</b> combine meaningful value with 25–32% churn, which is where human retention "
            "effort earns its cost. Cost-sensitive occasional customers are numerous but low value; automation "
            "is the right economic choice."
        )
    )
    story.append(_figure("15_segment_size_and_churn", "Figure 15 — Segment size versus churn rate."))
    story.append(_figure("17_segment_value_risk_map", "Figure 16 — Value–risk map: bubble size is share of the customer base."))
    story.append(PageBreak())

    # -------------------------------------------------------------- 5. Modelling
    story.append(_p("5. Predictive modelling and evaluation", "H1"))
    story.append(_p("5.1 Experimental design", "H2"))
    story.extend(
        _bullets(
            [
                "<b>Split.</b> 80:20 stratified holdout (4,000 train / 1,000 test), random_state = 42.",
                "<b>Baseline.</b> Logistic Regression with L2 regularisation and optional balanced class weights.",
                "<b>Tree models.</b> Random Forest (300–500 trees, depth and leaf-size tuning) and XGBoost (200–500 rounds, depth 3–5, learning rate 0.03–0.10).",
                "<b>Tuning.</b> 5-fold stratified cross-validation on the training set only, scored on ROC-AUC.",
                "<b>Calibration.</b> Isotonic regression fitted on out-of-fold training predictions, so probability levels are honest before being used in expected-value maths.",
                "<b>Thresholds.</b> Chosen on out-of-fold predictions, never on the test set. Two operating points are reported: F1-optimal and business-cost-optimal.",
            ]
        )
    )
    story.append(_p("5.2 Why accuracy is not the selection metric", "H2"))
    story.append(
        _p(
            "With an 18% churn rate, predicting “nobody churns” yields 82% accuracy while delivering zero "
            "business value. Accuracy also treats a missed churner and a wasted offer as equally bad. They are not: "
            f"a missed churner costs roughly {_inr(assumptions['average_12m_customer_value'])} of contribution margin "
            f"over 12 months, while a false alarm costs {_inr(assumptions['total_cost_per_targeted_customer'])}. "
            "The selection metric is therefore <b>expected cost per customer</b>: lost value from missed churners "
            "plus campaign cost for false positives. ROC-AUC is the tie-breaker because it measures ranking quality "
            "independent of the threshold."
        )
    )
    comp_show = comparison.copy()
    comp_show.columns = ["Model", "CV ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Threshold", "Cost / customer"]
    for col in ["CV ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]:
        comp_show[col] = comp_show[col].map(lambda v: f"{v:.3f}")
    comp_show["Threshold"] = comp_show["Threshold"].map(lambda v: f"{v:.2f}")
    comp_show["Cost / customer"] = comp_show["Cost / customer"].map(lambda v: f"Rs. {v:,.0f}")
    story.append(_table(comp_show, [3.6, 1.9, 1.6, 1.6, 1.4, 1.2, 1.6, 1.5, 1.6, 2.4], font_size=7.2))
    story.append(_p("All models evaluated at each model's own business-optimal threshold on the 1,000 held-out customers.", "Caption"))
    story.append(_figure("19_roc_curves", "Figure 17 — ROC curves. All three models rank customers similarly; the differences are in calibration and operating economics."))
    story.append(PageBreak())

    story.append(_p("5.3 Selected model at three operating points", "H2"))
    model_rows = []
    labels = [("0.50 (default)", b05), ("F1-optimal", metrics["models"][best]["metrics_at_f1_threshold"]), ("Business-optimal", metrics["models"][best]["metrics_at_cost_threshold"])]
    for label, m in labels:
        model_rows.append(
            {
                "Operating point": f"{label} ({m['threshold']:.2f})",
                "Precision": f"{m['precision']:.3f}",
                "Recall": f"{m['recall']:.3f}",
                "F1": f"{m['f1']:.3f}",
                "ROC-AUC": f"{m['roc_auc']:.3f}",
                "TP / FP / FN / TN": f"{m['tp']} / {m['fp']} / {m['fn']} / {m['tn']}",
                "Flagged": f"{m['targeted']} ({m['targeted_share']:.0%})",
                "Cost / customer": f"Rs. {m['cost_per_customer']:,.0f}",
            }
        )
    story.append(_table(pd.DataFrame(model_rows), [4.2, 1.7, 1.4, 1.1, 1.5, 3.0, 2.4, 2.3], font_size=7.4))
    story.append(
        _p(
            f"Lowering the threshold from 0.50 to {threshold:.2f} trades precision for recall. That is rational "
            "because a missed churner is far more expensive than a wasted offer. The business-optimal point "
            f"catches {bm['tp']} of {bm['tp'] + bm['fn']} churners ({bm['recall']:.0%}) while contacting "
            f"{bm['targeted']} of 1,000 customers ({bm['targeted_share']:.0%}). This is the operating point "
            "deployed in the Streamlit app.",
            "Body",
        )
    )
    story.append(_figure("20_precision_recall_curves", "Figure 18 — Precision-recall curves are more informative than ROC under class imbalance."))
    story.append(_figure("21_confusion_matrices", "Figure 19 — Confusion matrices for all three models at their business-optimal thresholds."))
    story.append(PageBreak())

    story.append(_p("5.4 Model choice", "H2"))
    story.append(
        _p(
            f"<b>{best} is selected.</b> It has the lowest out-of-fold expected cost per customer and the "
            f"lowest holdout cost per customer (Rs. {bm['cost_per_customer']:,.0f}). Logistic Regression has a "
            f"slightly higher ROC-AUC ({metrics['models']['Logistic Regression']['metrics_at_cost_threshold']['roc_auc']:.3f} vs "
            f"{bm['roc_auc']:.3f}), but its business-optimal operating point flags a larger population for a similar "
            "recall, which raises campaign cost. XGBoost is competitive but does not beat the Random Forest on cost "
            "at this data size. The Random Forest also offers exact tree-SHAP explanations, which matters for "
            "customer-facing reason codes."
        )
    )
    story.append(_figure("22_threshold_tradeoff", "Figure 20 — Threshold tuning on out-of-fold data: F1 and expected cost pull in different directions."))
    story.append(_figure("23_calibration_curve", "Figure 21 — Calibration after isotonic regression. Probability levels can be used in expected-value maths."))
    story.append(_figure("24_permutation_importance", "Figure 22 — Permutation importance on held-out data."))
    story.append(PageBreak())

    # ----------------------------------------------------------- 6. Explainability
    story.append(_p("6. Explainability: from SHAP to reason codes", "H1"))
    story.append(
        _p(
            "SHAP decomposes each prediction into additive contributions on the model's log-odds scale. "
            "It answers two different questions: <b>globally</b>, which features drive risk across the base; "
            "<b>locally</b>, why this particular customer was flagged. The global ranking is led by "
            f"{', '.join(item['feature'] for item in explain['top_global_drivers'][:4])}. "
            "These are model explanations, not causal effects: satisfaction and recency are correlated with "
            "other behaviours, and correlated features share credit."
        )
    )
    story.append(_figure("25_shap_global_beeswarm", "Figure 23 — SHAP beeswarm: direction and magnitude of each driver."))
    story.append(_figure("26_shap_global_bar", "Figure 24 — Mean absolute SHAP importance."))
    story.append(PageBreak())

    example = explain["examples"][0]
    detail = example["narrative"].split(". ", 1)[1] if ". " in example["narrative"] else ""
    story.append(_p("6.1 Individual explanation", "H2"))
    story.append(
        _p(
            f"Customer <b>{example['customer_id']}</b> has a calibrated churn probability of "
            f"{example['churn_probability']:.0%}, above the {threshold:.2f} action threshold. {detail}"
        )
    )
    reason_rows = [
        {"Direction": "Increases risk", "Feature": item["feature"], "Value": item["value"], "SHAP impact": item["impact"]}
        for item in example["top_risk_increasing"]
    ] + [
        {"Direction": "Reduces risk", "Feature": item["feature"], "Value": item["value"], "SHAP impact": item["impact"]}
        for item in example["top_risk_reducing"]
    ]
    story.append(_table(pd.DataFrame(reason_rows), [3.2, 5.4, 3.2, 3.2], font_size=7.6))
    story.append(_figure("27_shap_individual_waterfall", "Figure 25 — Local SHAP waterfall for the highest-risk customer in the holdout."))
    story.append(
        _p(
            "In business language: this customer is not a mystery to the model. Their low satisfaction, long "
            "gap since the last order, delivery delay and support history combine into a risk score that is "
            "high enough to justify a retention call. The reason codes tell the agent what to talk about, not "
            "just that the customer is at risk.",
            "Body",
        )
    )
    story.append(PageBreak())

    # -------------------------------------------------------- 7. Recommendations
    story.append(_p("7. Retention recommendations", "H1"))
    story.append(_p("Each recommendation is tied to a finding and to a measurable operating metric.", "Body"))
    recommendations = pd.DataFrame(
        {
            "Priority": ["1", "2", "3", "4", "5", "6", "7"],
            "Recommendation": [
                "First-90-days onboarding programme",
                "24-hour service recovery for dissatisfied customers",
                "Delivery SLA with proactive credits",
                "Support-call triage and first-contact resolution",
                "VIP-at-risk human outreach",
                "Replace blanket discounts with targeted offers",
                "90-day inactivity reactivation",
            ],
            "Analytical basis": [
                f"Tenure ≤ 12 months churns at {eda['tenure_first_year_vs_later'][0]:.1%} vs {eda['tenure_first_year_vs_later'][1]:.1%} later",
                f"Satisfaction ≤ 2 churns at {eda['churn_by_satisfaction']['2']:.0%}–{eda['churn_by_satisfaction']['1']:.0%}",
                f"Delay ≥ 3 days adds ~16 pp churn; 5+ days reaches {eda['churn_by_delay']['5+']:.0%}",
                "3+ support calls roughly doubles churn risk",
                f"VIP-at-risk segment: {segment_actions.loc[segment_actions.segment == 'VIP at risk', 'value_at_risk_12m'].iloc[0] if (segment_actions.segment == 'VIP at risk').any() else 0:,.0f} Rs. value at risk",
                "40%+ discount users churn slightly more, not less",
                f"Recency 90+ days churns at {eda['churn_by_recency']['90+']:.0%}",
            ],
            "Metric to watch": [
                "30/60/90-day repeat rate",
                "Post-complaint NPS and 60-day churn",
                "On-time delivery %, delay-related contacts",
                "Repeat-call rate, resolution time",
                "Retention rate and revenue saved in segment",
                "Margin per retained customer, discount depth",
                "Reactivation rate within 30 days",
            ],
        }
    )
    story.append(_table(recommendations, [1.2, 5.0, 6.0, 4.6], font_size=7.2))
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        _p(
            "The recommendations are deliberately sequenced by cost and certainty. Onboarding and service "
            "recovery are operational fixes that improve the product experience; they do not require a discount "
            "budget. Human outreach is reserved for segments where the expected retained value clearly exceeds "
            "the cost of a call. Blanket discounting is demoted because the data shows heavy discount users are "
            "not more loyal.",
            "Body",
        )
    )
    story.append(_callout(
        "<b>Targeting rule.</b> Score every customer nightly, then rank by <b>expected value at risk</b> "
        "(calibrated churn probability × 12-month customer value). Risk ranking finds churners — the top 20% "
        f"contains {holdout['capture_at_top_20pct']:.0%} of them — but value weighting is what makes the economics "
        "positive. Use segment-specific plays inside the group rather than one generic voucher."
    ))
    story.append(_figure("30_segment_value_at_risk", "Figure 26 — 12-month contribution value at risk by segment."))
    story.append(PageBreak())

    # ------------------------------------------------------------ 8. Business case
    story.append(_p("8. Business impact and sensitivity", "H1"))
    story.append(_p("8.1 Assumptions", "H2"))
    assumption_rows = pd.DataFrame(
        {
            "Parameter": ["Gross margin on orders", "Horizon", "Average 12-month customer value", "Median 12-month customer value", "Offer cost per targeted customer", "Contact cost", "Total cost per target", "Assumed retention uplift", "Estimation base"],
            "Value": [f"{assumptions['gross_margin_on_orders']:.0%}", f"{assumptions['horizon_months']} months", _inr(assumptions['average_12m_customer_value']), _inr(assumptions['median_12m_customer_value']), _inr(assumptions['retention_offer_cost']), _inr(assumptions['contact_cost']), _inr(assumptions['total_cost_per_targeted_customer']), f"{assumptions['assumed_retention_uplift']:.0%}", "1,000 held-out customers, scaled to 5,000"],
        }
    )
    story.append(_table(assumption_rows, [7.4, 10.0], font_size=7.8))
    story.append(
        _p(
            "Customer value is forward-looking: orders per month (capped at 3) × 12 months × average order value × "
            "30% contribution margin. This deliberately ignores fixed costs and marketing spend, so it measures "
            "the contribution a retention save protects. The uplift is an assumption, not a measured causal "
            "effect; the sensitivity analysis shows the range.",
            "Body",
        )
    )
    story.append(_p("8.2 Campaign scenarios", "H2"))
    scenario_rows = pd.DataFrame(business["scenarios"]).copy()
    scenario_rows["Retained value"] = scenario_rows["Retained value"].map(_inr)
    scenario_rows["Campaign cost"] = scenario_rows["Campaign cost"].map(_inr)
    scenario_rows["Net benefit"] = scenario_rows["Net benefit"].map(_inr)
    scenario_rows["Expected churners"] = scenario_rows["Expected churners"].map(lambda v: f"{v:.1f}")
    scenario_rows["Expected saves"] = scenario_rows["Expected saves"].map(lambda v: f"{v:.1f}")
    scenario_rows["ROI"] = scenario_rows["ROI"].map(lambda v: f"{v * 100:.0f}%")
    scenario_rows.columns = ["Scenario", "Targeted", "Expected churners", "Expected saves", "Retained value", "Campaign cost", "Net benefit", "ROI"]
    story.append(_table(scenario_rows, [4.0, 1.5, 2.1, 1.8, 2.4, 2.2, 2.1, 1.1], font_size=6.9))
    story.append(
        _p(
            f"The important result is the contrast. Targeting every customer above the threshold destroys value "
            f"because offers go to low-value customers. Targeting the top 20% purely by risk only breaks even. "
            f"Ranking by <b>expected value at risk</b> makes the programme profitable: on the full 5,000-customer "
            f"base it targets {planning['targeted_customers']:,} customers, protects {_inr(planning['retained_value'])} "
            f"of contribution value, costs {_inr(planning['campaign_cost'])} and returns {_inr(planning['net_benefit'])} "
            f"net ({planning['roi'] * 100:.0f}% ROI). Random targeting of the same size loses "
            f"{_inr(abs(planning['random_targeting_net_benefit']))}.",
            "Body",
        )
    )
    story.append(_figure("28_cumulative_gains", "Figure 27 — Cumulative gains: risk ranking finds churners; the value ranking is used to allocate the offer budget."))
    story.append(PageBreak())

    story.append(_p("8.3 Sensitivity", "H2"))
    sensitivity = pd.DataFrame(business["sensitivity"])
    pivot = sensitivity.pivot(index="uplift", columns="offer_cost", values="net_benefit_full_base")
    pivot_show = pivot.copy()
    for col in pivot_show.columns:
        pivot_show[col] = pivot_show[col].map(lambda v: _inr(v))
    pivot_show = pivot_show.reset_index().rename(columns={"uplift": "Retention uplift", "offer_cost": "Offer cost"})
    pivot_show.columns = ["Retention uplift", "Rs. 100 offer", "Rs. 150 offer", "Rs. 250 offer"]
    story.append(_table(pivot_show, [4.4, 4.3, 4.3, 4.3], font_size=7.8))
    story.append(
        _p(
            f"The value-weighted programme is net-positive across most of the tested range. At a Rs. 150 offer, "
            f"the break-even uplift is {planning['break_even_uplift']:.0%}: below that line, the offer costs more "
            "than the contribution margin it protects. This is why the risk-only version of the campaign merely "
            "breaks even, and why the business should measure uplift in a randomised holdout rather than assume it.",
            "Body",
        )
    )
    story.append(_figure("29_sensitivity_heatmap", "Figure 28 — Net annual benefit across retention uplift and offer cost."))
    story.append(_p("8.4 Value at risk by segment", "H2"))
    actions_show = segment_actions[["segment", "customers", "at_risk_customers", "value_at_risk_12m", "recommended_action"]].copy()
    actions_show.columns = ["Segment", "Customers", "At risk", "12-month value at risk", "Recommended action"]
    actions_show["12-month value at risk"] = actions_show["12-month value at risk"].map(lambda v: f"Rs. {v / 1e5:.1f} L")
    story.append(_table(actions_show, [3.4, 2.0, 1.3, 2.9, 7.8], font_size=7.2))
    story.append(PageBreak())

    # ------------------------------------------------------ 9. Limitations
    story.append(_p("9. Limitations, governance and next steps", "H1"))
    story.append(_p("9.1 What this analysis cannot claim", "H2"))
    story.extend(
        _bullets(
            [
                "<b>Synthetic data.</b> The relationships are realistic but not a production distribution; the model must be re-validated on live data before financial commitments.",
                "<b>Correlation is not causation.</b> Low satisfaction correlates with churn, but improving satisfaction may not reduce churn by the same amount. Only a randomised experiment measures uplift.",
                "<b>Snapshot, not a timeline.</b> The data has no event sequence or seasonality. A survival model on transaction logs would capture when risk emerges, not just whether it exists.",
                "<b>Calibration drift.</b> Probabilities and the cost-optimal threshold depend on the base rate and cost assumptions; re-fit the calibrator and threshold quarterly.",
                "<b>Fairness.</b> Age, gender and city are not material drivers here, but monitor error rates by group before using the score for customer-facing decisions.",
                "<b>Gaming and feedback loops.</b> If retention offers change behaviour, the next training set is no longer representative of the untreated population.",
            ]
        )
    )
    story.append(_p("9.2 Operating model", "H2"))
    story.append(
        _p(
            "Run a nightly batch score, write the calibrated probability and reason codes to the customer profile, "
            "and route the top 20% into segment-specific journeys. Keep a 10% randomised holdout that receives no "
            "targeted treatment, so the next business case measures incremental retention rather than attributing "
            "all saves to the model. Track precision at the operating threshold, campaign cost per save, and the "
            "churn rate of the holdout."
        )
    )
    story.append(_p("9.3 Next steps", "H2"))
    story.extend(
        _bullets(
            [
                "Instrument the app's reason codes into the CRM so agents see the driver, not just the score.",
                "Add transaction-level and delivery-event data to replace averages with event sequences.",
                "Test two or three interventions in a randomised design and estimate uplift by segment.",
                "Evaluate a survival model (time-to-churn) once at least 12 months of longitudinal data exists.",
                "Automate drift monitoring on feature distributions, calibration and cost per save.",
            ]
        )
    )
    story.append(PageBreak())

    # -------------------------------------------------------------- Appendix
    story.append(_p("Appendix A — Artefacts and reproduction", "H1"))
    artefacts = pd.DataFrame(
        {
            "Artefact": ["notebooks/customer_churn_analysis.ipynb", "data/processed/customers_clean.csv", "data/processed/train.csv, test.csv", "artifacts/models/churn_model.joblib", "artifacts/metrics.json", "artifacts/scored_customers.csv", "artifacts/segment_actions.csv", "reports/figures/*.png", "app.py"],
            "Purpose": ["Full executed analysis with outputs", "Cleaned and engineered dataset", "Reproducible modelling splits", "Fitted pipeline + isotonic calibrator + threshold", "All metrics, thresholds and comparison tables", "Per-customer calibrated risk scores", "Segment-level actions and value at risk", "30 publication-ready charts", "Streamlit decision-support application"],
        }
    )
    story.append(_table(artefacts, [7.6, 9.8], font_size=7.6))
    story.append(Spacer(1, 0.3 * cm))
    story.append(_p("Commands", "H2"))
    story.append(_p("<b>python -m src.run_pipeline</b> — rebuild every artefact from the raw file.<br/><b>streamlit run app.py</b> — launch the decision-support app.<br/><b>python -m src.report_pdf</b> — rebuild this report.<br/><b>python -m src.presentation</b> — rebuild the slide deck.", "Body"))
    story.append(_p("Appendix B — Glossary", "H1"))
    glossary = pd.DataFrame(
        {
            "Term": ["Churn", "Precision", "Recall", "ROC-AUC", "PR-AUC", "SHAP", "Isotonic calibration", "CLV / customer value", "Uplift"],
            "Meaning": [
                "Customer stops purchasing (target = 1)",
                "Of customers flagged, the share who actually churn",
                "Of customers who churn, the share the model catches",
                "Probability the model ranks a random churner above a random retained customer",
                "Area under the precision-recall curve; robust to class imbalance",
                "Additive feature attributions for a model prediction",
                "Monotone mapping that makes predicted probabilities match observed rates",
                "Contribution margin expected from a customer over the next 12 months",
                "Incremental retention caused by the campaign, not observed retention",
            ],
        }
    )
    story.append(_table(glossary, [4.4, 13.0], font_size=7.6))
    story.append(Spacer(1, 0.4 * cm))
    story.append(_p("Prepared as a mock AI Scientist case study. The dataset is synthetic and the analysis is for assessment practice, not a production credit, pricing or eligibility decision.", "Small"))

    output = REPORTS / "Customer_Churn_Case_Study_Report.pdf"
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=1.55 * cm,
        bottomMargin=1.7 * cm,
        title="Customer Churn Analysis and Retention Optimisation",
        author="Senior AI Scientist",
        subject="Sigmoid AI Scientist case study",
    )
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return str(output)


if __name__ == "__main__":
    path = build()
    print(f"wrote {path}")
