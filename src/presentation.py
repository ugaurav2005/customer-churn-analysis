"""Build the 10-slide case-study deck with python-pptx."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from src.config import ARTIFACTS, FIGURES, REPORTS

NAVY = RGBColor(0x1F, 0x3B, 0x73)
NAVY_2 = RGBColor(0x2F, 0x55, 0x97)
CORAL = RGBColor(0xE0, 0x7A, 0x5F)
GREEN = RGBColor(0x81, 0xB2, 0x9A)
SAND = RGBColor(0xF2, 0xCC, 0x8F)
INK = RGBColor(0x2B, 0x2D, 0x42)
GREY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF3, 0xF6, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xD8, 0xDE, 0xE9)

W, H = Inches(13.333), Inches(7.5)
FONT = "Segoe UI"


def _text(slide, text, left, top, width, height, size=14, bold=False, color=INK, align=PP_ALIGN.LEFT, spacing=4, font=FONT):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    lines = text.split("\n") if isinstance(text, str) else text
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = align
        paragraph.space_after = Pt(spacing)
        for run in paragraph.runs:
            run.font.name = font
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
    return box


def _bullets(slide, items, left, top, width, height, size=13, color=INK, spacing=9):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = "•  " + item
        paragraph.space_after = Pt(spacing)
        paragraph.line_spacing = 1.05
        for run in paragraph.runs:
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.color.rgb = color
    return box


def _rect(slide, left, top, width, height, fill, radius=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    if radius:
        shape.adjustments[0] = 0.08
    shape.shadow.inherit = False
    return shape


def _fit_picture(slide, name, left, top, max_w, max_h):
    path = FIGURES / f"{name}.png"
    with PILImage.open(path) as img:
        w, h = img.size
    scale = min(max_w / w, max_h / h)
    return slide.shapes.add_picture(str(path), left, top, width=int(w * scale), height=int(h * scale))


def _header(slide, title, subtitle=None):
    _rect(slide, 0, 0, W, Inches(0.95), NAVY)
    _text(slide, title, Inches(0.55), Inches(0.20), Inches(11.6), Inches(0.5), size=24, bold=True, color=WHITE)
    if subtitle:
        _text(slide, subtitle, Inches(0.55), Inches(1.06), Inches(12.2), Inches(0.35), size=11.5, color=GREY)
    _text(slide, "Customer Churn Analysis  ·  Sigmoid AI Scientist Case Study", Inches(0.55), Inches(7.12), Inches(9), Inches(0.3), size=9, color=GREY)


def _footer_number(slide, number):
    _text(slide, f"{number:02d}", Inches(12.3), Inches(7.08), Inches(0.5), Inches(0.3), size=9, color=GREY, align=PP_ALIGN.RIGHT)


def _kpi(slide, left, top, width, label, value, note, color=NAVY):
    _rect(slide, left, top, width, Inches(1.25), LIGHT, radius=True)
    _rect(slide, left, top, Inches(0.06), Inches(1.25), color)
    _text(slide, label.upper(), left + Inches(0.18), top + Inches(0.13), width - Inches(0.25), Inches(0.25), size=8.5, bold=True, color=GREY)
    _text(slide, value, left + Inches(0.18), top + Inches(0.36), width - Inches(0.25), Inches(0.5), size=20, bold=True, color=INK)
    _text(slide, note, left + Inches(0.18), top + Inches(0.86), width - Inches(0.25), Inches(0.3), size=8.5, color=GREY)


def _table(slide, df, left, top, width, height, font_size=9, col_widths=None):
    rows, cols = df.shape
    shape = slide.shapes.add_table(rows + 1, cols, left, top, width, height)
    table = shape.table
    for col in range(cols):
        cell = table.cell(0, col)
        cell.text = str(df.columns[col])
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(font_size)
                run.font.bold = True
                run.font.color.rgb = WHITE
                run.font.name = FONT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for row in range(rows):
        for col in range(cols):
            cell = table.cell(row + 1, col)
            cell.text = str(df.iloc[row, col])
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if row % 2 == 0 else LIGHT
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
                    run.font.color.rgb = INK
                    run.font.name = FONT
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if col_widths:
        for col, width_in in enumerate(col_widths):
            table.columns[col].width = Inches(width_in)
    return table


def build() -> str:
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    business = json.loads((ARTIFACTS / "business_impact.json").read_text(encoding="utf-8"))
    eda = json.loads((ARTIFACTS / "eda_summary.json").read_text(encoding="utf-8"))
    seg = json.loads((ARTIFACTS / "segmentation_summary.json").read_text(encoding="utf-8"))
    explain = json.loads((ARTIFACTS / "explainability_summary.json").read_text(encoding="utf-8"))
    profiles = pd.read_csv(ARTIFACTS / "segment_profiles.csv")
    actions = pd.read_csv(ARTIFACTS / "segment_actions.csv")

    best = metrics["best_model"]
    bm = metrics["models"][best]["metrics_at_cost_threshold"]
    threshold = metrics["best_threshold"]
    planning = business["full_base_planning"]
    holdout = business["holdout"]
    assumptions = business["assumptions"]

    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------------- Slide 1
    slide = prs.slides.add_slide(blank)
    _rect(slide, 0, 0, W, H, NAVY)
    _rect(slide, Inches(0), Inches(5.05), W, Inches(0.07), CORAL)
    _text(slide, "SIGMOID  ·  AI SCIENTIST CAMPUS CASE STUDY", Inches(0.75), Inches(1.05), Inches(11), Inches(0.35), size=11, bold=True, color=RGBColor(0xC9, 0xD7, 0xF0))
    _text(slide, "Customer Churn Prediction\n& Retention Strategy", Inches(0.75), Inches(1.55), Inches(11.6), Inches(1.7), size=42, bold=True, color=WHITE, spacing=2)
    _text(slide, "Who will leave, why, what they are worth, and what retention actually returns", Inches(0.78), Inches(3.55), Inches(10.8), Inches(0.4), size=16, color=RGBColor(0xDB, 0xE4, 0xF5))
    _text(slide, "5,000 customers   ·   18.1% churn   ·   3 models   ·   4 segments   ·   unit-economics business case", Inches(0.78), Inches(4.15), Inches(11.5), Inches(0.35), size=11.5, color=RGBColor(0xB9, 0xC9, 0xE8))
    _text(slide, f"Selected model: {best}   |   ROC-AUC {bm['roc_auc']:.3f}   |   decision threshold {threshold:.2f}", Inches(0.78), Inches(5.35), Inches(11.5), Inches(0.35), size=11.5, bold=True, color=WHITE)
    _text(slide, "December 2026  ·  Senior AI Scientist  ·  github.com/ugaurav2005/customer-churn-analysis", Inches(0.78), Inches(6.65), Inches(11.5), Inches(0.3), size=9.5, color=RGBColor(0xB9, 0xC9, 0xE8))

    # ---------------------------------------------------------------- Slide 2
    slide = prs.slides.add_slide(blank)
    _header(slide, "The problem is retention, not acquisition", "Marketing spend is rising while repeat revenue is not. The data separates the two.")
    _bullets(
        slide,
        [
            "18.1% of customers churned — 906 people and roughly Rs. 0.8 crore of historical order value.",
            "Churn is concentrated: dissatisfied, recently inactive and service-frustrated customers.",
            "Accuracy is a trap: predicting “nobody churns” scores 82% while catching zero churners.",
            "The business needs a ranked risk score, reason codes and a campaign that pays for itself.",
        ],
        Inches(0.6),
        Inches(1.55),
        Inches(6.3),
        Inches(3.4),
        size=14,
    )
    _kpi(slide, Inches(0.6), Inches(4.95), Inches(2.85), "Customers", "5,000", "14 fields, synthetic")
    _kpi(slide, Inches(3.65), Inches(4.95), Inches(2.85), "Churn rate", f"{eda['churn_rate']:.1%}", "minority class", CORAL)
    _kpi(slide, Inches(0.6), Inches(6.3), Inches(2.85), "Revenue from churners", "Rs. 0.8 Cr", "historical order value", CORAL)
    _kpi(slide, Inches(3.65), Inches(6.3), Inches(2.85), "Segments", str(seg["chosen_k"]), "K-Means, silhouette " + f"{seg['silhouette_chosen']:.2f}", GREEN)
    _fit_picture(slide, "12_churn_driver_lift", Inches(7.25), Inches(1.55), Inches(5.5), Inches(4.7))
    _text(slide, "Churn-rate gap vs customers without the condition (percentage points)", Inches(7.3), Inches(6.35), Inches(5.4), Inches(0.3), size=9, color=GREY)
    _footer_number(slide, 2)

    # ---------------------------------------------------------------- Slide 3
    slide = prs.slides.add_slide(blank)
    _header(slide, "Satisfaction and recency dominate", "The strongest signals are measurable and, importantly, actionable.")
    _fit_picture(slide, "03_churn_by_satisfaction", Inches(0.55), Inches(1.5), Inches(6.1), Inches(4.7))
    _fit_picture(slide, "04_churn_by_tenure", Inches(6.85), Inches(1.5), Inches(6.0), Inches(4.7))
    _text(slide, "53% churn at 1 star vs 6% at 5 stars; 25% churn in year one vs 14% later.", Inches(0.6), Inches(6.35), Inches(12.2), Inches(0.35), size=13, bold=True, color=NAVY)
    _footer_number(slide, 3)

    # ---------------------------------------------------------------- Slide 4
    slide = prs.slides.add_slide(blank)
    _header(slide, "Service failures are the controllable risk", "Recency, delivery delays and support friction create a measurable churn gap.")
    _fit_picture(slide, "06_churn_by_delivery_delay", Inches(0.55), Inches(1.45), Inches(5.9), Inches(4.35))
    _fit_picture(slide, "07_churn_by_support_calls", Inches(6.7), Inches(1.45), Inches(6.1), Inches(4.35))
    _bullets(
        slide,
        [
            "Recency > 90 days: churn 41.5% vs 15.5% (+26 pp).",
            "Satisfaction ≤ 2: +26 pp; delivery delay ≥ 3 days: +16 pp.",
            "3+ support calls roughly doubles churn risk.",
            "City and gender are flat — churn is behavioural, not demographic.",
            "Heavy discounting does not buy loyalty; 40%+ users churn slightly more.",
        ],
        Inches(0.6),
        Inches(5.95),
        Inches(12.2),
        Inches(1.1),
        size=11,
        spacing=2,
    )
    _footer_number(slide, 4)

    # ---------------------------------------------------------------- Slide 5
    slide = prs.slides.add_slide(blank)
    _header(slide, "Four segments, four different economic plays", "K-Means on behaviour and value; the target is not used in clustering.")
    table = profiles[["segment", "customers", "churn_rate", "revenue", "risk_tier", "value_tier"]].copy()
    table["churn_rate"] = table["churn_rate"].map(lambda v: f"{v:.0%}")
    table["revenue"] = table["revenue"].map(lambda v: f"Rs. {v:,.0f}")
    table.columns = ["Segment", "Customers", "Churn", "Lifetime revenue", "Risk", "Value"]
    _table(slide, table, Inches(0.55), Inches(1.5), Inches(7.3), Inches(2.1), font_size=8.8, col_widths=[2.2, 1.0, 0.85, 1.75, 0.85, 0.85])
    _fit_picture(slide, "17_segment_value_risk_map", Inches(8.05), Inches(1.35), Inches(4.85), Inches(4.9))
    _bullets(
        slide,
        [
            "Loyal VIPs (33%): highest revenue, 9% churn — protect with service, not discounts.",
            "VIP at risk + flight-risk core: 25–32% churn and most of the value at risk.",
            "Cost-sensitive occasional (35%): automate; human effort does not pay back.",
            "Silhouette 0.13 — segments are decision aids, not natural tribes.",
        ],
        Inches(0.6),
        Inches(3.95),
        Inches(7.3),
        Inches(2.4),
        size=10.5,
        spacing=6,
    )
    _footer_number(slide, 5)

    # ---------------------------------------------------------------- Slide 6
    slide = prs.slides.add_slide(blank)
    _header(slide, "Three models, one business criterion", "80/20 stratified split, 5-fold tuning, preprocessing fitted inside every fold.")
    comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
    show = comparison.copy()
    show.columns = ["Model", "CV AUC", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Threshold", "Cost/customer"]
    for col in ["CV AUC", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]:
        show[col] = show[col].map(lambda v: f"{v:.3f}")
    show["Threshold"] = show["Threshold"].map(lambda v: f"{v:.2f}")
    show["Cost/customer"] = show["Cost/customer"].map(lambda v: f"Rs. {v:,.0f}")
    _table(slide, show, Inches(0.55), Inches(1.5), Inches(7.4), Inches(1.65), font_size=7.8, col_widths=[1.45, 0.7, 0.72, 0.72, 0.62, 0.5, 0.7, 0.65, 0.72, 1.0])
    _fit_picture(slide, "19_roc_curves", Inches(8.1), Inches(1.4), Inches(4.75), Inches(4.85))
    _bullets(
        slide,
        [
            "Logistic Regression is the baseline; Random Forest and XGBoost are tuned.",
            "Isotonic calibration on out-of-fold predictions makes probabilities usable in expected-value maths.",
            "Selection metric: expected cost = missed-churner value + wasted-offer cost.",
            f"Random Forest wins at Rs. {bm['cost_per_customer']:,.0f} cost per holdout customer.",
            "Accuracy is reported, not optimised: it rewards ignoring the minority class.",
        ],
        Inches(0.6),
        Inches(3.45),
        Inches(7.2),
        Inches(2.9),
        size=10.5,
        spacing=6,
    )
    _footer_number(slide, 6)

    # ---------------------------------------------------------------- Slide 7
    slide = prs.slides.add_slide(blank)
    _header(slide, "The operating point management will use", f"Threshold {threshold:.2f} trades precision for recall — rationally, because misses cost more.")
    _kpi(slide, Inches(0.6), Inches(1.5), Inches(2.7), "Recall", f"{bm['recall']:.0%}", f"{bm['tp']} of {bm['tp'] + bm['fn']} churners", CORAL)
    _kpi(slide, Inches(3.45), Inches(1.5), Inches(2.7), "Precision", f"{bm['precision']:.0%}", f"{bm['fp']} wasted offers", NAVY)
    _kpi(slide, Inches(0.6), Inches(2.95), Inches(2.7), "ROC-AUC", f"{bm['roc_auc']:.3f}", "ranking quality", GREEN)
    _kpi(slide, Inches(3.45), Inches(2.95), Inches(2.7), "Cost / customer", f"Rs. {bm['cost_per_customer']:,.0f}", "lowest of the three", GREEN)
    _bullets(
        slide,
        [
            f"Missed churner costs ~Rs. {assumptions['average_12m_customer_value']:,.0f} of contribution value.",
            f"A false alarm costs Rs. {assumptions['total_cost_per_targeted_customer']:,.0f} — about 7.7× less.",
            f"Default 0.50 would miss {best and metrics['models'][best]['metrics_at_0.5']['fn']} churners; the tuned point misses {bm['fn']}.",
            f"Top 20% of customers by risk contains {holdout['capture_at_top_20pct']:.0%} of all churners.",
        ],
        Inches(0.6),
        Inches(4.45),
        Inches(5.6),
        Inches(2.3),
        size=10.5,
        spacing=6,
    )
    _fit_picture(slide, "21_confusion_matrices", Inches(6.45), Inches(1.45), Inches(6.4), Inches(4.55))
    _text(slide, "Confusion matrices at each model's business-optimal threshold (1,000 held-out customers)", Inches(6.5), Inches(6.1), Inches(6.3), Inches(0.3), size=9, color=GREY)
    _footer_number(slide, 7)

    # ---------------------------------------------------------------- Slide 8
    slide = prs.slides.add_slide(blank)
    _header(slide, "Explainability turns a score into a conversation", "SHAP explains the model, not causality — but it tells an agent what to fix.")
    _fit_picture(slide, "26_shap_global_bar", Inches(0.55), Inches(1.45), Inches(6.1), Inches(4.75))
    example = explain["examples"][0]
    rows = [
        {"Direction": "Increases risk", "Feature": i["feature"], "Value": i["value"]}
        for i in example["top_risk_increasing"][:3]
    ] + [
        {"Direction": "Reduces risk", "Feature": i["feature"], "Value": i["value"]}
        for i in example["top_risk_reducing"][:3]
    ]
    _table(slide, pd.DataFrame(rows), Inches(6.95), Inches(1.55), Inches(5.8), Inches(1.9), font_size=8.4, col_widths=[1.5, 2.7, 1.0])
    _bullets(
        slide,
        [
            "Satisfaction, recency, delivery delay and support friction dominate.",
            f"Example customer {example['customer_id']}: {example['churn_probability']:.0%} churn probability.",
            "Reason codes go to the CRM so the agent knows which lever to pull.",
            "Demographics contribute almost nothing — a useful negative finding.",
        ],
        Inches(6.95),
        Inches(3.8),
        Inches(5.8),
        Inches(2.6),
        size=10.5,
        spacing=6,
    )
    _footer_number(slide, 8)

    # ---------------------------------------------------------------- Slide 9
    slide = prs.slides.add_slide(blank)
    _header(slide, "Seven retention moves, each tied to evidence", "Sequenced by cost and certainty: fix service first, then spend on targeted outreach.")
    left = [
        "1. First-90-days onboarding — year-one churn 25.5% vs 14.3% later.",
        "2. 24-hour service recovery — 1–2 star customers churn at 41–53%.",
        "3. Delivery SLA with proactive credits — delay ≥ 3 days adds ~16 pp.",
        "4. Support triage and first-contact resolution — 3+ calls doubles risk.",
    ]
    right = [
        "5. VIP-at-risk human outreach — highest value-at-risk segments.",
        "6. Replace blanket discounts with targeted offers — heavy discounters churn more.",
        "7. 90-day inactivity reactivation — 41.5% churn after 90 quiet days.",
    ]
    _bullets(slide, left, Inches(0.6), Inches(1.55), Inches(6.1), Inches(4.4), size=12.5, spacing=14)
    _bullets(slide, right, Inches(6.85), Inches(1.55), Inches(6.0), Inches(3.2), size=12.5, spacing=14)
    _rect(slide, Inches(6.85), Inches(4.55), Inches(5.9), Inches(1.7), LIGHT, radius=True)
    _rect(slide, Inches(6.85), Inches(4.55), Inches(0.06), Inches(1.7), CORAL)
    _text(slide, "How to run it", Inches(7.05), Inches(4.7), Inches(5.5), Inches(0.3), size=10, bold=True, color=GREY)
    _text(slide, "Nightly score → top 20% ranked by calibrated risk → segment-specific journey → 10% randomised holdout to measure real uplift.", Inches(7.05), Inches(5.0), Inches(5.5), Inches(1.0), size=11.5, color=INK)
    _footer_number(slide, 9)

    # ---------------------------------------------------------------- Slide 10
    slide = prs.slides.add_slide(blank)
    _header(slide, "The programme pays for itself — value weighting is the multiplier", "Top 20% by expected value at risk, full 5,000-customer base; assumptions stated, sensitivity tested.")
    _kpi(slide, Inches(0.6), Inches(1.55), Inches(2.85), "Net benefit", f"Rs. {planning['net_benefit'] / 1e5:.1f} L", "annual, 25% uplift", GREEN)
    _kpi(slide, Inches(3.6), Inches(1.55), Inches(2.85), "ROI", f"{planning['roi'] * 100:.0f}%", "net / campaign cost", GREEN)
    _kpi(slide, Inches(0.6), Inches(3.0), Inches(2.85), "Value at risk", f"Rs. {planning['value_at_risk_total'] / 1e5:.1f} L", "12-month contribution", CORAL)
    _kpi(slide, Inches(3.6), Inches(3.0), Inches(2.85), "Vs random targeting", f"+Rs. {planning['incremental_net_benefit_vs_random'] / 1e5:.1f} L", "value of ranking", NAVY)
    _fit_picture(slide, "28_cumulative_gains", Inches(6.75), Inches(1.45), Inches(6.05), Inches(4.35))
    _bullets(
        slide,
        [
            "Estimate on 1,000 held-out customers, scaled to 5,000.",
            f"Break-even uplift is {planning['break_even_uplift']:.0%}; risk-only targeting only breaks even.",
            "Next: randomised holdout to measure uplift, then re-fit quarterly.",
            "Guardrails: calibration drift, fairness by group, no causal claims.",
        ],
        Inches(0.6),
        Inches(4.75),
        Inches(5.9),
        Inches(1.9),
        size=10.5,
        spacing=5,
    )
    _footer_number(slide, 10)

    output = REPORTS / "Customer_Churn_Case_Study_Presentation.pptx"
    prs.save(output)
    return str(output)


if __name__ == "__main__":
    print(f"wrote {build()}")
