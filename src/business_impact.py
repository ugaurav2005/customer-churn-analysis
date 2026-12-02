"""Business impact: value at risk, campaign economics and segment actions.

Key insight from the calibrated model: targeting purely by churn probability barely
breaks even, because a retention offer (Rs. 170 all-in) is close to the expected
12-month contribution margin of an average at-risk customer. Ranking by
**expected value at risk** (churn probability x customer value) concentrates the
budget on customers whose save is worth more than the offer.
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    ARTIFACTS,
    CONTACT_COST,
    CURRENCY,
    DATA_PROCESSED,
    FIG_DPI,
    FIGURES,
    GROSS_MARGIN,
    HORIZON_MONTHS,
    ID_COL,
    MODELS_DIR,
    RETENTION_OFFER_COST,
    RETENTION_UPLIFT,
    TARGET,
)
from src.economics import customer_value, random_targeting_case, retention_case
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

SEGMENT_ACTIONS = {
    ("High", "High"): "Named account manager, priority delivery promise and a personalised win-back offer within 7 days.",
    ("High", "Medium"): "Service-recovery call to resolve delivery/support issues, then a time-limited 15% loyalty voucher.",
    ("High", "Low"): "Low-cost re-engagement (app push + 10% coupon); suppress paid retargeting to protect margin.",
    ("Medium", "High"): "Proactive NPS outreach with early sale access and a bundle upgrade; no blanket discount.",
    ("Medium", "Medium"): "Automated lifecycle nudges and a first-order anniversary reward.",
    ("Medium", "Low"): "Email/push re-activation series; test free-shipping threshold instead of discounts.",
    ("Low", "High"): "Loyalty tier, referral rewards and exclusive product drops; protect with service SLAs.",
    ("Low", "Medium"): "Loyalty programme and personalised recommendations to lift basket size.",
    ("Low", "Low"): "Maintain low-cost automated engagement; do not spend manual retention budget.",
}


def _case_row(label: str, case: dict) -> dict:
    return {
        "Scenario": label,
        "Targeted": case["targeted"],
        "Expected churners": case["expected_churners"],
        "Expected saves": case["expected_saved_customers"],
        "Retained value": case["retained_value"],
        "Campaign cost": case["campaign_cost"],
        "Net benefit": case["net_benefit"],
        "ROI": case["roi"],
    }


def run_business_impact(prepared: dict, metrics: dict, segmentation: dict) -> dict:
    clean = prepared["clean"]
    bundle = joblib.load(MODELS_DIR / "churn_model.joblib")
    threshold = float(bundle["threshold"])
    model_name = bundle["model_name"]

    segments = pd.read_csv(DATA_PROCESSED / "segments.csv")
    scored = pd.DataFrame(
        {
            ID_COL: clean[ID_COL].values,
            "churn_probability": calibrated_probability(bundle, clean),
            "churn_actual": clean[TARGET].astype(int).values,
            "customer_value": customer_value(clean).to_numpy(),
        },
        index=clean.index,
    ).merge(segments, on=ID_COL, how="left")
    scored["expected_value_at_risk"] = scored["churn_probability"] * scored["customer_value"]

    test_index = prepared["X_test"].index
    held = scored.loc[test_index].copy()
    base_rate = float(held["churn_actual"].mean())
    avg_value = float(held["customer_value"].mean())
    scale = len(clean) / len(held)

    # --- Campaign definitions ------------------------------------------------
    at_risk = held[held["churn_probability"] >= threshold]
    at_risk_case = retention_case(at_risk["churn_probability"], at_risk["customer_value"])
    at_risk_random = random_targeting_case(len(at_risk), base_rate, avg_value)

    top_share = 0.20
    top_n = int(round(top_share * len(held)))

    top_risk = held.nlargest(top_n, "churn_probability")
    top_risk_case = retention_case(top_risk["churn_probability"], top_risk["customer_value"])
    top_random = random_targeting_case(top_n, base_rate, avg_value)

    top_value = held.nlargest(top_n, "expected_value_at_risk")
    top_value_case = retention_case(top_value["churn_probability"], top_value["customer_value"])

    high_confidence = held[held["churn_probability"] >= 0.50]
    high_conf_case = retention_case(high_confidence["churn_probability"], high_confidence["customer_value"])

    revenue_at_risk_held = float(held["expected_value_at_risk"].sum())
    break_even_uplift = top_value_case["campaign_cost"] / max(
        float((top_value["churn_probability"] * top_value["customer_value"]).sum()), 1e-9
    )

    scenarios = [
        _case_row("All customers above threshold", at_risk_case),
        _case_row("Top 20% by churn risk", top_risk_case),
        _case_row("Top 20% by expected value at risk", top_value_case),
        _case_row("Churn probability >= 0.50", high_conf_case),
        _case_row("Random 20% (status quo)", top_random),
    ]

    # --- Cumulative gains ----------------------------------------------------
    ranked = held.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    cumulative_churners = ranked["churn_actual"].cumsum() / ranked["churn_actual"].sum()
    share_targeted = np.arange(1, len(ranked) + 1) / len(ranked)
    capture_at_20 = float(cumulative_churners.iloc[top_n - 1])

    value_ranked = held.sort_values("expected_value_at_risk", ascending=False).reset_index(drop=True)
    value_capture = value_ranked["churn_actual"].cumsum() / value_ranked["churn_actual"].sum()
    capture_value_20 = float(value_capture.iloc[top_n - 1])

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.plot(share_targeted, cumulative_churners, color=CORAL, linewidth=2.6, label=f"{model_name} risk ranking")
    ax.plot(share_targeted, value_capture, color=NAVY, linewidth=2.2, linestyle="--", label="Expected-value ranking")
    ax.plot([0, 1], [0, 1], linestyle=":", color=GREY, linewidth=1.5, label="Random targeting")
    ax.axvline(top_share, color=NAVY, linestyle=":", linewidth=1.2)
    ax.annotate(
        f"Top 20% by risk captures {capture_at_20:.0%} of churners",
        (top_share, capture_at_20),
        xytext=(0.33, 0.50),
        textcoords="axes fraction",
        fontsize=9.5,
        fontweight="bold",
        color=CORAL,
        arrowprops={"arrowstyle": "->", "color": CORAL},
    )
    ax.annotate(
        f"Top 20% by value captures {capture_value_20:.0%}",
        (top_share, capture_value_20),
        xytext=(0.42, 0.28),
        textcoords="axes fraction",
        fontsize=9.5,
        fontweight="bold",
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY},
    )
    ax.set_xlabel("Share of customers targeted (ranked)")
    ax.set_ylabel("Share of churners captured")
    ax.set_title("Cumulative gains: risk ranking finds churners; value ranking funds the saves")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "28_cumulative_gains.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # --- Sensitivity ---------------------------------------------------------
    uplifts = [0.15, 0.25, 0.35]
    offers = [100.0, 150.0, 250.0]
    rows = []
    for uplift in uplifts:
        for offer in offers:
            case = retention_case(top_value["churn_probability"], top_value["customer_value"], uplift=uplift, offer=offer)
            rows.append(
                {
                    "uplift": f"{uplift:.0%}",
                    "offer_cost": offer,
                    "net_benefit_full_base": round(case["net_benefit"] * scale, 0),
                    "roi": case["roi"],
                }
            )
    sensitivity = pd.DataFrame(rows)
    (ARTIFACTS / "business_sensitivity.csv").write_text(sensitivity.to_csv(index=False), encoding="utf-8")

    pivot = sensitivity.pivot(index="uplift", columns="offer_cost", values="net_benefit_full_base")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    sns.heatmap(
        pivot.astype(float) / 100_000,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.8,
        cbar_kws={"label": "Net benefit (Rs. lakh)"},
        ax=ax,
    )
    ax.set_title("Net annual benefit — value-weighted top 20% campaign")
    ax.set_xlabel("Offer cost per targeted customer (Rs.)")
    ax.set_ylabel("Assumed retention uplift")
    fig.tight_layout()
    fig.savefig(FIGURES / "29_sensitivity_heatmap.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # --- Segment actions -----------------------------------------------------
    segment_rows = []
    for segment, group in scored.groupby("segment"):
        risk_tier = str(group["segment_risk_tier"].iloc[0])
        value_tier = str(group["segment_value_tier"].iloc[0])
        flagged = group[group["churn_probability"] >= threshold]
        segment_rows.append(
            {
                "segment": segment,
                "customers": int(len(group)),
                "share_of_base": round(len(group) / len(scored), 4),
                "avg_churn_probability": round(float(group["churn_probability"].mean()), 4),
                "at_risk_customers": int(len(flagged)),
                "at_risk_share": round(len(flagged) / len(group), 4),
                "observed_churn_rate": round(float(group["churn_actual"].mean()), 4),
                "avg_customer_value_12m": round(float(group["customer_value"].mean()), 0),
                "value_at_risk_12m": round(float(group["expected_value_at_risk"].sum()), 0),
                "risk_tier": risk_tier,
                "value_tier": value_tier,
                "recommended_action": SEGMENT_ACTIONS.get((risk_tier, value_tier), "Monitor only."),
            }
        )
    segment_table = pd.DataFrame(segment_rows).sort_values("value_at_risk_12m", ascending=False)
    (ARTIFACTS / "segment_actions.csv").write_text(segment_table.to_csv(index=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    ordered = segment_table.sort_values("value_at_risk_12m")
    bars = ax.barh(ordered["segment"], ordered["value_at_risk_12m"] / 100_000, color=NAVY)
    for bar, row in zip(bars, ordered.itertuples()):
        ax.annotate(
            f" Rs. {row.value_at_risk_12m / 100_000:.1f} L",
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("12-month value at risk (Rs. lakh)")
    ax.set_title("Where the revenue is at risk, by segment")
    ax.margins(x=0.16)
    fig.tight_layout()
    fig.savefig(FIGURES / "30_segment_value_at_risk.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    assumptions = {
        "currency": CURRENCY,
        "gross_margin_on_orders": GROSS_MARGIN,
        "horizon_months": HORIZON_MONTHS,
        "retention_offer_cost": RETENTION_OFFER_COST,
        "contact_cost": CONTACT_COST,
        "total_cost_per_targeted_customer": RETENTION_OFFER_COST + CONTACT_COST,
        "assumed_retention_uplift": RETENTION_UPLIFT,
        "average_12m_customer_value": round(avg_value, 0),
        "median_12m_customer_value": round(float(held["customer_value"].median()), 0),
        "holdout_churn_rate": round(base_rate, 4),
        "avg_order_value": round(float(clean["Avg_Order_Value"].mean()), 0),
        "avg_orders_per_month": round(float(clean["Orders_Per_Month"].mean()), 3),
        "clv_formula": "orders/month (capped at 3) x 12 months x AOV x 30% contribution margin",
    }

    summary = {
        "model": model_name,
        "threshold": round(threshold, 2),
        "assumptions": assumptions,
        "holdout": {
            "customers": int(len(held)),
            "at_risk_customers": int(len(at_risk)),
            "at_risk_share": round(len(at_risk) / len(held), 4),
            "expected_churners_identified": round(float(at_risk["churn_probability"].sum()), 1),
            "value_at_risk_12m": round(revenue_at_risk_held, 0),
            "campaign_on_all_at_risk": at_risk_case,
            "random_targeting_same_size": at_risk_random,
            "top_20pct_risk": top_risk_case,
            "top_20pct_value": top_value_case,
            "prob_ge_0.5": high_conf_case,
            "random_top_20pct": top_random,
            "capture_at_top_20pct": round(capture_at_20, 4),
            "capture_value_at_top_20pct": round(capture_value_20, 4),
            "lift_vs_random_top_20pct": round(capture_at_20 / top_share, 1),
            "break_even_uplift_top_20pct_value": round(float(break_even_uplift), 4),
            "avg_probability_top_20pct_value": round(float(top_value["churn_probability"].mean()), 4),
            "avg_value_top_20pct_value": round(float(top_value["customer_value"].mean()), 0),
        },
        "scenarios": scenarios,
        "full_base_planning": {
            "selection": "top 20% by expected 12-month value at risk (calibrated churn probability x customer value)",
            "customers": int(len(clean)),
            "scale_factor": round(scale, 3),
            "targeted_customers": int(round(top_value_case["targeted"] * scale)),
            "retained_value": round(top_value_case["retained_value"] * scale, 0),
            "campaign_cost": round(top_value_case["campaign_cost"] * scale, 0),
            "net_benefit": round(top_value_case["net_benefit"] * scale, 0),
            "roi": top_value_case["roi"],
            "random_targeting_net_benefit": round(top_random["net_benefit"] * scale, 0),
            "incremental_net_benefit_vs_random": round((top_value_case["net_benefit"] - top_random["net_benefit"]) * scale, 0),
            "value_at_risk_total": round(revenue_at_risk_held * scale, 0),
            "break_even_uplift": round(float(break_even_uplift), 4),
        },
        "segment_actions": segment_table.to_dict(orient="records"),
        "sensitivity": sensitivity.to_dict(orient="records"),
        "notes": [
            "Economics are estimated on the 1,000 held-out customers and scaled linearly to 5,000.",
            "Retention uplift is an assumption, not a measured causal effect; the sensitivity table shows the range.",
            "Customer value uses forward order revenue for 12 months at a 30% contribution margin.",
            "Risk-only targeting is shown for contrast: a blanket offer is close to break-even because the offer cost is large relative to average 12-month contribution value.",
        ],
    }
    (ARTIFACTS / "business_impact.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    from src.data_prep import prepare_data

    prepared = prepare_data()
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    segmentation = json.loads((ARTIFACTS / "segmentation_summary.json").read_text(encoding="utf-8"))
    print(json.dumps(run_business_impact(prepared, metrics, segmentation), indent=2, default=str)[:6000])
