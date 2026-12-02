"""Exploratory data analysis: churn rate, segment cuts and 12 business charts."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ARTIFACTS, BASE_NUMERIC, FIG_DPI, FIGURES, TARGET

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
        "axes.facecolor": "white",
        "axes.edgecolor": "#d8dee9",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "font.size": 10,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

TENURE_BINS = [0, 6, 12, 24, 36, 48, 60]
TENURE_LABELS = ["1-6", "7-12", "13-24", "25-36", "37-48", "49-60"]
RECENCY_BINS = [0, 15, 30, 45, 60, 90, 180]
RECENCY_LABELS = ["1-15", "16-30", "31-45", "46-60", "61-90", "90+"]
DELAY_BINS = [-0.01, 1, 2, 3, 5, 10]
DELAY_LABELS = ["<=1", "1-2", "2-3", "3-5", "5+"]
DISC_BINS = [0, 10, 20, 30, 40, 50, 100]
DISC_LABELS = ["0-10", "10-20", "20-30", "30-40", "40-50", "50+"]


def _save(fig, name: str):
    fig.tight_layout()
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    table = (
        df.groupby(column, observed=True)[TARGET]
        .agg(churn_rate="mean", customers="count")
        .reset_index()
        .rename(columns={column: "group"})
    )
    table["churn_rate"] = table["churn_rate"].round(4)
    return table


def _bar_rate(ax, table, color=CORAL, label_every=1):
    bars = ax.bar(table["group"].astype(str), table["churn_rate"], color=color, width=0.7)
    ax.axhline(0, color=INK, linewidth=0.8)
    for i, (bar, row) in enumerate(zip(bars, table.itertuples())):
        ax.annotate(
            f"{row.churn_rate:.1%}\n(n={row.customers:,})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    ax.set_ylabel("Churn rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.margins(y=0.18)


def run_eda(clean: pd.DataFrame) -> dict:
    df = clean.copy()
    overall = float(df[TARGET].mean())
    summary: dict = {
        "customers": int(len(df)),
        "churned": int(df[TARGET].sum()),
        "retained": int((1 - df[TARGET]).sum()),
        "churn_rate": round(overall, 4),
        "avg_order_value": round(float(df["Avg_Order_Value"].mean()), 2),
        "median_order_value": round(float(df["Avg_Order_Value"].median()), 2),
        "avg_tenure_months": round(float(df["Tenure_Months"].mean()), 1),
        "avg_orders": round(float(df["Total_Orders"].mean()), 2),
        "avg_satisfaction": round(float(df["Satisfaction_Score"].mean()), 2),
        "historical_revenue": round(float(df["Revenue_To_Date"].sum()), 0),
        "revenue_of_churned": round(float(df.loc[df[TARGET] == 1, "Revenue_To_Date"].sum()), 0),
    }

    # 1. Target distribution -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    counts = df[TARGET].value_counts().sort_index()
    axes[0].bar(["Retained (0)", "Churned (1)"], counts.values, color=[GREEN, CORAL], width=0.6)
    for i, value in enumerate(counts.values):
        axes[0].annotate(
            f"{value:,}\n{value / len(df):.1%}",
            (i, value),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=INK,
        )
    axes[0].set_title("Customer churn is a minority class (18.1%)")
    axes[0].set_ylabel("Customers")
    axes[0].set_ylim(0, counts.max() * 1.22)

    wedges, _, autotexts = axes[1].pie(
        counts.values,
        labels=["Retained", "Churned"],
        colors=[GREEN, CORAL],
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
        textprops={"fontsize": 10},
    )
    for text in autotexts:
        text.set_color("white")
        text.set_fontweight("bold")
    axes[1].text(0, 0, f"{overall:.1%}\nchurn", ha="center", va="center", fontsize=14, fontweight="bold")
    axes[1].set_title("Churn share of the customer base")
    _save(fig, "01_churn_target_distribution")

    # 2. Churn by city and gender -------------------------------------------
    city = _rate_table(df, "City").sort_values("churn_rate", ascending=False)
    gender = _rate_table(df, "Gender")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].barh(city["group"][::-1], city["churn_rate"][::-1], color=NAVY)
    for i, row in enumerate(city.iloc[::-1].itertuples()):
        axes[0].annotate(f" {row.churn_rate:.1%}  (n={row.customers:,})", (row.churn_rate, i), va="center", fontsize=9)
    axes[0].axvline(overall, color=CORAL, linestyle="--", linewidth=1.4, label=f"Overall {overall:.1%}")
    axes[0].set_xlim(0, max(city.churn_rate) * 1.38)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_title("Churn rate by city")
    axes[0].legend(loc="lower right")
    axes[0].invert_yaxis()

    bars = axes[1].bar(gender["group"], gender["churn_rate"], color=[CORAL, NAVY], width=0.55)
    for bar, row in zip(bars, gender.itertuples()):
        axes[1].annotate(
            f"{row.churn_rate:.1%}\n(n={row.customers:,})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].axhline(overall, color=GREY, linestyle="--", linewidth=1.3)
    axes[1].set_ylim(0, max(gender.churn_rate) * 1.35)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1].set_title("Churn rate by gender")
    _save(fig, "02_churn_by_city_gender")
    summary["churn_by_city"] = city.set_index("group")["churn_rate"].to_dict()
    summary["churn_by_gender"] = gender.set_index("group")["churn_rate"].to_dict()

    # 3. Satisfaction --------------------------------------------------------
    sat = _rate_table(df, "Satisfaction_Score")
    pivot = df.pivot_table(index="Satisfaction_Score", columns=TARGET, values="Customer_ID", aggfunc="count").fillna(0)
    fig, ax1 = plt.subplots(figsize=(9.5, 4.7))
    bottom = np.zeros(len(pivot))
    for col, color, label in [(0, GREEN, "Retained"), (1, CORAL, "Churned")]:
        ax1.bar(pivot.index.astype(str), pivot[col], bottom=bottom, color=color, label=label, width=0.62)
        bottom += pivot[col].values
    ax1.set_ylabel("Customers")
    ax1.set_xlabel("Satisfaction score (1 = very dissatisfied, 5 = very satisfied)")
    ax1.set_title("Low satisfaction is the strongest churn signal")
    ax2 = ax1.twinx()
    ax2.plot(sat["group"].astype(str), sat["churn_rate"], color=INK, marker="o", linewidth=2.4, label="Churn rate")
    for x, row in enumerate(sat.itertuples()):
        ax2.annotate(f"{row.churn_rate:.1%}", (x, row.churn_rate), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, fontweight="bold")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(0, max(sat.churn_rate) * 1.3)
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    _save(fig, "03_churn_by_satisfaction")
    summary["churn_by_satisfaction"] = dict(zip(sat["group"].astype(int).astype(str), sat["churn_rate"]))
    summary["satisfaction_1_vs_5_lift"] = round(float(sat.churn_rate.iloc[0] / sat.churn_rate.iloc[-1]), 1)

    # 4. Tenure --------------------------------------------------------------
    df["Tenure_Bucket"] = pd.cut(df["Tenure_Months"], TENURE_BINS, labels=TENURE_LABELS)
    tenure = _rate_table(df, "Tenure_Bucket")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    _bar_rate(ax, tenure, color=NAVY)
    ax.axhline(overall, color=CORAL, linestyle="--", linewidth=1.4, label=f"Overall {overall:.1%}")
    ax.set_title("Churn falls as tenure grows (onboarding is the risk window)")
    ax.set_xlabel("Tenure (months)")
    ax.legend()
    _save(fig, "04_churn_by_tenure")
    summary["churn_by_tenure"] = dict(zip(tenure["group"].astype(str), tenure["churn_rate"]))
    summary["tenure_first_year_vs_later"] = round(
        float(df.loc[df.Tenure_Months <= 12, TARGET].mean()), 3
    ), round(float(df.loc[df.Tenure_Months > 12, TARGET].mean()), 3)

    # 5. Recency -------------------------------------------------------------
    df["Recency_Bucket"] = pd.cut(df["Days_Since_Last_Order"], RECENCY_BINS, labels=RECENCY_LABELS)
    recency = _rate_table(df, "Recency_Bucket")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    _bar_rate(ax, recency, color=CORAL)
    ax.axhline(overall, color=INK, linestyle="--", linewidth=1.3, label=f"Overall {overall:.1%}")
    ax.set_title("Long gaps since the last order are the clearest behavioural warning")
    ax.set_xlabel("Days since last order")
    ax.legend()
    _save(fig, "05_churn_by_recency")
    summary["churn_by_recency"] = dict(zip(recency["group"].astype(str), recency["churn_rate"]))

    # 6. Delivery delay ------------------------------------------------------
    df["Delay_Bucket"] = pd.cut(df["Avg_Delivery_Delay_Days"], DELAY_BINS, labels=DELAY_LABELS)
    delay = _rate_table(df, "Delay_Bucket")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    _bar_rate(ax, delay, color=SAND)
    ax.axhline(overall, color=CORAL, linestyle="--", linewidth=1.3, label=f"Overall {overall:.1%}")
    ax.set_title("Churn rises with average delivery delay")
    ax.set_xlabel("Average delivery delay (days)")
    ax.legend()
    _save(fig, "06_churn_by_delivery_delay")
    summary["churn_by_delay"] = dict(zip(delay["group"].astype(str), delay["churn_rate"]))

    # 7. Support calls -------------------------------------------------------
    df["Calls_Bucket"] = df["Customer_Support_Calls"].clip(upper=4).astype(int)
    calls = _rate_table(df, "Calls_Bucket")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    _bar_rate(ax, calls, color=GREEN)
    ax.axhline(overall, color=CORAL, linestyle="--", linewidth=1.3, label=f"Overall {overall:.1%}")
    ax.set_title("Customers who call support repeatedly churn far more")
    ax.set_xlabel("Support calls (4+ grouped)")
    ax.legend()
    _save(fig, "07_churn_by_support_calls")
    summary["churn_by_support_calls"] = dict(zip(calls["group"].astype(str), calls["churn_rate"]))

    # 8. Discount usage ------------------------------------------------------
    df["Discount_Bucket"] = pd.cut(df["Discount_Usage_Pct"], DISC_BINS, labels=DISC_LABELS)
    disc = _rate_table(df, "Discount_Bucket")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    _bar_rate(ax, disc, color=NAVY)
    ax.axhline(overall, color=CORAL, linestyle="--", linewidth=1.3, label=f"Overall {overall:.1%}")
    ax.set_title("Heavy discount dependence is linked to slightly higher churn")
    ax.set_xlabel("Share of orders placed with a discount")
    ax.legend()
    _save(fig, "08_churn_by_discount")
    summary["churn_by_discount"] = dict(zip(disc["group"].astype(str), disc["churn_rate"]))

    # 9. Correlation heatmap -------------------------------------------------
    corr = df[BASE_NUMERIC + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.5, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.6,
        vmax=0.6,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_title("Correlation structure: no severe multicollinearity (|r| < 0.45)")
    _save(fig, "09_correlation_heatmap")
    summary["correlation_with_churn"] = (
        corr[TARGET].drop(TARGET).round(3).sort_values().to_dict()
    )

    # 10. Spending behaviour -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sns.boxplot(data=df, x=TARGET, y="Avg_Order_Value", hue=TARGET, palette=[GREEN, CORAL], ax=axes[0], legend=False, showfliers=False)
    axes[0].set_xticks([0, 1], ["Retained", "Churned"])
    axes[0].set_title("Average order value is similar across churn")
    axes[0].set_ylabel("Average order value (Rs.)")
    axes[0].set_xlabel("")
    sns.boxplot(data=df, x=TARGET, y="Total_Orders", hue=TARGET, palette=[GREEN, CORAL], ax=axes[1], legend=False, showfliers=False)
    axes[1].set_xticks([0, 1], ["Retained", "Churned"])
    axes[1].set_title("Churners have placed fewer orders")
    axes[1].set_ylabel("Total orders")
    axes[1].set_xlabel("")
    _save(fig, "10_monetary_behaviour_by_churn")

    # 11. Orders vs recency --------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for value, color, label in [(0, GREEN, "Retained"), (1, CORAL, "Churned")]:
        subset = df[df[TARGET] == value]
        ax.scatter(
            subset["Days_Since_Last_Order"],
            subset["Total_Orders"],
            s=14,
            alpha=0.45,
            color=color,
            label=label,
            edgecolors="none",
        )
    ax.set_xlabel("Days since last order")
    ax.set_ylabel("Total orders")
    ax.set_title("Churned customers cluster in the high-recency / low-orders corner")
    ax.legend(markerscale=2.4)
    _save(fig, "11_orders_vs_recency_scatter")

    # 12. Driver lift chart --------------------------------------------------
    drivers = [
        ("Satisfaction <= 2", df["Satisfaction_Score"] <= 2),
        ("Recency > 90 days", df["Days_Since_Last_Order"] > 90),
        ("Avg delay >= 3 days", df["Avg_Delivery_Delay_Days"] >= 3),
        ("Support calls >= 3", df["Customer_Support_Calls"] >= 3),
        ("Tenure <= 6 months", df["Tenure_Months"] <= 6),
        ("Discount >= 40%", df["Discount_Usage_Pct"] >= 40),
        ("Orders <= 2", df["Total_Orders"] <= 2),
    ]
    rows = []
    for label, mask in drivers:
        exposed = float(df.loc[mask, TARGET].mean())
        rest = float(df.loc[~mask, TARGET].mean())
        rows.append({"driver": label, "exposed": exposed, "rest": rest, "lift_pp": (exposed - rest) * 100, "n": int(mask.sum())})
    lift = pd.DataFrame(rows).sort_values("lift_pp")
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    colors = [CORAL if value > 0 else GREEN for value in lift["lift_pp"]]
    ax.barh(lift["driver"], lift["lift_pp"], color=colors)
    for i, row in enumerate(lift.itertuples()):
        ax.annotate(f"{row.exposed:.1%} vs {row.rest:.1%}", (row.lift_pp, i), xytext=(4 if row.lift_pp > 0 else -4, 0), textcoords="offset points", va="center", ha="left" if row.lift_pp > 0 else "right", fontsize=8.5)
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_xlabel("Churn-rate difference vs customers without the condition (percentage points)")
    ax.set_title("Business-readable churn drivers (exposed vs rest)")
    ax.margins(x=0.22)
    _save(fig, "12_churn_driver_lift")
    summary["driver_lift"] = lift.assign(exposed=lift.exposed.round(3), rest=lift.rest.round(3), lift_pp=lift.lift_pp.round(1)).to_dict(orient="records")

    (ARTIFACTS / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    from src.data_prep import prepare_data

    prepared = prepare_data()
    print(json.dumps(run_eda(prepared["clean"]), indent=2, default=str))
