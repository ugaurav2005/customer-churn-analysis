"""Customer segmentation with K-Means and business profiling of each segment."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS, DATA_PROCESSED, FIG_DPI, FIGURES, ID_COL, SEED, TARGET

NAVY = "#1f3b73"
CORAL = "#e07a5f"
GREEN = "#81b29a"
SAND = "#f2cc8f"
GREY = "#8d99ae"
INK = "#2b2d42"
SEGMENT_COLORS = ["#1f3b73", "#e07a5f", "#81b29a", "#f2cc8f", "#8d99ae", "#6d597a"]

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

SEGMENT_FEATURES = [
    "Tenure_Months",
    "Total_Orders",
    "Avg_Order_Value",
    "Days_Since_Last_Order",
    "Discount_Usage_Pct",
    "Website_Visits_Per_Month",
    "Customer_Support_Calls",
    "Avg_Delivery_Delay_Days",
    "Satisfaction_Score",
]

RISK_LABELS = ["Low", "Medium", "High"]
VALUE_LABELS = ["Low", "Medium", "High"]
NAME_MAP = {
    ("High", "High"): "VIP at risk",
    ("High", "Medium"): "Flight-risk core",
    ("High", "Low"): "Disengaged low spenders",
    ("Medium", "High"): "High-value watchlist",
    ("Medium", "Medium"): "Steady mainstream",
    ("Medium", "Low"): "Cost-sensitive occasional",
    ("Low", "High"): "Loyal VIPs",
    ("Low", "Medium"): "Loyal core",
    ("Low", "Low"): "Stable low-value",
}


def _save(fig, name: str):
    fig.tight_layout()
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def run_segmentation(clean: pd.DataFrame) -> dict:
    df = clean.copy()
    scaler = StandardScaler()
    matrix = scaler.fit_transform(df[SEGMENT_FEATURES].astype(float))

    # Choose k by silhouette (business-actionable range 3..6).
    scores = {}
    inertias = {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(matrix)
        inertias[k] = float(model.inertia_)
        scores[k] = float(silhouette_score(matrix, labels, sample_size=min(3000, len(matrix)), random_state=SEED))

    candidates = [k for k in scores if 3 <= k <= 6]
    best_k = max(candidates, key=scores.get)
    best_overall = max(scores, key=scores.get)

    kmeans = KMeans(n_clusters=best_k, n_init=25, random_state=SEED)
    df["segment_id"] = kmeans.fit_predict(matrix)

    # Elbow + silhouette diagnostics ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(list(inertias), list(inertias.values()), marker="o", color=NAVY, linewidth=2.2)
    axes[0].axvline(best_k, color=CORAL, linestyle="--", label=f"Chosen k = {best_k}")
    axes[0].set_title("Elbow curve (within-cluster sum of squares)")
    axes[0].set_xlabel("Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()
    axes[1].plot(list(scores), list(scores.values()), marker="o", color=CORAL, linewidth=2.2)
    axes[1].axvline(best_k, color=NAVY, linestyle="--", label=f"Chosen k = {best_k}")
    axes[1].set_title("Silhouette score by k")
    axes[1].set_xlabel("Clusters (k)")
    axes[1].set_ylabel("Silhouette")
    axes[1].legend()
    _save(fig, "13_segmentation_k_selection")

    # Profile clusters ------------------------------------------------------
    profile = df.groupby("segment_id").agg(
        customers=(ID_COL, "count"),
        churn_rate=(TARGET, "mean"),
        tenure=("Tenure_Months", "mean"),
        orders=("Total_Orders", "mean"),
        avg_order_value=("Avg_Order_Value", "mean"),
        revenue=("Revenue_To_Date", "mean"),
        recency=("Days_Since_Last_Order", "mean"),
        discount=("Discount_Usage_Pct", "mean"),
        visits=("Website_Visits_Per_Month", "mean"),
        support_calls=("Customer_Support_Calls", "mean"),
        delay=("Avg_Delivery_Delay_Days", "mean"),
        satisfaction=("Satisfaction_Score", "mean"),
    ).reset_index()

    # Risk tier from churn rate, value tier from revenue per customer.
    profile["risk_tier"] = pd.qcut(profile["churn_rate"].rank(method="first"), 3, labels=RISK_LABELS)
    profile["value_tier"] = pd.qcut(profile["revenue"].rank(method="first"), 3, labels=VALUE_LABELS)
    profile["segment"] = [
        NAME_MAP[(str(r.risk_tier), str(r.value_tier))] for r in profile.itertuples()
    ]
    duplicates = profile["segment"].duplicated(keep=False)
    profile.loc[duplicates, "segment"] = profile.loc[duplicates, "segment"] + " (S" + profile.loc[duplicates, "segment_id"].astype(str) + ")"
    df["segment"] = df["segment_id"].map(profile.set_index("segment_id")["segment"])
    df["segment_risk_tier"] = df["segment_id"].map(profile.set_index("segment_id")["risk_tier"].astype(str))
    df["segment_value_tier"] = df["segment_id"].map(profile.set_index("segment_id")["value_tier"].astype(str))

    profile = profile.sort_values("churn_rate", ascending=False).reset_index(drop=True)
    profile["share"] = (profile["customers"].astype(float) / len(df)).round(4)
    profile["churn_rate"] = profile["churn_rate"].astype(float).round(4)
    for col in [
        "tenure",
        "orders",
        "avg_order_value",
        "revenue",
        "recency",
        "discount",
        "visits",
        "support_calls",
        "delay",
        "satisfaction",
    ]:
        profile[col] = profile[col].astype(float).round(2)

    # PCA view --------------------------------------------------------------
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(matrix)
    plot_df = pd.DataFrame({"pc1": coords[:, 0], "pc2": coords[:, 1], "segment": df["segment"].values})
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for i, (label, group) in enumerate(plot_df.groupby("segment")):
        ax.scatter(group["pc1"], group["pc2"], s=12, alpha=0.5, color=SEGMENT_COLORS[i % len(SEGMENT_COLORS)], label=f"{label} (n={len(group):,})", edgecolors="none")
    ax.set_title(f"K-Means segments in PCA space (k={best_k}, {pca.explained_variance_ratio_.sum():.0%} variance shown)")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend(markerscale=2, fontsize=8.5, loc="best")
    _save(fig, "14_segment_pca_scatter")

    # Churn rate + size by segment -----------------------------------------
    order = profile.sort_values("churn_rate", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].barh(order["segment"], order["churn_rate"], color=CORAL)
    for i, row in enumerate(order.itertuples()):
        axes[0].annotate(f" {row.churn_rate:.1%}", (row.churn_rate, i), va="center", fontsize=9)
    axes[0].axvline(float(df[TARGET].mean()), color=NAVY, linestyle="--", linewidth=1.3)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_title("Churn rate by segment")
    axes[0].margins(x=0.25)
    axes[1].barh(order["segment"], order["customers"], color=NAVY)
    for i, row in enumerate(order.itertuples()):
        axes[1].annotate(f" {row.customers:,} ({row.share:.0%})", (row.customers, i), va="center", fontsize=9)
    axes[1].set_title("Segment size")
    axes[1].margins(x=0.25)
    _save(fig, "15_segment_size_and_churn")

    # Normalised profile heatmap -------------------------------------------
    heat_cols = ["tenure", "orders", "avg_order_value", "revenue", "recency", "discount", "support_calls", "delay", "satisfaction", "churn_rate"]
    heat = profile.set_index("segment")[heat_cols].astype(float)
    normalised = ((heat - heat.min()) / (heat.max() - heat.min() + 1e-9)).astype(float)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.heatmap(normalised, annot=heat.round(1), fmt="", cmap="YlOrRd", linewidths=0.5, cbar_kws={"label": "Min-max scaled"}, ax=ax)
    ax.set_title("Segment profile (annotations = actual values)")
    ax.set_xlabel("")
    _save(fig, "16_segment_profile_heatmap")

    # Value vs risk bubble --------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    sizes = (40 + 460 * profile["share"] / profile["share"].max()).astype(float)
    scatter = ax.scatter(
        profile["churn_rate"].astype(float),
        profile["revenue"].astype(float),
        s=sizes,
        c=[SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i in range(len(profile))],
        alpha=0.85,
        edgecolors="white",
        linewidths=1.4,
    )
    for row in profile.itertuples():
        ax.annotate(row.segment, (row.churn_rate, row.revenue), xytext=(8, 6), textcoords="offset points", fontsize=8.5)
    ax.axvline(float(df[TARGET].mean()), color=GREY, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Churn rate")
    ax.set_ylabel("Lifetime revenue per customer (Rs.)")
    ax.set_title("Segment value-risk map (bubble size = share of base)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.margins(x=0.2, y=0.16)
    _save(fig, "17_segment_value_risk_map")

    profile.to_csv(ARTIFACTS / "segment_profiles.csv", index=False)
    df[[ID_COL, "segment_id", "segment", "segment_risk_tier", "segment_value_tier"]].to_csv(
        DATA_PROCESSED / "segments.csv", index=False
    )
    summary = {
        "chosen_k": int(best_k),
        "silhouette_by_k": {int(k): round(v, 4) for k, v in scores.items()},
        "silhouette_global_best_k": int(best_overall),
        "silhouette_global_best": round(float(scores[best_overall]), 4),
        "silhouette_chosen": round(float(scores[best_k]), 4),
        "selection_rule": (
            "k searched in 3-6 so that every segment is large enough to action; "
            "the k with the highest silhouette in that range was selected."
        ),
        "segments": profile.to_dict(orient="records"),
    }
    (ARTIFACTS / "segmentation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    from src.data_prep import prepare_data

    prepared = prepare_data()
    print(json.dumps(run_segmentation(prepared["clean"]), indent=2, default=str))
