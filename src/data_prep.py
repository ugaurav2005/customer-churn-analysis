"""Data loading, cleaning, validation, feature engineering and the train/test split.

The raw file supplied for the case study is a Markdown table (pipe-delimited)
because it was exported from the problem statement.  ``load_raw`` accepts both
that format and a normal comma-separated CSV.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACTS,
    BASE_CATEGORICAL,
    BASE_NUMERIC,
    DATA_PROCESSED,
    ID_COL,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    RAW_CSV_FILE,
    RAW_PIPE_FILE,
    SEED,
    TARGET,
    TEST_SIZE,
    WINSOR_COLUMNS,
)

CITY_ALIASES = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "banglore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "ncr": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "lucknow": "Lucknow",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
}
GENDER_ALIASES = {
    "male": "Male",
    "m": "Male",
    "man": "Male",
    "female": "Female",
    "f": "Female",
    "woman": "Female",
}
VALID_RANGES = {
    "Age": (18, 100),
    "Tenure_Months": (0, 120),
    "Total_Orders": (0, 500),
    "Avg_Order_Value": (1, 100_000),
    "Days_Since_Last_Order": (0, 3650),
    "Discount_Usage_Pct": (0, 100),
    "Website_Visits_Per_Month": (0, 1000),
    "Customer_Support_Calls": (0, 100),
    "Avg_Delivery_Delay_Days": (0, 365),
    "Satisfaction_Score": (1, 5),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read_pipe_table(path: Path) -> pd.DataFrame:
    rows: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"\|[\s\-|:]+\|", line):
            continue
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return pd.DataFrame(rows[1:], columns=rows[0])


def load_raw() -> pd.DataFrame:
    """Load the original case-study extract without altering any value."""
    if RAW_CSV_FILE.exists():
        df = pd.read_csv(RAW_CSV_FILE)
    elif RAW_PIPE_FILE.exists():
        df = _read_pipe_table(RAW_PIPE_FILE)
    else:
        raise FileNotFoundError("Raw customer dataset not found in data/raw/")
    df.columns = [str(c).strip() for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1])}
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Blank strings become real nulls.
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})

    log["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    log["duplicate_rows_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    log["duplicate_ids_removed"] = int(df[ID_COL].duplicated().sum())
    df = df.drop_duplicates(subset=[ID_COL], keep="first").copy()

    # Target: coerce to 0/1, drop rows that cannot be labelled (never drop valid rows).
    before = len(df)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    log["rows_without_valid_target"] = int(before - len(df))
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target contains values other than 0 and 1")

    # Normalise categorical text.
    df["Gender"] = (
        df["Gender"].astype(str).str.strip().str.lower().map(GENDER_ALIASES)
    )
    df["City"] = (
        df["City"].astype(str).str.strip().str.lower().map(CITY_ALIASES)
    )

    # Numeric coercion, rounding of count-like fields, then domain validation.
    coerced: dict[str, int] = {}
    invalid: dict[str, int] = {}
    count_like = [
        "Satisfaction_Score",
        "Age",
        "Tenure_Months",
        "Total_Orders",
        "Website_Visits_Per_Month",
        "Customer_Support_Calls",
    ]
    for col in BASE_NUMERIC:
        original = df[col]
        df[col] = pd.to_numeric(original, errors="coerce")
        coerced[col] = int((df[col].isna() & original.notna()).sum())
        if col in count_like:
            df[col] = df[col].round()
        low, high = VALID_RANGES[col]
        outside = (df[col] < low) | (df[col] > high)
        invalid[col] = int(outside.sum())
        df.loc[outside, col] = np.nan
    log["coerced_to_nan"] = {k: v for k, v in coerced.items() if v}
    log["out_of_domain_values_set_null"] = {k: v for k, v in invalid.items() if v}

    for col in count_like:
        df[col] = df[col].astype("Int64")
    df[TARGET] = df[TARGET].astype(int)

    log["rows_after_cleaning"] = int(len(df))
    log["missing_after"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    return df, log


def outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    """IQR outlier counts per numeric column (kept, never deleted)."""
    rows = []
    for col in BASE_NUMERIC:
        series = df[col].astype(float)
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < low) | (series > high)).sum())
        rows.append(
            {
                "feature": col,
                "q1": round(float(q1), 3),
                "q3": round(float(q3), 3),
                "lower_fence": round(float(low), 3),
                "upper_fence": round(float(high), 3),
                "outliers": count,
                "outlier_pct": round(100 * count / len(df), 2),
                "p99": round(float(series.quantile(0.99)), 3),
                "action": "retained (valid customer behaviour)"
                + (" | 99th-percentile cap used only in robustness check" if col in WINSOR_COLUMNS else ""),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    tenure = df["Tenure_Months"].astype(float).clip(lower=1)
    orders = df["Total_Orders"].astype(float).clip(lower=1)
    days_active = (tenure * 30.44).clip(lower=30.44)

    df["Orders_Per_Month"] = df["Total_Orders"].astype(float) / tenure
    df["Revenue_To_Date"] = df["Total_Orders"].astype(float) * df["Avg_Order_Value"].astype(float)
    df["Recency_Ratio"] = df["Days_Since_Last_Order"].astype(float) / days_active
    df["Visits_Per_Order"] = df["Website_Visits_Per_Month"].astype(float) / orders
    df["Support_Calls_Per_Order"] = df["Customer_Support_Calls"].astype(float) / orders
    df["Delivery_Delay_Flag"] = (df["Avg_Delivery_Delay_Days"].astype(float) >= 3).astype(int)
    df["High_Discount_Flag"] = (df["Discount_Usage_Pct"].astype(float) >= 40).astype(int)
    df["Low_Satisfaction_Flag"] = (df["Satisfaction_Score"].astype(float) <= 2).astype(int)
    return df


# ---------------------------------------------------------------------------
# Preprocessing / split
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, BASE_CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return [str(n) for n in preprocessor.get_feature_names_out()]


def prepare_data() -> dict:
    """Clean, split 80/20 (stratified), fit the preprocessor on train only."""
    raw = load_raw()
    clean, log = clean_data(raw)
    clean = engineer_features(clean)

    # X / y.  The identifier is never a model feature.
    X = clean[MODEL_FEATURES].copy()
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype(float)
    y = clean[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    train_ids = clean.loc[X_train.index, ID_COL]
    test_ids = clean.loc[X_test.index, ID_COL]

    # Impute the deliverable dataset with TRAIN statistics only (no leakage).
    train_medians = X_train[NUMERIC_FEATURES].median()
    train_modes = X_train[BASE_CATEGORICAL].mode().iloc[0]
    deliverable = clean.copy()
    for col in NUMERIC_FEATURES:
        if col in train_medians.index:
            deliverable[col] = deliverable[col].fillna(train_medians[col])
    for col in BASE_CATEGORICAL:
        deliverable[col] = deliverable[col].fillna(train_modes[col])

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    deliverable.to_csv(DATA_PROCESSED / "customers_clean.csv", index=False)
    pd.concat([train_ids, X_train, y_train], axis=1).to_csv(DATA_PROCESSED / "train.csv", index=False)
    pd.concat([test_ids, X_test, y_test], axis=1).to_csv(DATA_PROCESSED / "test.csv", index=False)

    outliers = outlier_report(clean)
    outliers.to_csv(ARTIFACTS / "outlier_report.csv", index=False)

    log.update(
        {
            "engineered_features": [
                "Orders_Per_Month",
                "Revenue_To_Date",
                "Recency_Ratio",
                "Visits_Per_Order",
                "Support_Calls_Per_Order",
                "Delivery_Delay_Flag",
                "High_Discount_Flag",
                "Low_Satisfaction_Flag",
            ],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "model_features": MODEL_FEATURES,
            "outlier_rows_total": int(outliers["outliers"].sum()),
            "outliers_retained_note": (
                "Rows with extreme but valid behaviour were retained. "
                "A 99th-percentile winsorised copy is used only to test linear-model "
                "robustness; tree models do not require it."
            ),
        }
    )
    (ARTIFACTS / "preprocessing_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    return {
        "clean": clean,
        "deliverable": deliverable,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names(preprocessor),
        "log": log,
        "train_ids": train_ids,
        "test_ids": test_ids,
    }


if __name__ == "__main__":
    prepared = prepare_data()
    print(json.dumps(prepared["log"], indent=2))
