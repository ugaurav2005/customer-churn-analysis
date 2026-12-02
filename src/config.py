"""Central configuration for the Customer Churn case study.

Every path, modelling constant and business assumption lives here so the
notebook, the pipeline and the Streamlit app stay consistent.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
FIGURES = PROJECT_ROOT / "reports" / "figures"
REPORTS = PROJECT_ROOT / "reports"

RAW_PIPE_FILE = DATA_RAW / "sigmoid_ecommerce_churn_practice.csv"
RAW_CSV_FILE = DATA_RAW / "ecommerce_customers.csv"

for _folder in (DATA_PROCESSED, ARTIFACTS, MODELS_DIR, FIGURES, REPORTS):
    _folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "Churn"
ID_COL = "Customer_ID"

BASE_NUMERIC = [
    "Age",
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

# Behavioural ratios created in data_prep.engineer_features
ENGINEERED_NUMERIC = [
    "Orders_Per_Month",
    "Revenue_To_Date",
    "Recency_Ratio",
    "Visits_Per_Order",
    "Support_Calls_Per_Order",
    "Delivery_Delay_Flag",
    "High_Discount_Flag",
    "Low_Satisfaction_Flag",
]

BASE_CATEGORICAL = ["Gender", "City"]

NUMERIC_FEATURES = BASE_NUMERIC + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = BASE_CATEGORICAL
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Continuous columns winsorised at the 99th percentile for the linear baseline.
# Extreme values are legitimate high-value customers, so rows are never dropped.
WINSOR_COLUMNS = ["Avg_Order_Value", "Avg_Delivery_Delay_Days", "Website_Visits_Per_Month"]

# ---------------------------------------------------------------------------
# Business assumptions (INR). All of them are restated in the report.
# ---------------------------------------------------------------------------
CURRENCY = "INR"
GROSS_MARGIN = 0.30            # contribution margin on an order
RETENTION_OFFER_COST = 150.0   # discount/voucher given to a targeted customer
CONTACT_COST = 20.0            # e-mail/SMS/app-push cost per targeted customer
RETENTION_UPLIFT = 0.25        # share of targeted at-risk customers who stay
HORIZON_MONTHS = 12            # value horizon for the retention business case
DAYS_PER_MONTH = 30.44
HIGH_RISK_THRESHOLD = 0.50     # churn probability used to define "at risk"
HIGH_VALUE_QUANTILE = 0.75     # top 25% monetary value = high value

FIG_DPI = 110
