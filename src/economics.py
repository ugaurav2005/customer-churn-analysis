"""Unit economics for the retention business case (all amounts in INR)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CONTACT_COST,
    GROSS_MARGIN,
    HORIZON_MONTHS,
    RETENTION_OFFER_COST,
    RETENTION_UPLIFT,
)


def forward_revenue(frame: pd.DataFrame, horizon: int = HORIZON_MONTHS) -> pd.Series:
    """Expected order revenue over the next ``horizon`` months.

    Orders per month are extrapolated from observed behaviour and capped at
    3 orders/month so a handful of extreme customers cannot dominate.
    """
    orders_per_month = frame["Orders_Per_Month"].astype(float).clip(0, 3)
    return (
        orders_per_month
        * horizon
        * frame["Avg_Order_Value"].astype(float)
        * (frame["Tenure_Months"].astype(float) > 0)
    )


def customer_value(frame: pd.DataFrame, horizon: int = HORIZON_MONTHS) -> pd.Series:
    """Contribution margin expected from a customer over the horizon."""
    return forward_revenue(frame, horizon) * GROSS_MARGIN


def campaign_cost(n: int, offer: float = RETENTION_OFFER_COST, contact: float = CONTACT_COST) -> float:
    return float(n) * (offer + contact)


def retention_case(
    probabilities,
    values,
    uplift: float = RETENTION_UPLIFT,
    offer: float = RETENTION_OFFER_COST,
    contact: float = CONTACT_COST,
) -> dict:
    """Expected value of targeting every customer in ``probabilities``."""
    prob = np.asarray(probabilities, dtype=float).ravel()
    value = np.asarray(values, dtype=float).ravel()
    n = len(prob)
    expected_churners = float(prob.sum())
    saved_customers = expected_churners * uplift
    retained_value = float((prob * uplift * value).sum())
    cost = campaign_cost(n, offer, contact)
    return {
        "targeted": int(n),
        "expected_churners": round(expected_churners, 1),
        "expected_saved_customers": round(saved_customers, 1),
        "retained_value": round(retained_value, 0),
        "campaign_cost": round(cost, 0),
        "net_benefit": round(retained_value - cost, 0),
        "roi": round((retained_value - cost) / cost, 2) if cost else 0.0,
    }


def random_targeting_case(n: int, base_rate: float, avg_value: float, uplift: float = RETENTION_UPLIFT) -> dict:
    """Expected value of targeting ``n`` customers at random (the status quo)."""
    expected_churners = n * base_rate
    retained_value = expected_churners * uplift * avg_value
    cost = campaign_cost(n)
    return {
        "targeted": int(n),
        "expected_churners": round(expected_churners, 1),
        "expected_saved_customers": round(expected_churners * uplift, 1),
        "retained_value": round(retained_value, 0),
        "campaign_cost": round(cost, 0),
        "net_benefit": round(retained_value - cost, 0),
        "roi": round((retained_value - cost) / cost, 2) if cost else 0.0,
    }
