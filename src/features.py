"""Feature engineering and unsupervised structure discovery.

Skill area: **Data Mining (MGT7216)**.

Turns raw monthly columns into informative features (utilisation, repayment
trends, delinquency counts) and discovers customer segments with K-means so the
modelling and decision stages can reason about distinct behavioural groups.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import config


PAY_COLS = [f"pay_{m}" for m in range(6)]
BILL_COLS = [f"bill_amt_{m}" for m in range(6)]
PAYAMT_COLS = [f"pay_amt_{m}" for m in range(6)]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived behavioural features from the raw monthly columns."""
    out = df.copy()
    out["avg_bill"] = out[BILL_COLS].mean(axis=1)
    out["avg_pay"] = out[PAYAMT_COLS].mean(axis=1)
    out["utilisation"] = (out["avg_bill"] / out["limit_bal"]).clip(0, 2)
    # Share of billed amount actually repaid (capped to keep it well-behaved).
    out["repay_ratio"] = (out["avg_pay"] / out["avg_bill"].replace(0, np.nan)).fillna(0).clip(0, 2)
    out["months_delayed"] = (out[PAY_COLS] >= 1).sum(axis=1)
    out["max_delay"] = out[PAY_COLS].max(axis=1)
    # Trend: is the most recent delay worse than the earliest one?
    out["delay_trend"] = out["pay_0"] - out["pay_5"]
    return out


def feature_columns() -> list[str]:
    """The model input columns (numeric + engineered + encoded categoricals)."""
    return [
        "limit_bal", "age", "utilisation", "repay_ratio",
        "months_delayed", "max_delay", "delay_trend",
        "avg_bill", "avg_pay",
        "sex", "education", "marriage",
    ]


def add_segments(df: pd.DataFrame, k: int = 4) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    """Cluster customers into behavioural segments using K-means.

    Returns the dataframe with a ``segment`` column plus the fitted model and
    scaler so the same transform can be reapplied at scoring time.
    """
    seg_feats = ["utilisation", "repay_ratio", "months_delayed", "limit_bal"]
    scaler = StandardScaler()
    X = scaler.fit_transform(df[seg_feats])
    km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE)
    df = df.copy()
    df["segment"] = km.fit_predict(X)
    return df, km, scaler
