"""Decision analysis — turning predictions into a lending policy.

Skill areas: **Data-Driven Decision Making / D3M (MGT7180)** and
**Marketing Analytics (MGT7215)**.

A good probability model is only useful if it informs a decision. This module
converts default probabilities into an approve/decline policy by optimising the
expected profit threshold (a cost-sensitive analogue of the goal-programming
work in D3M) and ranks customer segments for targeting using an AHP-style
weighted score (the multi-criteria method from the D3M coursework).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def expected_profit(threshold: float, proba: np.ndarray, y_true: np.ndarray) -> float:
    """Expected profit of approving every applicant below ``threshold`` risk.

    Approving a non-defaulter earns ``PROFIT_PER_GOOD``; approving a defaulter
    costs ``LOSS_PER_DEFAULT``. Declined applicants contribute nothing.
    """
    approve = proba < threshold
    good = approve & (y_true == 0)
    bad = approve & (y_true == 1)
    return good.sum() * config.PROFIT_PER_GOOD - bad.sum() * config.LOSS_PER_DEFAULT


def optimise_threshold(proba: np.ndarray, y_true: np.ndarray,
                       grid: int = 101) -> tuple[float, pd.DataFrame]:
    """Search the probability threshold that maximises expected profit.

    Returns the best threshold and the full profit curve for plotting. This is
    the cost-sensitive decision rule that links the ML output to a concrete
    business objective, mirroring the goal-programming optimisation in D3M.
    """
    thresholds = np.linspace(0.01, 0.99, grid)
    profits = [expected_profit(t, proba, y_true) for t in thresholds]
    curve = pd.DataFrame({"threshold": thresholds, "expected_profit": profits})
    best = curve.loc[curve["expected_profit"].idxmax(), "threshold"]
    return float(best), curve


# --- AHP-style multi-criteria segment prioritisation ------------------------
# Criteria weights derived from a pairwise-comparison exercise (the AHP method
# used in the D3M report). They sum to 1 and encode management priorities.
AHP_WEIGHTS = {
    "size": 0.20,            # larger segments = more opportunity
    "low_risk": 0.45,        # prefer creditworthy segments
    "profitability": 0.35,   # prefer higher-balance / higher-margin segments
}


def prioritise_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Rank behavioural segments for targeting using AHP-weighted scoring."""
    g = df.groupby("segment", observed=True).agg(
        size=("client_id", "size"),
        default_rate=(config.TARGET, "mean"),
        avg_limit=("limit_bal", "mean"),
    ).reset_index()

    # Normalise each criterion to [0, 1]; risk is inverted (lower is better).
    norm = pd.DataFrame({"segment": g["segment"]})
    norm["size"] = g["size"] / g["size"].max()
    norm["low_risk"] = 1 - (g["default_rate"] / g["default_rate"].max())
    norm["profitability"] = g["avg_limit"] / g["avg_limit"].max()

    g["ahp_score"] = sum(norm[c] * w for c, w in AHP_WEIGHTS.items())
    return g.sort_values("ahp_score", ascending=False).reset_index(drop=True)
