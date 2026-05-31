"""Model evaluation and reporting.

Skill areas: **Statistics for Business (MGT7177)** and
**AI in Business & Society (MGT7181)**.

Computes discrimination/calibration metrics and produces the figures used in
the README. The fairness slice (approval/default rates by demographic group)
operationalises the responsible-AI themes from the AI in Business module.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    RocCurveDisplay, classification_report, confusion_matrix,
    roc_auc_score,
)

from . import config


def evaluate(pipe, X_test, y_test) -> dict:
    """Return a dictionary of headline metrics for a fitted pipeline."""
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "precision_default": float(report["1"]["precision"]),
        "recall_default": float(report["1"]["recall"]),
        "f1_default": float(report["1"]["f1-score"]),
        "accuracy": float(report["accuracy"]),
    }


def save_metrics(metrics: dict, name: str) -> None:
    path = config.METRICS / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2))


def plot_roc(pipe, X_test, y_test, name: str = "roc_curve") -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_title("ROC — credit default classifier")
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"{name}.png", dpi=120)
    plt.close(fig)


def plot_confusion(pipe, X_test, y_test, name: str = "confusion_matrix") -> None:
    pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No default", "Default"])
    ax.set_yticklabels(["No default", "Default"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"{name}.png", dpi=120)
    plt.close(fig)


def fairness_slice(df: pd.DataFrame, pred_col: str = "prediction") -> pd.DataFrame:
    """Approval and observed default rates by sex — a simple fairness audit."""
    g = df.groupby("sex", observed=True).agg(
        n=("client_id", "size"),
        predicted_default_rate=(pred_col, "mean"),
        actual_default_rate=(config.TARGET, "mean"),
    )
    return g.reset_index()
