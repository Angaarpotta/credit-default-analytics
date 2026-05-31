"""Predictive modelling.

Skill areas: **Advanced Analytics & Machine Learning (MGT7179)** and
**Statistics for Business (MGT7177)**.

Provides a preprocessing + model pipeline and a small model-selection routine
comparing an interpretable logistic regression (the statistician's baseline)
against a gradient-boosted ensemble (the ML workhorse), evaluated with
stratified cross-validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import feature_columns

CAT_FEATURES = ["sex", "education", "marriage"]


def _preprocessor(num_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])


def build_pipeline(kind: str = "gb") -> Pipeline:
    """Return an end-to-end sklearn Pipeline for the chosen model family."""
    feats = feature_columns()
    num_features = [c for c in feats if c not in CAT_FEATURES]
    pre = _preprocessor(num_features)
    if kind == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    elif kind == "gb":
        clf = GradientBoostingClassifier(random_state=config.RANDOM_STATE, n_estimators=120, max_depth=3)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("pre", pre), ("clf", clf)])


def split(df: pd.DataFrame):
    """Stratified train/test split on the engineered feature matrix."""
    X = df[feature_columns()]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE,
        stratify=y, random_state=config.RANDOM_STATE,
    )


def cross_validate(df: pd.DataFrame) -> dict[str, float]:
    """Compare candidate models with 5-fold stratified CV (ROC-AUC)."""
    X = df[feature_columns()]
    y = df[config.TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    scores = {}
    for kind in ("logreg", "gb"):
        auc = cross_val_score(build_pipeline(kind), X, y, cv=cv, scoring="roc_auc")
        scores[kind] = float(np.mean(auc))
    return scores
