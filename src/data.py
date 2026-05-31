"""Data layer — generation, ingestion, validation and cleaning.

Skill area: **Data Management (MGT7178)**.

This module owns everything to do with getting trustworthy data into the
pipeline: it synthesises a realistic credit-card dataset (so the repository is
fully runnable offline), validates it against a schema, and produces a cleaned
analysis-ready table. The synthetic generator is modelled on the well-known UCI
"Default of Credit Card Clients" dataset so the column semantics match the
academic literature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# --- Schema -----------------------------------------------------------------
# A lightweight contract describing the columns we expect and their valid range.
SCHEMA = {
    "limit_bal": (10_000, 1_000_000),
    "age": (18, 90),
    "sex": {1, 2},
    "education": {1, 2, 3, 4},
    "marriage": {1, 2, 3},
}


def generate_raw(n: int = 30_000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Generate a synthetic but realistic credit-card client dataset.

    The default probability is driven by a latent logistic function of credit
    utilisation, recent repayment delays and age, so the downstream models have
    genuine signal to learn (rather than pure noise).

    Parameters
    ----------
    n : int
        Number of client records to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Raw client-level table including the binary target column.
    """
    rng = np.random.default_rng(seed)

    limit_bal = rng.lognormal(mean=11.4, sigma=0.55, size=n).clip(10_000, 1_000_000)
    age = rng.normal(35, 9, size=n).clip(18, 90).round().astype(int)
    sex = rng.choice([1, 2], size=n, p=[0.4, 0.6])
    education = rng.choice([1, 2, 3, 4], size=n, p=[0.35, 0.45, 0.15, 0.05])
    marriage = rng.choice([1, 2, 3], size=n, p=[0.45, 0.50, 0.05])

    # Repayment status for the last 6 months: -1 = paid duly, >=1 = months late.
    pay = rng.integers(-1, 4, size=(n, 6))

    # Bill amounts correlate with the credit limit; payments correlate with bills.
    util = rng.beta(2, 3, size=n)  # credit utilisation ratio
    bill = (limit_bal[:, None] * util[:, None] *
            rng.uniform(0.6, 1.1, size=(n, 6))).round(2)
    pay_amt = (bill * rng.uniform(0.0, 0.4, size=(n, 6))).round(2)

    # Latent default risk: higher utilisation, more delays, younger -> riskier.
    delay = pay.clip(min=0).mean(axis=1)
    logit = (-4.4
             + 4.2 * util
             + 1.15 * delay
             - 0.022 * (age - 18)
             + rng.normal(0, 0.22, size=n))
    p_default = 1 / (1 + np.exp(-logit))
    default = (rng.uniform(size=n) < p_default).astype(int)

    df = pd.DataFrame({
        "client_id": np.arange(1, n + 1),
        "limit_bal": limit_bal.round(2),
        "sex": sex,
        "education": education,
        "marriage": marriage,
        "age": age,
    })
    for m in range(6):
        df[f"pay_{m}"] = pay[:, m]
    for m in range(6):
        df[f"bill_amt_{m}"] = bill[:, m]
    for m in range(6):
        df[f"pay_amt_{m}"] = pay_amt[:, m]
    df[config.TARGET] = default

    # Inject a little realistic messiness for the cleaning step to handle.
    miss_idx = rng.choice(n, size=int(0.01 * n), replace=False)
    df.loc[miss_idx, "age"] = np.nan
    dup = df.sample(50, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True)
    return df


def validate(df: pd.DataFrame) -> list[str]:
    """Validate a raw dataframe against SCHEMA. Returns a list of problems."""
    problems: list[str] = []
    for col, rule in SCHEMA.items():
        if col not in df.columns:
            problems.append(f"missing column: {col}")
            continue
        s = df[col].dropna()
        if isinstance(rule, tuple):
            lo, hi = rule
            if not s.between(lo, hi).all():
                problems.append(f"{col}: values outside [{lo}, {hi}]")
        elif isinstance(rule, set):
            bad = set(s.unique()) - rule
            if bad:
                problems.append(f"{col}: unexpected categories {bad}")
    return problems


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw table: drop duplicates, impute missing, fix dtypes."""
    df = df.drop_duplicates(subset="client_id").copy()
    df["age"] = df["age"].fillna(df["age"].median()).astype(int)
    cat_cols = ["sex", "education", "marriage"]
    df[cat_cols] = df[cat_cols].astype("category")
    return df.reset_index(drop=True)


def build(n: int = 30_000) -> pd.DataFrame:
    """Full data step: generate -> persist raw -> validate -> clean -> persist."""
    raw = generate_raw(n=n)
    raw.to_csv(config.RAW_FILE, index=False)
    issues = validate(raw)
    if issues:
        print("Schema warnings:", issues)
    clean_df = clean(raw)
    clean_df.to_csv(config.PROCESSED_FILE, index=False)
    return clean_df


def load_clean() -> pd.DataFrame:
    """Load the cleaned dataset, building it first if necessary."""
    if not config.PROCESSED_FILE.exists():
        return build()
    df = pd.read_csv(config.PROCESSED_FILE)
    df[["sex", "education", "marriage"]] = df[["sex", "education", "marriage"]].astype("category")
    return df
