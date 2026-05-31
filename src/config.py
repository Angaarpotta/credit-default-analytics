"""Central configuration: paths and shared constants.

Keeping configuration in one module (rather than scattering magic strings
through the codebase) is a basic data-management practice: there is a single
source of truth for where data lives and how the pipeline is parameterised.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"

RAW_FILE = DATA_RAW / "credit_clients.csv"
PROCESSED_FILE = DATA_PROCESSED / "credit_clean.csv"

TARGET = "default_next_month"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Business economics used by the decision-analysis stage (see src/decision.py).
# Approving a customer who defaults costs us the exposed balance; approving a
# good customer earns interest/fees. Values are illustrative but realistic.
PROFIT_PER_GOOD = 1_000.0     # expected profit from a repaid account
LOSS_PER_DEFAULT = 5_000.0    # expected loss from a defaulted account

for _d in (DATA_RAW, DATA_PROCESSED, FIGURES, METRICS):
    _d.mkdir(parents=True, exist_ok=True)
