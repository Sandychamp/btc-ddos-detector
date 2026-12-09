"""Central configuration: paths, feature mapping and default hyper-parameters."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42

# --------------------------------------------------------------------------- #
# Table I of the paper: CIC-DDoS2019 network-flow feature -> Bitcoin feature
# --------------------------------------------------------------------------- #
CIC_TO_BITCOIN = {
    "Total Fwd Packets": "indegree",
    "Total Backward Packets": "outdegree",
    "Total Length of Fwd Packets": "in_btc",
    "Total Length of Bwd Packets": "out_btc",
    "Flow Duration": "total_btc",
    "Flow Bytes/s": "mean_in_btc",
    "Flow Packets/s": "mean_out_btc",
}

CORE_FEATURES = list(CIC_TO_BITCOIN.values())

# Features engineered from the core seven (available for both data sources)
DERIVED_FEATURES = [
    "degree_ratio",       # outdegree / indegree  (fan-out behaviour)
    "btc_ratio",          # out_btc / in_btc
    "value_per_edge",     # total_btc / (indegree + outdegree)
    "btc_imbalance",      # |in_btc - out_btc|  (fee proxy)
    "total_degree",       # indegree + outdegree (proxy for tx size)
    "imbalance_per_edge", # btc_imbalance / total_degree (fee-rate proxy)
]

LABEL_COL = "label"          # 0 = normal, 1 = DDoS / spam
CLASS_NAMES = ["Normal", "DDoS"]

# --------------------------------------------------------------------------- #
# Training defaults (override on the CLI or with scripts/tune.py)
# --------------------------------------------------------------------------- #
DEFAULT_K_FEATURES = 10
TEST_SIZE = 0.20            # 80/20 split as in the paper
VAL_SIZE = 0.10             # carved out of the training split
BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 1e-3
PATIENCE = 5
