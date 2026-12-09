"""Data loading.

Two sources are supported:

1. **CIC-DDoS2019** (real network flows). Place the CSV files from
   https://www.unb.ca/cic/datasets/ddos-2019.html in ``data/raw/`` and the
   loader maps the flow features to the Bitcoin feature space using Table I of
   the paper (e.g. *Total Fwd Packets -> indegree*).
2. **Synthetic Bitcoin transactions** (default). A generator that simulates
   normal Bitcoin transactions and several DDoS / spam-flood behaviours in the
   same seven-feature schema, so the whole project runs out of the box with no
   download.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SATOSHI = 1e-8


# --------------------------------------------------------------------------- #
# Synthetic generator
# --------------------------------------------------------------------------- #
def _normal_transactions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Everyday payments: 1-3 inputs, usually 2 outputs (payment + change)."""
    indeg = 1 + rng.poisson(0.9, n)
    # most payments have 2 outputs, some 1, a few batch payouts
    outdeg = rng.choice([1, 2, 3, 4], size=n, p=[0.18, 0.66, 0.10, 0.06])
    batch = rng.random(n) < 0.03                      # exchanges' batch payouts
    outdeg = np.where(batch, rng.integers(5, 40, n), outdeg)

    in_btc = rng.lognormal(mean=-1.2, sigma=1.9, size=n)
    fee = (148 * indeg + 34 * outdeg + 10) * rng.lognormal(3.0, 0.8, n) * SATOSHI
    out_btc = np.clip(in_btc - fee, SATOSHI, None)
    return pd.DataFrame({"indegree": indeg, "outdegree": outdeg,
                         "in_btc": in_btc, "out_btc": out_btc, "fee": fee})


def _attack_transactions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Transactions emitted by botnet nodes during a DDoS / spam flood.

    Four behaviours are mixed (mirroring the reflection vs. exploitation split
    of CIC-DDoS2019):
      * dust_flood     - one input fanned out to many dust outputs
      * chain_spam     - 1-in / 1-out tiny self-transfers repeated rapidly
      * consolidation  - many dust inputs swept into one output
      * low_and_slow   - mimics normal traffic with only subtle shifts
                         (the hard cases that create overlap between classes)
    """
    kind = rng.choice(["dust_flood", "chain_spam", "consolidation", "low_and_slow"],
                      size=n, p=[0.33, 0.28, 0.24, 0.15])
    indeg = np.empty(n)
    outdeg = np.empty(n)
    in_btc = np.empty(n)

    m = kind == "dust_flood"
    indeg[m] = 1 + rng.poisson(0.3, m.sum())
    outdeg[m] = rng.integers(8, 120, m.sum())
    in_btc[m] = rng.lognormal(-5.0, 1.2, m.sum())

    m = kind == "chain_spam"
    indeg[m] = 1
    outdeg[m] = rng.choice([1, 2], m.sum(), p=[0.7, 0.3])
    in_btc[m] = rng.lognormal(-8.0, 1.0, m.sum())

    m = kind == "consolidation"
    indeg[m] = rng.integers(6, 80, m.sum())
    outdeg[m] = 1
    in_btc[m] = rng.lognormal(-6.0, 1.3, m.sum())

    m = kind == "low_and_slow"
    indeg[m] = 1 + rng.poisson(1.3, m.sum())
    outdeg[m] = rng.choice([1, 2, 3, 4, 5], m.sum(), p=[0.25, 0.35, 0.2, 0.1, 0.1])
    in_btc[m] = rng.lognormal(-4.5, 1.6, m.sum())

    # attackers pay minimum-relay fees to maximise the number of transactions
    fee = (148 * indeg + 34 * outdeg + 10) * rng.lognormal(0.3, 0.5, n) * SATOSHI
    fee = np.where(kind == "low_and_slow",
                   (148 * indeg + 34 * outdeg + 10) * rng.lognormal(0.8, 0.5, n) * SATOSHI,
                   fee)
    out_btc = np.clip(in_btc - fee, SATOSHI, None)
    return pd.DataFrame({"indegree": indeg, "outdegree": outdeg,
                         "in_btc": in_btc, "out_btc": out_btc, "fee": fee,
                         "attack_type": kind})


def generate_synthetic(n_samples: int = 100_000, attack_ratio: float = 0.45,
                       seed: int = config.SEED) -> pd.DataFrame:
    """Generate a labelled synthetic Bitcoin transaction dataset.

    Columns follow the Bitcoin side of Table I plus three *decoy* columns
    (``version``, ``locktime_flag``, ``hour``) that carry no signal. They are
    there so the chi-square feature selection step has something to reject.
    """
    rng = np.random.default_rng(seed)
    n_attack = int(n_samples * attack_ratio)
    n_normal = n_samples - n_attack

    normal = _normal_transactions(n_normal, rng)
    normal["attack_type"] = "normal"
    normal[config.LABEL_COL] = 0
    attack = _attack_transactions(n_attack, rng)
    attack[config.LABEL_COL] = 1

    df = pd.concat([normal, attack], ignore_index=True)
    df["total_btc"] = df["in_btc"] + df["out_btc"]
    df["mean_in_btc"] = df["in_btc"] / df["indegree"]
    df["mean_out_btc"] = df["out_btc"] / df["outdegree"]

    # decoy (non-informative) features
    df["version"] = rng.choice([1, 2], len(df), p=[0.2, 0.8])
    df["locktime_flag"] = rng.integers(0, 2, len(df))
    df["hour"] = rng.integers(0, 24, len(df))

    # measurement noise so the problem is not trivially separable
    # (one scale factor per row keeps in/out consistent, as in real data)
    scale = rng.lognormal(0.0, 0.15, len(df))
    for col in ["in_btc", "out_btc", "total_btc", "mean_in_btc", "mean_out_btc"]:
        df[col] = df[col] * scale

    # ~0.5 % label noise (mislabelled records exist in every real dataset)
    flip = rng.random(len(df)) < 0.005
    df.loc[flip, config.LABEL_COL] = 1 - df.loc[flip, config.LABEL_COL]

    df = df.drop(columns=["fee"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cols = config.CORE_FEATURES + ["version", "locktime_flag", "hour",
                                   "attack_type", config.LABEL_COL]
    return df[cols]


# --------------------------------------------------------------------------- #
# CIC-DDoS2019 loader
# --------------------------------------------------------------------------- #
def load_cicddos2019(raw_dir: Path | str = config.RAW_DIR,
                     max_rows_per_file: int | None = 200_000,
                     seed: int = config.SEED) -> pd.DataFrame:
    """Load CIC-DDoS2019 CSVs and map them to the Bitcoin feature space."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {raw_dir}. Download CIC-DDoS2019 from "
            "https://www.unb.ca/cic/datasets/ddos-2019.html or run with "
            "--source synthetic.")

    wanted = list(config.CIC_TO_BITCOIN) + ["Label"]
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False, nrows=None)
        df.columns = df.columns.str.strip()
        missing = [c for c in wanted if c not in df.columns]
        if missing:
            raise KeyError(f"{f.name} is missing columns: {missing}")
        df = df[wanted]
        if max_rows_per_file and len(df) > max_rows_per_file:
            df = df.sample(max_rows_per_file, random_state=seed)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns=config.CIC_TO_BITCOIN)
    df["attack_type"] = df["Label"].astype(str).str.strip()
    df[config.LABEL_COL] = (df["attack_type"].str.upper() != "BENIGN").astype(int)
    df = df.drop(columns=["Label"])
    return df


# --------------------------------------------------------------------------- #
# Cleaning + feature engineering (shared by both sources)
# --------------------------------------------------------------------------- #
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove inf/NaN rows, negative values and exact duplicates."""
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    num = df.select_dtypes(include="number").columns.drop(config.LABEL_COL, errors="ignore")
    df = df[(df[num] >= 0).all(axis=1)]
    return df.drop_duplicates().reset_index(drop=True)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer ratio features from the seven core Bitcoin features."""
    df = df.copy()
    eps = 1e-12
    df["degree_ratio"] = df["outdegree"] / (df["indegree"] + eps)
    df["btc_ratio"] = df["out_btc"] / (df["in_btc"] + eps)
    df["total_degree"] = df["indegree"] + df["outdegree"]
    df["value_per_edge"] = df["total_btc"] / (df["total_degree"] + eps)
    df["btc_imbalance"] = (df["in_btc"] - df["out_btc"]).abs()
    df["imbalance_per_edge"] = df["btc_imbalance"] / (df["total_degree"] + eps)
    return df


def load_dataset(source: str = "synthetic", n_samples: int = 100_000,
                 raw_dir: Path | str = config.RAW_DIR,
                 seed: int = config.SEED) -> pd.DataFrame:
    """Load, clean and feature-engineer a dataset. ``source`` is 'synthetic' or 'cic'."""
    if source == "synthetic":
        df = generate_synthetic(n_samples=n_samples, seed=seed)
    elif source == "cic":
        df = load_cicddos2019(raw_dir, seed=seed)
    else:
        raise ValueError("source must be 'synthetic' or 'cic'")
    return add_derived_features(clean(df))


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All candidate model input columns (numeric, excluding label/metadata)."""
    drop = {config.LABEL_COL, "attack_type"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
