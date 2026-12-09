"""Generate the synthetic Bitcoin transaction dataset as CSV.

python scripts/generate_data.py --samples 100000 --out data/processed/synthetic_transactions.csv
python scripts/generate_data.py --samples 200 --out data/sample_transactions.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from btc_ddos import config  # noqa: E402
from btc_ddos.data import generate_synthetic  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", type=Path, default=config.PROCESSED_DIR / "synthetic_transactions.csv")
    args = ap.parse_args()

    df = generate_synthetic(args.samples, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.8f")
    print(f"{len(df):,} rows -> {args.out}")
    print(df["attack_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
