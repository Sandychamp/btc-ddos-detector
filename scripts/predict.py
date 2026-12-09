"""Score a CSV of Bitcoin transactions with a trained model.

The CSV needs the seven core columns:
indegree, outdegree, in_btc, out_btc, total_btc, mean_in_btc, mean_out_btc

Example
-------
python scripts/predict.py data/sample_transactions.csv --model hybrid --out predictions.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from btc_ddos.detector import DDoSDetector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--model", default="hybrid", choices=["cnn", "lstm", "hybrid"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", type=Path, help="write predictions to this CSV")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    det = DDoSDetector.load(args.model, threshold=args.threshold)
    res = det.predict(df)

    n_attack = (res["prediction"] == "DDoS").sum()
    print(f"Model: {args.model} | transactions: {len(res):,} | flagged as DDoS: {n_attack:,} "
          f"({100 * n_attack / max(len(res), 1):.1f}%)")
    cols = ["indegree", "outdegree", "in_btc", "out_btc", "attack_probability", "prediction"]
    if "label" in res.columns:
        acc = ((res["prediction"] == "DDoS").astype(int) == res["label"]).mean()
        print(f"Accuracy against the 'label' column: {acc:.4f}")
        cols.append("label")
    print(res[cols].head(15).to_string(index=False))
    if args.out:
        res.to_csv(args.out, index=False)
        print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
