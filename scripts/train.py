"""Train CNN, LSTM and Hybrid CNN-LSTM models and write all reports.

Examples
--------
python scripts/train.py                          # synthetic data, all models
python scripts/train.py --source cic             # CIC-DDoS2019 CSVs in data/raw/
python scripts/train.py --models hybrid --epochs 10 --samples 20000
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from btc_ddos import config  # noqa: E402
from btc_ddos.pipeline import results_table, train_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["synthetic", "cic"], default="synthetic")
    ap.add_argument("--samples", type=int, default=100_000, help="rows for synthetic data")
    ap.add_argument("--models", nargs="+", default=["cnn", "lstm", "hybrid"],
                    choices=["cnn", "lstm", "hybrid"])
    ap.add_argument("--k", type=int, default=config.DEFAULT_K_FEATURES, help="features kept by chi2")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--no-baselines", action="store_true", help="skip Random Forest + autoencoder")
    ap.add_argument("--hparams", type=Path, help="JSON file from scripts/tune.py")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hparams = json.loads(args.hparams.read_text()) if args.hparams else None
    summary = train_all(source=args.source, n_samples=args.samples, models=tuple(args.models),
                        k=args.k, epochs=args.epochs, batch_size=args.batch_size,
                        baselines=not args.no_baselines, hparams=hparams, seed=args.seed)
    print("\nSelected features:", ", ".join(summary["selected_features"]))
    print("\n" + results_table(summary["results"]))
    print(f"Models  -> {config.MODELS_DIR}\nReports -> {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
