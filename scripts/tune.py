"""Small grid search for hyper-parameters (the "Hyperparameter Tuning" box of Fig. 2).

Scores every combination on the validation split and writes the best settings
to reports/best_hparams.json, which train.py accepts via --hparams.

python scripts/tune.py --samples 30000 --epochs 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from btc_ddos import config, data  # noqa: E402
from btc_ddos.features import Preprocessor, to_sequence  # noqa: E402
from btc_ddos.pipeline import split  # noqa: E402

GRID = {
    "cnn": {"filters": [32, 64], "dropout": [0.2, 0.4], "lr": [1e-3, 3e-3]},
    "lstm": {"units": [32, 64], "dropout": [0.2, 0.4], "lr": [1e-3, 3e-3]},
    "hybrid": {"filters": [32, 64], "units": [32, 64], "lr": [1e-3, 3e-3]},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=30_000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--models", nargs="+", default=list(GRID))
    args = ap.parse_args()

    from tensorflow import keras

    from btc_ddos.models import build_model, set_seed

    df = data.load_dataset("synthetic", n_samples=args.samples)
    X_tr, X_va, _, y_tr, y_va, _ = split(df)
    pre = Preprocessor().fit(X_tr, y_tr)
    Str, Sva = to_sequence(pre.transform(X_tr)), to_sequence(pre.transform(X_va))

    best: dict[str, dict] = {}
    log = []
    for name in args.models:
        keys, values = zip(*GRID[name].items())
        best_acc = -1.0
        for combo in itertools.product(*values):
            hp = dict(zip(keys, combo))
            set_seed(config.SEED)
            model = build_model(name, Str.shape[1], **hp)
            h = model.fit(Str, y_tr, validation_data=(Sva, y_va), epochs=args.epochs,
                          batch_size=config.BATCH_SIZE, verbose=0,
                          callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
            acc = max(h.history["val_accuracy"])
            log.append({"model": name, **hp, "val_accuracy": acc})
            print(f"{name:7s} {hp} -> val_acc={acc:.4f}")
            if acc > best_acc:
                best_acc, best[name] = acc, hp

    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "best_hparams.json").write_text(json.dumps(best, indent=2))
    (config.REPORTS_DIR / "tuning_log.json").write_text(json.dumps(log, indent=2))
    print("\nBest:", json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
