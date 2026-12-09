"""Per-attack-type detection rate of the trained models on the test split.

python scripts/analyze.py            # after scripts/train.py (synthetic data)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from btc_ddos import config, data, evaluate  # noqa: E402
from btc_ddos.features import Preprocessor, to_sequence  # noqa: E402
from btc_ddos.pipeline import split  # noqa: E402


def main() -> None:
    from tensorflow import keras

    from btc_ddos.models import predict_attack_proba

    summary = json.loads((config.REPORTS_DIR / "metrics.json").read_text())
    df = data.load_dataset(summary["source"], n_samples=summary["n_rows"])
    _, _, X_te, _, _, y_te = split(df)
    kinds = df.loc[X_te.index, "attack_type"].to_numpy()
    pre = Preprocessor.load(config.MODELS_DIR / "preprocessor.joblib")
    S = to_sequence(pre.transform(X_te))

    # regenerate the chi-square figure from the saved scores
    evaluate.plot_chi2_scores(summary["chi2_scores"], summary["selected_features"],
                              config.FIGURES_DIR / "chi2_scores.png")

    table = {}
    for name in ("cnn", "lstm", "hybrid"):
        model = keras.models.load_model(config.MODELS_DIR / f"{name}.keras")
        pred = (predict_attack_proba(model, S) >= 0.5).astype(int)
        # share of rows classified as their (true) label, per generating behaviour
        table[evaluate.LABELS[name]] = pd.Series(pred == y_te).groupby(kinds).mean()
    res = pd.DataFrame(table)
    res["n_test_rows"] = pd.Series(kinds).value_counts()
    res = res.sort_values(evaluate.LABELS["hybrid"])
    print(res.round(4).to_string())
    (config.REPORTS_DIR / "attack_type_accuracy.md").write_text(
        "| Behaviour | " + " | ".join(res.columns) + " |\n|" + "---|" * (len(res.columns) + 1) + "\n" +
        "\n".join(f"| {k} | " + " | ".join(f"{row[c]:.4f}" for c in res.columns[:-1])
                  + f" | {int(row['n_test_rows']):,} |" for k, row in res.iterrows()) + "\n")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [c for c in res.columns if c != "n_test_rows"]
    y = np.arange(len(res))
    h = 0.8 / len(names)
    for i, n in enumerate(names):
        key = [k for k, v in evaluate.LABELS.items() if v == n][0]
        ax.barh(y + (i - 1) * h, res[n], h * 0.9, color=evaluate.COLORS[key], label=n)
    ax.set_yticks(y, res.index)
    ax.set_xlim(max(0, res[names].min().min() - 0.05), 1.0)
    ax.set_xlabel("share of test rows classified correctly")
    ax.grid(axis="y", visible=False)
    ax.set_title("Detection accuracy by transaction behaviour", loc="left")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "attack_type_accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
