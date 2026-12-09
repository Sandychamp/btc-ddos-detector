"""End-to-end training pipeline (Fig. 2 of the paper).

dataset -> preprocessing -> chi2 feature selection -> CNN / LSTM / Hybrid
-> 80/20 evaluation -> model comparison
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from . import config, data, evaluate
from .features import Preprocessor, to_sequence

log = logging.getLogger("btc_ddos")


def split(df: pd.DataFrame, seed: int = config.SEED):
    """Stratified 80/20 train/test split, then 10% of train for validation."""
    feats = data.feature_columns(df)
    X, y = df[feats], df[config.LABEL_COL].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE,
                                              stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=config.VAL_SIZE,
                                              stratify=y_tr, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def _latency_ms(fn, X: np.ndarray, repeats: int = 3) -> float:
    """Average milliseconds per 1,000 transactions."""
    X = X[:5000]
    fn(X)  # warm-up
    t = time.perf_counter()
    for _ in range(repeats):
        fn(X)
    return (time.perf_counter() - t) / repeats / len(X) * 1000 * 1000


def train_all(source: str = "synthetic", n_samples: int = 100_000,
              models: tuple[str, ...] = ("cnn", "lstm", "hybrid"),
              k: int = config.DEFAULT_K_FEATURES, epochs: int = config.EPOCHS,
              batch_size: int = config.BATCH_SIZE, baselines: bool = True,
              hparams: dict | None = None, out_models: Path = config.MODELS_DIR,
              out_reports: Path = config.REPORTS_DIR, seed: int = config.SEED) -> dict:
    from tensorflow import keras

    from .models import (build_lstm_autoencoder, build_model, predict_attack_proba,
                         reconstruction_error, set_seed)

    hparams = hparams or {}
    out_models, out_reports = Path(out_models), Path(out_reports)
    figs = out_reports / "figures"
    for d in (out_models, out_reports, figs):
        d.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    # 1. data ---------------------------------------------------------------
    df = data.load_dataset(source=source, n_samples=n_samples, seed=seed)
    log.info("Dataset: %s rows | attack share %.1f%%", f"{len(df):,}",
             100 * df[config.LABEL_COL].mean())
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(df, seed)

    # 2. preprocessing + chi-square selection --------------------------------
    pre = Preprocessor(k=k).fit(X_tr, y_tr)
    pre.save(out_models / "preprocessor.joblib")
    log.info("Selected %d/%d features: %s", len(pre.selected_features),
             len(pre.feature_names_in), pre.selected_features)
    evaluate.plot_chi2_scores(pre.chi2_scores, pre.selected_features, figs / "chi2_scores.png")

    Xtr, Xva, Xte = pre.transform(X_tr), pre.transform(X_va), pre.transform(X_te)
    Str, Sva, Ste = to_sequence(Xtr), to_sequence(Xva), to_sequence(Xte)
    n_feat = Xtr.shape[1]

    results: dict[str, dict] = {}
    roc_inputs: dict[str, tuple] = {}

    # 3. deep models -----------------------------------------------------------
    for name in models:
        set_seed(seed)
        model = build_model(name, n_feat, **hparams.get(name, {}))
        cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PATIENCE,
                                             restore_best_weights=True),
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)]
        t0 = time.perf_counter()
        hist = model.fit(Str, y_tr, validation_data=(Sva, y_va), epochs=epochs,
                         batch_size=batch_size, callbacks=cbs, verbose=2)
        train_s = time.perf_counter() - t0

        prob = predict_attack_proba(model, Ste)
        m = evaluate.compute_metrics(y_te, prob)
        m["train_seconds"] = round(train_s, 1)
        m["epochs_run"] = len(hist.history["loss"])
        m["params"] = int(model.count_params())
        m["latency_ms_per_1k"] = round(_latency_ms(
            lambda a: model.predict(a, batch_size=1024, verbose=0), Ste), 2)
        results[name] = m
        roc_inputs[name] = (y_te, prob)

        model.save(out_models / f"{name}.keras")
        hist_clean = {k2: [float(v) for v in vals] for k2, vals in hist.history.items()
                      if k2 != "learning_rate"}
        (out_reports / f"history_{name}.json").write_text(json.dumps(hist_clean, indent=1))
        evaluate.plot_history(hist_clean, name, figs / f"history_{name}.png")
        evaluate.plot_confusion(m["confusion_matrix"], name, figs / f"confusion_{name}.png")
        log.info("%-7s acc=%.4f f1=%.4f auc=%.4f", name, m["accuracy"], m["f1"], m["roc_auc"])

    # 4. baselines ------------------------------------------------------------
    if baselines:
        # classical ML baseline on the same selected features
        rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
        t0 = time.perf_counter()
        rf.fit(Xtr, y_tr)
        prob = rf.predict_proba(Xte)[:, 1]
        m = evaluate.compute_metrics(y_te, prob)
        m["train_seconds"] = round(time.perf_counter() - t0, 1)
        m["latency_ms_per_1k"] = round(_latency_ms(rf.predict_proba, Xte), 2)
        results["random_forest"] = m
        roc_inputs["random_forest"] = (y_te, prob)

        # unsupervised LSTM autoencoder, trained on normal traffic only (eq. 4)
        set_seed(seed)
        ae = build_lstm_autoencoder(n_feat)
        t0 = time.perf_counter()
        ae.fit(Str[y_tr == 0], Str[y_tr == 0], validation_data=(Sva[y_va == 0], Sva[y_va == 0]),
               epochs=epochs, batch_size=batch_size, verbose=2,
               callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
        theta = float(np.percentile(reconstruction_error(ae, Sva[y_va == 0]), 95))
        re = reconstruction_error(ae, Ste)
        # squash RE into a (0,1) score so it can share the ROC plot; RE>theta <=> score>=0.5
        score = re / (re + theta)
        m = evaluate.compute_metrics(y_te, score, threshold=0.5)
        m["reconstruction_threshold"] = theta
        m["train_seconds"] = round(time.perf_counter() - t0, 1)
        results["lstm_autoencoder"] = m
        roc_inputs["lstm_autoencoder"] = (y_te, score)
        ae.save(out_models / "lstm_autoencoder.keras")

    # 5. comparison -------------------------------------------------------------
    evaluate.plot_roc(roc_inputs, figs / "roc_curves.png")
    evaluate.plot_comparison(results, figs / "model_comparison.png")

    summary = {
        "source": source,
        "n_rows": int(len(df)),
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "attack_share": float(df[config.LABEL_COL].mean()),
        "features_in": pre.feature_names_in,
        "selected_features": pre.selected_features,
        "chi2_scores": pre.chi2_scores,
        "results": results,
    }
    (out_reports / "metrics.json").write_text(json.dumps(summary, indent=2))
    (out_reports / "results.md").write_text(results_table(results))
    return summary


def results_table(results: dict[str, dict]) -> str:
    rows = ["| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Normal P / R / F1 | DDoS P / R / F1 |",
            "|---|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        n, a = m["per_class"]["Normal"], m["per_class"]["DDoS"]
        rows.append(
            f"| {evaluate.LABELS.get(name, name)} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | "
            f"{n['precision']:.4f} / {n['recall']:.4f} / {n['f1']:.4f} | "
            f"{a['precision']:.4f} / {a['recall']:.4f} / {a['f1']:.4f} |")
    return "\n".join(rows) + "\n"
