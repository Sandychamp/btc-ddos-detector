"""Inference API: load a trained model and score new Bitcoin transactions.

>>> from btc_ddos import DDoSDetector
>>> det = DDoSDetector.load("hybrid")
>>> det.predict(df)          # DataFrame with attack_probability + prediction
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import add_derived_features
from .features import Preprocessor, to_sequence


class DDoSDetector:
    def __init__(self, model, preprocessor: Preprocessor, name: str,
                 threshold: float = 0.5) -> None:
        self.model = model
        self.pre = preprocessor
        self.name = name
        self.threshold = threshold

    @classmethod
    def load(cls, name: str = "hybrid", models_dir: Path | str = config.MODELS_DIR,
             threshold: float = 0.5) -> "DDoSDetector":
        from tensorflow import keras

        models_dir = Path(models_dir)
        path = models_dir / f"{name}.keras"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python scripts/train.py` first.")
        model = keras.models.load_model(path)
        pre = Preprocessor.load(models_dir / "preprocessor.joblib")
        return cls(model, pre, name, threshold)

    # ------------------------------------------------------------------ #
    def _prepare(self, df: pd.DataFrame) -> np.ndarray:
        missing_core = [c for c in config.CORE_FEATURES if c not in df.columns]
        if missing_core:
            raise ValueError(f"Input is missing required columns: {missing_core}")
        df = add_derived_features(df[config.CORE_FEATURES + [
            c for c in df.columns if c not in config.CORE_FEATURES]])
        X = pd.DataFrame(index=df.index)
        for col in self.pre.feature_names_in:
            if col in df.columns:
                X[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            elif col in self.pre.selected_features:
                raise ValueError(f"Selected feature '{col}' is missing from the input")
            else:
                X[col] = 0.0  # dropped by chi2 selection, value is irrelevant
        return to_sequence(self.pre.transform(X))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.model.predict(self._prepare(df), batch_size=1024, verbose=0)
        return p[:, 1] if p.shape[-1] == 2 else p.ravel()

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        prob = self.predict_proba(df)
        out = df.copy()
        out["attack_probability"] = prob.round(6)
        out["prediction"] = np.where(prob >= self.threshold, "DDoS", "Normal")
        return out
