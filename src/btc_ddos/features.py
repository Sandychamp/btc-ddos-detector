"""Pre-processing and chi-square feature selection (Section IV-C of the paper)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config


@dataclass
class Preprocessor:
    """log1p -> MinMax -> SelectKBest(chi2) -> StandardScaler.

    * ``log1p(x / s)`` with ``s`` = per-column median of positive training
      values tames heavy tails and makes the transform unit-free (BTC amounts
      of 1e-6 and byte counts of 1e6 end up on comparable scales).
    * ``MinMaxScaler`` puts every feature in [0, 1]; chi-square needs
      non-negative inputs.
    * ``SelectKBest(chi2)`` keeps the ``k`` most class-dependent features,
      chi2 = sum((O - E)^2 / E).
    * ``StandardScaler`` centres the selected features for the neural nets.

    Everything is fitted on the training split only to avoid leakage.
    """

    k: int = config.DEFAULT_K_FEATURES
    feature_names_in: list[str] = field(default_factory=list)
    selected_features: list[str] = field(default_factory=list)
    chi2_scores: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.minmax = MinMaxScaler()
        self.selector: SelectKBest | None = None
        self.scaler = StandardScaler()

    # ------------------------------------------------------------------ #
    def _log(self, x: pd.DataFrame) -> np.ndarray:
        return np.log1p(x.to_numpy(dtype=np.float64).clip(min=0) / self.col_scale)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Preprocessor":
        self.feature_names_in = list(X.columns)
        arr = X.to_numpy(dtype=np.float64)
        self.col_scale = np.array([np.median(c[c > 0]) if (c > 0).any() else 1.0
                                   for c in arr.T])
        k = min(self.k, X.shape[1])
        Xm = self.minmax.fit_transform(self._log(X))
        self.selector = SelectKBest(chi2, k=k).fit(Xm, y)
        scores = np.nan_to_num(self.selector.scores_)
        self.chi2_scores = dict(sorted(zip(self.feature_names_in, map(float, scores)),
                                       key=lambda kv: kv[1], reverse=True))
        mask = self.selector.get_support()
        self.selected_features = [f for f, m in zip(self.feature_names_in, mask) if m]
        self.scaler.fit(self.selector.transform(Xm))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.selector is None:
            raise RuntimeError("Preprocessor is not fitted")
        X = X[self.feature_names_in]
        Xm = np.clip(self.minmax.transform(self._log(X)), 0, None)
        return self.scaler.transform(self.selector.transform(Xm)).astype(np.float32)

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------------ #
    def save(self, path: Path | str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path | str) -> "Preprocessor":
        return joblib.load(path)


def to_sequence(X: np.ndarray) -> np.ndarray:
    """(n, k) -> (n, k, 1): each selected feature becomes one time-step for Conv1D / LSTM."""
    return X.reshape((X.shape[0], X.shape[1], 1))
