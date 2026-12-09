"""Model architectures from Section V of the paper.

* ``build_cnn``    - Conv1D + BatchNorm + MaxPooling + Flatten + softmax (eq. 2)
* ``build_lstm``   - stacked LSTM with a sigmoid output
* ``build_hybrid`` - **parallel** CNN and LSTM branches, concatenated, dense
                     layers, sigmoid output (Section V-C)
* ``build_lstm_autoencoder`` - unsupervised LSTM autoencoder; a transaction is
                     flagged when its reconstruction error RE > theta (eq. 4)
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402

from . import config  # noqa: E402

MODEL_NAMES = ("cnn", "lstm", "hybrid")


def _metrics():
    return ["accuracy"]


def build_cnn(n_features: int, filters: int = 64, dropout: float = 0.3,
              lr: float = config.LEARNING_RATE) -> keras.Model:
    inp = keras.Input(shape=(n_features, 1), name="features")
    x = layers.Conv1D(filters, 3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Conv1D(filters * 2, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(2, activation="softmax", name="class_probs")(x)
    model = keras.Model(inp, out, name="CNN")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=_metrics())
    return model


def build_lstm(n_features: int, units: int = 64, dropout: float = 0.3,
               lr: float = config.LEARNING_RATE) -> keras.Model:
    inp = keras.Input(shape=(n_features, 1), name="features")
    x = layers.LSTM(units, return_sequences=True)(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(units // 2)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid", name="attack_prob")(x)
    model = keras.Model(inp, out, name="LSTM")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=_metrics())
    return model


def build_hybrid(n_features: int, filters: int = 64, units: int = 64,
                 dropout: float = 0.3, lr: float = config.LEARNING_RATE) -> keras.Model:
    inp = keras.Input(shape=(n_features, 1), name="features")

    # CNN branch - local / spatial patterns between neighbouring features
    c = layers.Conv1D(filters, 3, padding="same", activation="relu")(inp)
    c = layers.BatchNormalization()(c)
    c = layers.MaxPooling1D(2, padding="same")(c)
    c = layers.Conv1D(filters * 2, 3, padding="same", activation="relu")(c)
    c = layers.BatchNormalization()(c)
    c = layers.GlobalMaxPooling1D()(c)

    # LSTM branch - long-range dependencies across the feature sequence
    r = layers.LSTM(units, return_sequences=True)(inp)
    r = layers.LSTM(units // 2)(r)

    x = layers.Concatenate(name="fusion")([c, r])
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid", name="attack_prob")(x)
    model = keras.Model(inp, out, name="Hybrid_CNN_LSTM")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=_metrics())
    return model


def build_lstm_autoencoder(n_features: int, units: int = 32,
                           lr: float = config.LEARNING_RATE) -> keras.Model:
    inp = keras.Input(shape=(n_features, 1), name="features")
    z = layers.LSTM(units, name="encoder")(inp)
    x = layers.RepeatVector(n_features)(z)
    x = layers.LSTM(units, return_sequences=True, name="decoder")(x)
    out = layers.TimeDistributed(layers.Dense(1))(x)
    model = keras.Model(inp, out, name="LSTM_Autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model


BUILDERS = {"cnn": build_cnn, "lstm": build_lstm, "hybrid": build_hybrid}


def build_model(name: str, n_features: int, **hparams) -> keras.Model:
    if name not in BUILDERS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(BUILDERS)}")
    return BUILDERS[name](n_features, **hparams)


def uses_softmax(model: keras.Model) -> bool:
    return model.output_shape[-1] == 2


def predict_attack_proba(model: keras.Model, X_seq: np.ndarray,
                         batch_size: int = 1024) -> np.ndarray:
    """P(attack) for every row, whatever the output head (softmax or sigmoid)."""
    p = model.predict(X_seq, batch_size=batch_size, verbose=0)
    return p[:, 1] if p.shape[-1] == 2 else p.ravel()


def reconstruction_error(ae: keras.Model, X_seq: np.ndarray,
                         batch_size: int = 1024) -> np.ndarray:
    """RE_t = ||X_t - X_hat_t||^2 (eq. 4)."""
    rec = ae.predict(X_seq, batch_size=batch_size, verbose=0)
    return np.mean(np.square(X_seq - rec), axis=(1, 2))


def set_seed(seed: int = config.SEED) -> None:
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # pragma: no cover - older TF
        pass
