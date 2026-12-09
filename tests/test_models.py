import numpy as np
import pytest

from btc_ddos import config, data
from btc_ddos.models import (build_lstm_autoencoder, build_model, predict_attack_proba,
                             reconstruction_error)

N_FEAT = 10


@pytest.mark.parametrize("name,out_dim", [("cnn", 2), ("lstm", 1), ("hybrid", 1)])
def test_model_shapes(name, out_dim):
    m = build_model(name, N_FEAT)
    assert m.input_shape == (None, N_FEAT, 1)
    assert m.output_shape == (None, out_dim)
    p = predict_attack_proba(m, np.random.rand(5, N_FEAT, 1).astype("float32"))
    assert p.shape == (5,) and ((p >= 0) & (p <= 1)).all()


def test_hybrid_has_parallel_branches():
    m = build_model("hybrid", N_FEAT)
    types = {type(l).__name__ for l in m.layers}
    assert {"Conv1D", "LSTM", "Concatenate"} <= types
    fusion = m.get_layer("fusion")
    assert len(fusion.input) == 2  # CNN branch + LSTM branch


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("transformer", N_FEAT)


def test_autoencoder_reconstruction_error():
    ae = build_lstm_autoencoder(N_FEAT)
    x = np.random.rand(4, N_FEAT, 1).astype("float32")
    assert ae.output_shape == (None, N_FEAT, 1)
    re = reconstruction_error(ae, x)
    assert re.shape == (4,) and (re >= 0).all()


def test_end_to_end_training_and_detector(tmp_path):
    """Tiny full pipeline run: trains, saves, reloads and predicts."""
    from btc_ddos.detector import DDoSDetector
    from btc_ddos.pipeline import train_all

    summary = train_all(n_samples=3000, models=("hybrid",), epochs=2, baselines=False,
                        out_models=tmp_path / "models", out_reports=tmp_path / "reports")
    assert summary["results"]["hybrid"]["accuracy"] > 0.7
    assert (tmp_path / "reports" / "metrics.json").exists()
    assert (tmp_path / "reports" / "figures" / "roc_curves.png").exists()

    det = DDoSDetector.load("hybrid", models_dir=tmp_path / "models")
    sample = data.generate_synthetic(50, seed=9)[config.CORE_FEATURES]  # core columns only
    res = det.predict(sample)
    assert len(res) == 50
    assert set(res["prediction"]) <= {"Normal", "DDoS"}
    assert res["attack_probability"].between(0, 1).all()

    with pytest.raises(ValueError):
        det.predict(sample.drop(columns=["in_btc"]))
