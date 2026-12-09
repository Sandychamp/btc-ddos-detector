import numpy as np
import pandas as pd
import pytest

from btc_ddos import config, data
from btc_ddos.features import Preprocessor, to_sequence
from btc_ddos.pipeline import split


@pytest.fixture(scope="module")
def df():
    return data.load_dataset("synthetic", n_samples=4000, seed=1)


def test_synthetic_schema_and_balance():
    raw = data.generate_synthetic(2000, seed=0)
    for col in config.CORE_FEATURES + [config.LABEL_COL, "attack_type"]:
        assert col in raw.columns
    assert set(raw[config.LABEL_COL].unique()) == {0, 1}
    assert 0.35 < raw[config.LABEL_COL].mean() < 0.55
    assert (raw[config.CORE_FEATURES] >= 0).all().all()


def test_generator_is_deterministic():
    a = data.generate_synthetic(500, seed=3)
    b = data.generate_synthetic(500, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_clean_removes_bad_rows():
    raw = data.generate_synthetic(200, seed=0)
    raw.loc[0, "in_btc"] = np.inf
    raw.loc[1, "out_btc"] = np.nan
    raw.loc[2, "indegree"] = -1
    out = data.clean(raw)
    assert len(out) <= len(raw) - 3
    assert np.isfinite(out[config.CORE_FEATURES].to_numpy()).all()


def test_derived_features(df):
    for col in config.DERIVED_FEATURES:
        assert col in df.columns
    np.testing.assert_allclose(df["total_degree"], df["indegree"] + df["outdegree"])


def test_split_is_stratified_80_20(df):
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(df)
    n = len(df)
    assert abs(len(y_te) / n - config.TEST_SIZE) < 0.01
    assert abs(y_te.mean() - y_tr.mean()) < 0.02
    assert set(X_tr.index).isdisjoint(X_te.index)


def test_chi2_selection_drops_decoys(df):
    X_tr, _, X_te, y_tr, _, _ = split(df)
    pre = Preprocessor(k=8).fit(X_tr, y_tr)
    assert len(pre.selected_features) == 8
    for decoy in ("version", "locktime_flag", "hour"):
        assert decoy not in pre.selected_features
    Xt = pre.transform(X_te)
    assert Xt.shape == (len(X_te), 8) and Xt.dtype == np.float32
    assert to_sequence(Xt).shape == (len(X_te), 8, 1)


def test_preprocessor_roundtrip(tmp_path, df):
    X_tr, _, X_te, y_tr, _, _ = split(df)
    pre = Preprocessor(k=6).fit(X_tr, y_tr)
    pre.save(tmp_path / "p.joblib")
    pre2 = Preprocessor.load(tmp_path / "p.joblib")
    np.testing.assert_allclose(pre.transform(X_te), pre2.transform(X_te))


def test_cic_loader_maps_columns(tmp_path):
    cols = {c: np.random.rand(20) * 100 for c in config.CIC_TO_BITCOIN}
    cic = pd.DataFrame({f" {k}": v for k, v in cols.items()})  # CIC headers have spaces
    cic[" Label"] = ["BENIGN"] * 10 + ["DrDoS_DNS"] * 10
    cic.to_csv(tmp_path / "part.csv", index=False)
    out = data.load_cicddos2019(tmp_path)
    assert list(out[config.LABEL_COL]) == [0] * 10 + [1] * 10
    for col in config.CORE_FEATURES:
        assert col in out.columns
