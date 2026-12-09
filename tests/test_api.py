import pytest

from btc_ddos import config

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

pytestmark = pytest.mark.skipif(not (config.MODELS_DIR / "hybrid.keras").exists(),
                                reason="trained models not present - run scripts/train.py")

TX_NORMAL = dict(indegree=1, outdegree=2, in_btc=0.35, out_btc=0.349948, total_btc=0.699948,
                 mean_in_btc=0.35, mean_out_btc=0.174974)
TX_DUST = dict(indegree=1, outdegree=85, in_btc=0.004, out_btc=0.003969, total_btc=0.007969,
               mean_in_btc=0.004, mean_out_btc=0.0000467)


@pytest.fixture(scope="module")
def client():
    from app.api import app
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict?model=hybrid", json=[TX_NORMAL, TX_DUST])
    assert r.status_code == 200
    body = r.json()
    assert body[0]["prediction"] == "Normal"
    assert body[1]["prediction"] == "DDoS"


def test_rejects_bad_input(client):
    assert client.post("/predict", json=[{"indegree": 1}]).status_code == 422
    assert client.post("/predict?model=gpt", json=[TX_NORMAL]).status_code == 422
