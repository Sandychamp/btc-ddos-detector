"""REST API for real-time scoring.

Run:   uvicorn app.api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from btc_ddos import __version__  # noqa: E402

app = FastAPI(title="Bitcoin DDoS Detector", version=__version__,
              description="Hybrid CNN-LSTM anomaly detection for Bitcoin transactions")


class Transaction(BaseModel):
    indegree: float = Field(..., ge=0, examples=[1])
    outdegree: float = Field(..., ge=0, examples=[85])
    in_btc: float = Field(..., ge=0, examples=[0.004])
    out_btc: float = Field(..., ge=0, examples=[0.00397])
    total_btc: float = Field(..., ge=0, examples=[0.00797])
    mean_in_btc: float = Field(..., ge=0, examples=[0.004])
    mean_out_btc: float = Field(..., ge=0, examples=[0.0000467])


class Prediction(BaseModel):
    attack_probability: float
    prediction: str


@lru_cache(maxsize=3)
def get_detector(name: str):
    from btc_ddos.detector import DDoSDetector
    return DDoSDetector.load(name)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/predict", response_model=list[Prediction])
def predict(txs: list[Transaction],
            model: str = Query("hybrid", pattern="^(cnn|lstm|hybrid)$"),
            threshold: float = Query(0.5, ge=0.0, le=1.0)) -> list[Prediction]:
    if not txs:
        raise HTTPException(400, "Send at least one transaction")
    try:
        det = get_detector(model)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    df = pd.DataFrame([t.model_dump() for t in txs])
    prob = det.predict_proba(df)
    return [Prediction(attack_probability=round(float(p), 6),
                       prediction="DDoS" if p >= threshold else "Normal") for p in prob]
