# 🛡️ Bitcoin DDoS Detector: CNN · LSTM · Hybrid CNN-LSTM

![python](https://img.shields.io/badge/python-3.9%2B-blue) ![tensorflow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![tests](https://img.shields.io/badge/tests-18%20passing-brightgreen) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

This is an end-to-end deep-learning system that detects **DDoS / spam-flood transactions on the Bitcoin network**. It implements and extends the paper *"Anomaly Detection of DDoS Attack in Bitcoin Transactions using CNN-LSTM-Hybrid Model"* (Grenze Int. Journal of Engineering & Technology, 2026).

The repository includes:

- the full training pipeline,
- three trained deep models and two baselines,
- a **Streamlit dashboard**, a **REST API**, a CLI, tests, CI and Docker.

```
dataset ─► cleaning ─► feature engineering ─► χ² feature selection ─► CNN │ LSTM │ Hybrid ─► 80/20 evaluation ─► comparison
```

---

## Results

These results come from a held-out 20% test set: 20,000 transactions that were never seen during training.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Params | Latency / 1k tx |
|---|---|---|---|---|---|---|---|
| CNN | **0.9828** | 0.9809 | 0.9809 | **0.9809** | 0.9939 | 50 k | 16 ms |
| LSTM | 0.9819 | 0.9805 | 0.9795 | 0.9800 | **0.9941** | 30 k | 32 ms |
| **Hybrid CNN-LSTM** | 0.9824 | 0.9798 | **0.9811** | 0.9805 | **0.9941** | 67 k | 33 ms |
| Random Forest (baseline) | 0.9812 | 0.9786 | 0.9797 | 0.9792 | 0.9936 | – | 20 ms |
| LSTM Autoencoder (unsupervised) | 0.8902 | 0.9310 | 0.8170 | 0.8703 | 0.9649 | – | – |

Per-class results, in the same layout as Table III of the paper, are in [`reports/results.md`](reports/results.md). All raw numbers are in [`reports/metrics.json`](reports/metrics.json).

<p align="center"><img src="reports/figures/model_comparison.png" width="85%"></p>
<p align="center"><img src="reports/figures/roc_curves.png" width="45%"> <img src="reports/figures/confusion_hybrid.png" width="36%"></p>

### What the results show

- **All three supervised networks hit the same ceiling, about 98.2%.** The data contains about 0.5% deliberately mislabelled rows and a group of stealthy "low-and-slow" attacks that look almost like normal traffic. The remaining errors come from the data, not from model capacity. The CNN, LSTM and Hybrid models differ by only 8–17 misclassifications out of 20,000. That gap is too small to name a winner without repeating the runs over several random seeds.
- **The paper's large gap between the models (LSTM 96.2% → Hybrid 99.2%) does not reproduce here.** On tabular per-transaction features, a well-regularised CNN is already enough. The Hybrid model is the most *balanced*: it has the highest attack recall and ties for the best AUC. It also converges fastest: early stopping ends its training after 12 epochs, compared with 23 for the CNN and 30 for the LSTM.
- **The weak spot is stealthy attacks.** Every model detects 99.4–99.6% of dust-flood, consolidation and chain-spam transactions. Only about 91% of *low-and-slow* attacks are caught, because they copy normal input/output counts and give themselves away only through a lower fee rate.

<p align="center"><img src="reports/figures/attack_type_accuracy.png" width="75%"></p>

- **Supervised learning beats unsupervised learning by a wide margin.** The autoencoder is trained only on normal traffic and flags a transaction when its reconstruction error RE > θ (eq. 4 of the paper). It catches 82% of attacks without ever seeing one, which is useful when labels are scarce, but it is 9 accuracy points behind the supervised models.

> ⚠️ **About the data:** the results above come from the built-in **synthetic Bitcoin transaction generator** (see below), so the project runs with no downloads. To reproduce on the real **CIC-DDoS2019** dataset used in the paper, drop its CSVs into `data/raw/` and run `python scripts/train.py --source cic`.

---

## How it works

### 1. Data: two sources, one schema

Following **Table I** of the paper, network-flow features from CIC-DDoS2019 are mapped into a Bitcoin transaction feature space:

| CIC-DDoS2019 flow feature | → | Bitcoin feature |
|---|---|---|
| Total Fwd Packets | → | `indegree` (inputs) |
| Total Backward Packets | → | `outdegree` (outputs) |
| Total Length of Fwd Packets | → | `in_btc` |
| Total Length of Bwd Packets | → | `out_btc` |
| Flow Duration | → | `total_btc` |
| Flow Bytes/s | → | `mean_in_btc` |
| Flow Packets/s | → | `mean_out_btc` |

- **`--source cic`** loads the real CIC-DDoS2019 CSVs and applies this mapping. `BENIGN` rows are labelled 0; every attack family (DrDoS_DNS, Syn, UDP-lag, …) is labelled 1.
- **`--source synthetic`** (the default) simulates 100,000 transactions:
  - **Normal traffic:** 1–3 inputs, payment + change outputs, market fee rates, and occasional exchange batch payouts.
  - **Four botnet behaviours:** dust floods (1 → 100 outputs), chain spam, dust consolidation, and *low-and-slow* traffic that mimics normal payments.
  - **Realism:** measurement noise, 0.5% label noise, and three decoy columns (`version`, `locktime_flag`, `hour`) with no signal.

### 2. Feature engineering + χ² selection (Section IV-C)

- Five ratio features are derived from the core seven: `degree_ratio`, `btc_ratio`, `value_per_edge`, `btc_imbalance`, and `imbalance_per_edge` (a fee-rate proxy).
- Every feature is transformed with `log1p(x / median)` (unit-free) and scaled with MinMax. Then **`SelectKBest(chi2)`** keeps the top *k* = 10 features using χ² = Σ(O − E)²/E.
- All transforms are fitted **on the training split only**.
- The selector correctly drops all three decoys: their χ² score is about 0.

<p align="center"><img src="reports/figures/chi2_scores.png" width="55%"></p>

### 3. Models (Section V)

Each transaction's 10 selected features are fed in as a length-10 sequence with shape `(10, 1)`.

| Model | Architecture |
|---|---|
| **CNN** | Conv1D(64) → BatchNorm → MaxPool → Conv1D(128) → BatchNorm → MaxPool → Flatten → Dense(64) → Dropout → **Softmax(2)** (eq. 2) |
| **LSTM** | LSTM(64, seq) → Dropout → LSTM(32) → Dense(32) → **Sigmoid** |
| **Hybrid CNN-LSTM** | Two **parallel** branches, as described in the paper: a CNN branch (Conv1D ×2 + BatchNorm + GlobalMaxPool) and an LSTM branch (LSTM 64 → 32). The branches are **concatenated**, then Dense(64) → Dense(32) → **Sigmoid** |
| LSTM Autoencoder | LSTM encoder → RepeatVector → LSTM decoder, trained on normal traffic only; flags a transaction when RE > θ (95th percentile) |
| Random Forest | 200 trees on the same features (classical baseline) |

**Training setup:** Adam (lr 1e-3), batch size 256, up to 30 epochs, `EarlyStopping` (patience 5, restores the best weights) and `ReduceLROnPlateau`. The split is a stratified **80/20** train/test split, with 10% of the training data held out for validation.

<p align="center"><img src="reports/figures/history_hybrid.png" width="80%"></p>

---

## Quick start

```bash
git clone https://github.com/<your-username>/btc-ddos-detector.git
cd btc-ddos-detector
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The trained models are already in `models/`, so you can try the demo straight away:

```bash
streamlit run app/streamlit_app.py                     # interactive dashboard  → http://localhost:8501
python scripts/predict.py data/sample_transactions.csv --model hybrid   # CLI
uvicorn app.api:app --reload                           # REST API → http://127.0.0.1:8000/docs
```

To retrain everything from scratch (about 5 minutes on a laptop CPU):

```bash
python scripts/train.py                                # synthetic data, all models + baselines
python scripts/analyze.py                              # per-attack-type breakdown
python scripts/tune.py && python scripts/train.py --hparams reports/best_hparams.json   # grid search
pytest -q                                              # 18 tests
```

To use the **real CIC-DDoS2019** data instead:

1. Download the CSVs from <https://www.unb.ca/cic/datasets/ddos-2019.html>.
2. Put them in `data/raw/`.
3. Run:

```bash
python scripts/train.py --source cic
```

To run in **Docker**:

```bash
docker build -t btc-ddos . && docker run -p 8501:8501 btc-ddos
```

### REST API example

```bash
curl -X POST "http://127.0.0.1:8000/predict?model=hybrid" -H "Content-Type: application/json" -d '[
  {"indegree":1,"outdegree":85,"in_btc":0.004,"out_btc":0.003969,"total_btc":0.007969,
   "mean_in_btc":0.004,"mean_out_btc":0.0000467}]'
# → [{"attack_probability":0.99...,"prediction":"DDoS"}]
```

### Python API

```python
from btc_ddos import DDoSDetector
det = DDoSDetector.load("hybrid")
det.predict(df)        # adds attack_probability + prediction columns
```

---

## Project structure

```
btc-ddos-detector/
├── src/btc_ddos/
│   ├── config.py        # paths, Table-I feature mapping, hyper-parameters
│   ├── data.py          # synthetic generator, CIC-DDoS2019 loader, cleaning, feature engineering
│   ├── features.py      # Preprocessor: log → MinMax → SelectKBest(chi2) → StandardScaler
│   ├── models.py        # CNN, LSTM, Hybrid CNN-LSTM, LSTM autoencoder
│   ├── pipeline.py      # end-to-end training, evaluation, reports
│   ├── evaluate.py      # metrics (per-class, Table III layout) and figures
│   └── detector.py      # inference class used by the CLI, app and API
├── scripts/             # train.py · predict.py · tune.py · analyze.py · generate_data.py
├── app/                 # streamlit_app.py (dashboard) · api.py (FastAPI)
├── models/              # trained .keras models + fitted preprocessor
├── reports/             # metrics.json, results.md, training histories, figures/
├── tests/               # pytest suite (data, features, models, end-to-end, API)
├── data/sample_transactions.csv
├── Dockerfile · Makefile · requirements.txt · pyproject.toml
└── .github/workflows/ci.yml
```

## Engineering notes

- **No data leakage:** the scaler and χ² selector are fitted on the training split only. The test split is touched exactly once.
- **Reproducible:** a fixed seed, deterministic TensorFlow ops, and a deterministic data generator (covered by a unit test).
- **Real-time scoring:** about 33 ms per 1,000 transactions for the Hybrid model on a 2-core CPU.
- **One inference path:** the dashboard, REST API and CLI all use the same `DDoSDetector` class, so preprocessing cannot drift between training and serving.

## Limitations & future work

- The headline numbers are on synthetic data. Real Bitcoin DDoS labels are rare, which is why the paper borrows CIC-DDoS2019 flows. Mapping network flows onto transactions is an approximation.
- Each transaction is scored on its own. A natural next step is sequence modelling over **time windows of mempool activity**, or graph models (GNNs) over the transaction graph.
- Other next steps: explainability (SHAP) for flagged transactions, threshold tuning for a target false-positive rate, and streaming deployment (Kafka → API).

## Reference

Santhosh Narayanan R, S. Devi, Renuga S, Santosh R, Aditiya S. *Anomaly Detection of DDoS Attack in Bitcoin Transactions using CNN-LSTM-Hybrid Model.* Grenze International Journal of Engineering and Technology, Jan 2026. Grenze ID: 01.GIJET.12.1.29.

## License

MIT
