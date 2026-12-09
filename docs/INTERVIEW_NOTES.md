# Interview notes: how to explain this project

## 30-second pitch
I built a DDoS / spam-flood detector for Bitcoin transactions based on a 2026 paper, and I built the whole pipeline end to end:

- **Data:** a synthetic Bitcoin transaction generator, plus a loader that maps CIC-DDoS2019 network flows onto Bitcoin features.
- **Feature selection:** a χ² test.
- **Models:** CNN, LSTM and a parallel Hybrid CNN-LSTM, plus Random Forest and autoencoder baselines.
- **Delivery:** a Streamlit dashboard, a FastAPI service, tests, CI and Docker.

All the supervised models reach about 98.2% accuracy on a 20k-transaction test set. The more interesting result is that the paper's big gap between the models did not reproduce.

## Questions you will likely get

**Why feed tabular features to a CNN or LSTM?**
Each transaction's 10 selected features become a length-10 sequence of shape (10, 1).

- **Conv1D** learns interactions between neighbouring features.
- **LSTM** carries information across the whole feature vector.

For single rows, this is a modelling choice rather than true temporal data. A natural extension is sequences of transactions over mempool time windows.

**Why a parallel hybrid instead of stacking CNN → LSTM?**
The paper uses two branches that are concatenated. Each branch learns its own representation (local patterns versus long-range patterns), and the dense head learns how to combine them. Stacking would force the LSTM to see only what survives the CNN's pooling.

**Why χ², and why MinMax before it?**
χ² scores how dependent each feature is on the class, and it needs non-negative inputs, so MinMax scaling comes first. I apply `log1p(x / median)` before that because BTC amounts are heavy-tailed. The selector dropped all three decoy features (score ≈ 0), which is a useful sanity check.

**How did you avoid data leakage?**
The scaler and selector are fitted on the training split only. The split is a stratified 80/20, with 10% of the training data used for validation and early stopping. The test set is used once.

**Why don't you get the paper's 99.23%?**
My data has 0.5% label noise and stealthy "low-and-slow" attacks, which caps achievable accuracy. All three architectures hit the same ceiling. The per-attack breakdown shows the remaining errors are almost all low-and-slow attacks, where roughly 91% are detected. Reporting this honestly matters more than matching a headline number.

**Why is a Random Forest almost as good?**
On low-dimensional tabular data, tree ensembles are a strong baseline. The deep models earn their place with the sequence-based extensions (mempool windows) and the end-to-end probability outputs.

**When would you use the autoencoder?**
When labels are scarce: it trains only on normal traffic. It caught 82% of attacks without ever seeing one, but it is about 9 accuracy points behind the supervised models.

**How would you deploy this?**
The FastAPI `/predict` endpoint already works. Hybrid inference takes about 33 ms per 1,000 transactions on CPU. The next steps would be:

1. Stream mempool transactions into the API through Kafka.
2. Tune the threshold for a target false-positive rate.
3. Monitor for drift.
4. Add SHAP explanations for flagged transactions.
