"""Interactive demo: score Bitcoin transactions for DDoS / spam-flood behaviour.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from btc_ddos import config  # noqa: E402
from btc_ddos.data import generate_synthetic  # noqa: E402

st.set_page_config(page_title="Bitcoin DDoS Detector", page_icon="🛡️", layout="wide")

MODEL_LABELS = {"hybrid": "Hybrid CNN-LSTM", "cnn": "CNN", "lstm": "LSTM"}


@st.cache_resource(show_spinner="Loading model…")
def load_detector(name: str):
    from btc_ddos.detector import DDoSDetector
    return DDoSDetector.load(name)


def models_available() -> bool:
    return (config.MODELS_DIR / "preprocessor.joblib").exists()


st.title("🛡️ Bitcoin Transaction DDoS Detector")
st.caption("CNN · LSTM · parallel Hybrid CNN-LSTM, with chi-square feature selection. "
           "Implementation of *Anomaly Detection of DDoS Attack in Bitcoin Transactions "
           "using CNN-LSTM-Hybrid Model*.")

if not models_available():
    st.error("No trained models found. Run `python scripts/train.py` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
    threshold = st.slider("Decision threshold  P(attack) ≥", 0.05, 0.95, 0.50, 0.05)
    metrics_path = config.REPORTS_DIR / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())["results"].get(model_name)
        if m:
            st.subheader("Test-set performance")
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{m['accuracy']:.4f}")
            c2.metric("F1-score", f"{m['f1']:.4f}")
            c1.metric("Precision", f"{m['precision']:.4f}")
            c2.metric("Recall", f"{m['recall']:.4f}")

det = load_detector(model_name)
det.threshold = threshold

tab1, tab2, tab3 = st.tabs(["Single transaction", "Batch (CSV)", "Model report"])

# --------------------------------------------------------------------------- #
with tab1:
    st.subheader("Describe one transaction")
    presets = {
        "Normal payment": dict(indegree=1, outdegree=2, in_btc=0.35, fee_sat=5200),
        "Dust flood (fan-out)": dict(indegree=1, outdegree=85, in_btc=0.004, fee_sat=3100),
        "Consolidation spam": dict(indegree=40, outdegree=1, in_btc=0.0025, fee_sat=6000),
        "Chain spam": dict(indegree=1, outdegree=1, in_btc=0.0003, fee_sat=250),
    }
    preset = st.radio("Start from a preset", list(presets), horizontal=True)
    p = presets[preset]
    c1, c2, c3, c4 = st.columns(4)
    indeg = c1.number_input("Inputs (indegree)", 1, 500, p["indegree"])
    outdeg = c2.number_input("Outputs (outdegree)", 1, 500, p["outdegree"])
    in_btc = c3.number_input("Total input (BTC)", 0.0, 10_000.0, p["in_btc"], format="%.8f")
    fee_sat = c4.number_input("Fee (satoshi)", 0, 10_000_000, p["fee_sat"])

    out_btc = max(in_btc - fee_sat * 1e-8, 1e-8)
    row = pd.DataFrame([{
        "indegree": indeg, "outdegree": outdeg, "in_btc": in_btc, "out_btc": out_btc,
        "total_btc": in_btc + out_btc, "mean_in_btc": in_btc / indeg,
        "mean_out_btc": out_btc / outdeg,
    }])
    prob = float(det.predict_proba(row)[0])
    is_attack = prob >= threshold
    size_b = 148 * indeg + 34 * outdeg + 10
    c1, c2, c3 = st.columns(3)
    c1.metric("P(attack)", f"{prob:.2%}")
    c2.metric("Verdict", "🚨 DDoS / spam" if is_attack else "✅ Normal")
    c3.metric("Fee rate (est.)", f"{fee_sat / size_b:.1f} sat/vB")
    st.progress(min(max(prob, 0.0), 1.0))
    with st.expander("Features sent to the model"):
        st.dataframe(row, hide_index=True)

# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("Score a CSV of transactions")
    st.write("Required columns: `" + "`, `".join(config.CORE_FEATURES) + "` "
             "(an optional `label` column enables accuracy checking).")
    up = st.file_uploader("Upload CSV", type="csv")
    if st.button("…or generate 500 synthetic transactions"):
        st.session_state["batch"] = generate_synthetic(500, seed=7)
    if up is not None:
        st.session_state["batch"] = pd.read_csv(up)

    if "batch" in st.session_state:
        df = st.session_state["batch"]
        try:
            res = det.predict(df)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        n_att = int((res["prediction"] == "DDoS").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions", f"{len(res):,}")
        c2.metric("Flagged as DDoS", f"{n_att:,}", f"{n_att / len(res):.1%}", delta_color="off")
        if "label" in res:
            acc = ((res["prediction"] == "DDoS").astype(int) == res["label"]).mean()
            c3.metric("Accuracy vs label", f"{acc:.2%}")
        st.bar_chart(res["attack_probability"].round(1).value_counts().sort_index(),
                     x_label="P(attack) (rounded)", y_label="transactions")
        st.dataframe(res.sort_values("attack_probability", ascending=False), hide_index=True,
                     width="stretch")
        st.download_button("Download predictions", res.to_csv(index=False),
                           "predictions.csv", "text/csv")

# --------------------------------------------------------------------------- #
with tab3:
    figs = config.FIGURES_DIR
    results_md = config.REPORTS_DIR / "results.md"
    if results_md.exists():
        st.markdown(results_md.read_text())
    for f, cap in [("model_comparison.png", "Model comparison"), ("roc_curves.png", "ROC curves"),
                   ("chi2_scores.png", "Chi-square feature selection"),
                   (f"confusion_{model_name}.png", "Confusion matrix"),
                   (f"history_{model_name}.png", "Training history")]:
        if (figs / f).exists():
            st.image(str(figs / f), caption=cap)
