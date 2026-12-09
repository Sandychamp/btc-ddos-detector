"""Anomaly detection of DDoS attacks in Bitcoin transactions with CNN, LSTM
and a parallel Hybrid CNN-LSTM model."""

__version__ = "1.0.0"


def __getattr__(name):  # lazy import so `import btc_ddos` does not load TensorFlow
    if name == "DDoSDetector":
        from .detector import DDoSDetector
        return DDoSDetector
    raise AttributeError(name)
