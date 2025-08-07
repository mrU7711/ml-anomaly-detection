"""Anomaly detection pipeline."""

import yaml
from src.data_loader import load_timeseries, create_windows
from src.isolation_forest import IsolationForestDetector
from src.autoencoder import AutoencoderDetector
from src.evaluate import compute_metrics


def run_detection(config_path="config/config.yaml"):
    """Run anomaly detection pipeline."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    df = load_timeseries(config["data"]["path"])
    values = df["value"].values.reshape(-1, 1)
    labels = df["is_anomaly"].values

    ifo_cfg = config["models"]["isolation_forest"]
    ifo = IsolationForestDetector(ifo_cfg["n_estimators"], ifo_cfg["contamination"])
    ifo.fit(values)
    ifo_preds = (ifo.predict(values) == -1).astype(int)
    print("Isolation Forest:", compute_metrics(labels, ifo_preds))

    ae_cfg = config["models"]["autoencoder"]
    ae = AutoencoderDetector(1, ae_cfg["encoding_dim"], ae_cfg["threshold_percentile"])
    ae.fit(values, ae_cfg["epochs"], ae_cfg["learning_rate"])
    ae_preds = ae.predict(values)
    print("Autoencoder:", compute_metrics(labels, ae_preds))


if __name__ == "__main__":
    run_detection()
