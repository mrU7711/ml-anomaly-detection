"""Anomaly visualization."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os


def plot_anomalies(timestamps, values, anomaly_mask, title="Anomaly Detection", save_path=None):
    """Plot time series with anomalies highlighted."""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(timestamps, values, "b-", linewidth=0.8, label="Signal")
    anom_idx = np.where(anomaly_mask)[0]
    ax.scatter(timestamps[anom_idx], values[anom_idx], c="red", s=30, zorder=5, label="Anomaly")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
