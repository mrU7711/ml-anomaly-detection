"""Isolation Forest anomaly detection."""

from sklearn.ensemble import IsolationForest
import numpy as np


class IsolationForestDetector:
    """Anomaly detection using Isolation Forest."""

    def __init__(self, n_estimators=100, contamination=0.05):
        self.model = IsolationForest(
            n_estimators=n_estimators, contamination=contamination,
            random_state=42
        )

    def fit(self, X):
        """Fit the model on normal data."""
        self.model.fit(X)

    def predict(self, X):
        """Predict anomalies. Returns 1 for normal, -1 for anomaly."""
        return self.model.predict(X)

    def score_samples(self, X):
        """Return anomaly scores (lower = more anomalous)."""
        return self.model.score_samples(X)
