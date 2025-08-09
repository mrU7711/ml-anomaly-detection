"""Tests for anomaly detectors."""

import pytest
import numpy as np
from src.isolation_forest import IsolationForestDetector


class TestIsolationForest:
    def test_fit_predict(self):
        X = np.random.randn(100, 1)
        det = IsolationForestDetector(n_estimators=50)
        det.fit(X)
        preds = det.predict(X)
        assert len(preds) == 100
        assert set(preds).issubset({1, -1})

    def test_scores(self):
        X = np.random.randn(50, 1)
        det = IsolationForestDetector()
        det.fit(X)
        scores = det.score_samples(X)
        assert len(scores) == 50
