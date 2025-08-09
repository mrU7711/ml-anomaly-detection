"""Tests for autoencoder detector."""

import pytest
import numpy as np
from src.autoencoder import AutoencoderDetector, Autoencoder
import torch


class TestAutoencoder:
    def test_forward_shape(self):
        model = Autoencoder(10, 4)
        x = torch.randn(5, 10)
        out = model(x)
        assert out.shape == (5, 10)

    def test_detector_fit_predict(self):
        X = np.random.randn(100, 5).astype(np.float32)
        det = AutoencoderDetector(5, encoding_dim=2)
        det.fit(X, epochs=5)
        preds = det.predict(X)
        assert len(preds) == 100
