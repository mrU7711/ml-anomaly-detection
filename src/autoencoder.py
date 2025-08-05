"""Autoencoder-based anomaly detection."""

import torch
import torch.nn as nn
import numpy as np


class Autoencoder(nn.Module):
    """Simple autoencoder for anomaly detection."""

    def __init__(self, input_dim, encoding_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, encoding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AutoencoderDetector:
    """Anomaly detection via reconstruction error."""

    def __init__(self, input_dim, encoding_dim=16, threshold_percentile=95):
        self.model = Autoencoder(input_dim, encoding_dim)
        self.threshold = None
        self.threshold_percentile = threshold_percentile

    def fit(self, X, epochs=50, lr=0.001):
        """Train autoencoder on normal data."""
        X_tensor = torch.FloatTensor(X)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            output = self.model(X_tensor)
            loss = criterion(output, X_tensor)
            loss.backward()
            optimizer.step()
        errors = self._reconstruction_error(X)
        self.threshold = np.percentile(errors, self.threshold_percentile)

    def _reconstruction_error(self, X):
        """Compute per-sample reconstruction error."""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            output = self.model(X_tensor)
            errors = torch.mean((output - X_tensor) ** 2, dim=1).numpy()
        return errors

    def predict(self, X):
        """Predict anomalies based on reconstruction error."""
        errors = self._reconstruction_error(X)
        return (errors > self.threshold).astype(int)
