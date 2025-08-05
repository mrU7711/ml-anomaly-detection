"""Time series data loading."""

import pandas as pd
import numpy as np


def load_timeseries(filepath):
    """Load time series from CSV."""
    df = pd.read_csv(filepath)
    return df


def create_windows(data, window_size=50):
    """Create sliding windows from time series."""
    windows = []
    for i in range(len(data) - window_size + 1):
        windows.append(data[i:i + window_size])
    return np.array(windows)


def train_test_split_temporal(df, train_ratio=0.8):
    """Split time series preserving temporal order."""
    split_idx = int(len(df) * train_ratio)
    return df[:split_idx], df[split_idx:]
