# ML Anomaly Detection

Anomaly detection in time series data using Isolation Forest and Autoencoder-based approaches with configurable thresholds and evaluation metrics.

## Project Structure

```
ml-anomaly-detection/
├── src/
│   ├── data_loader.py
│   ├── isolation_forest.py
│   ├── autoencoder.py
│   ├── detector.py
│   ├── evaluate.py
│   └── visualize.py
├── tests/
│   ├── test_detector.py
│   └── test_autoencoder.py
├── config/config.yaml
├── data/timeseries.csv
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/ml-anomaly-detection.git
cd ml-anomaly-detection
pip install -r requirements.txt
```

## Usage

```bash
python -m src.detector --config config/config.yaml
```

## Models

- **Isolation Forest**: Tree-based anomaly detection
- **Autoencoder**: Neural network reconstruction error

## License

MIT License
