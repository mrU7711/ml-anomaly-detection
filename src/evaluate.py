"""Evaluation metrics for anomaly detection."""

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def compute_metrics(y_true, y_pred):
    """Compute anomaly detection metrics."""
    return {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
