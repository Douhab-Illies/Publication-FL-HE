"""The six metrics of Table II."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

METRICS = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP")


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    predicted = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, average="binary", zero_division=0)
    values = (np.mean(predicted == y), precision, recall, f1, roc_auc_score(y, scores), average_precision_score(y, scores))
    return dict(zip(METRICS, map(float, values)))
