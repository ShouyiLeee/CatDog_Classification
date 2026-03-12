"""Evaluation metrics for binary classification."""
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive metrics for binary classification.

    Returns:
        Dict with accuracy, f1, precision, recall, auc (if probs provided)
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
        "precision": precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
    }

    if y_prob is not None:
        try:
            metrics["auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc"] = 0.0

    return metrics


def print_classification_report(y_true: List[int], y_pred: List[int]) -> None:
    """Print full sklearn classification report."""
    print(classification_report(y_true, y_pred, target_names=["cat", "dog"]))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(f"  [[TN={cm[0,0]}, FP={cm[0,1]}]")
    print(f"   [FN={cm[1,0]}, TP={cm[1,1]}]]")
