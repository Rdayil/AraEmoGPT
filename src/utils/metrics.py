"""
src/utils/metrics.py
Shared metric functions used across all evaluation scripts.
Implements WA, UAR, F1_macro, WF1, Kappa exactly as defined in paper Section VI.
"""

import numpy as np
from sklearn.metrics import (
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
)


def weighted_accuracy(
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    num_classes: int,
) -> float:
    """
    Weighted Accuracy (WA): sum_k (N_k / N) * Acc_k
    Accounts for class imbalance by weighting per-class accuracy
    by class frequency. Defined in paper Section VI Evaluation Metrics.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    per_class_acc = np.diag(cm) / (cm.sum(axis=1) + 1e-9)
    class_weights = cm.sum(axis=1) / (cm.sum() + 1e-9)
    return float(np.sum(class_weights * per_class_acc) * 100.0)


def unweighted_average_recall(
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    num_classes: int,
) -> float:
    """
    Unweighted Average Recall (UAR): (1/K) * sum_k Recall_k
    Treats all emotion categories equally regardless of frequency.
    Defined in paper Section VI Evaluation Metrics.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    per_class_recall = np.diag(cm) / (cm.sum(axis=1) + 1e-9)
    return float(np.mean(per_class_recall) * 100.0)


def compute_all_metrics(
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    num_classes: int,
) -> dict:
    """
    Compute all five metrics reported in Tables VI, VII, VIII, IX, XI.
    Returns a dict with keys: WA (%), UAR (%), F1_macro (%), WF1 (%), Kappa.
    """
    wa      = weighted_accuracy(y_true, y_pred, num_classes)
    uar     = unweighted_average_recall(y_true, y_pred, num_classes)
    f1_mac  = f1_score(y_true, y_pred, average="macro",    zero_division=0) * 100.0
    wf1     = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    kappa   = cohen_kappa_score(y_true, y_pred)
    return {
        "WA (%)":       round(wa,     2),
        "UAR (%)":      round(uar,    2),
        "F1_macro (%)": round(f1_mac, 2),
        "WF1 (%)":      round(wf1,    2),
        "Kappa":        round(kappa,  3),
    }
