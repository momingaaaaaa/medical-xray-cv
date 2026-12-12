"""Threshold selection and binary classification metrics.

Reported together on purpose: accuracy alone is meaningless on this dataset,
because "always pneumonia" already scores 62.5% on the held-out test set.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

ArrayLike = np.ndarray | list[float] | list[int]


def binary_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Accuracy, ROC-AUC, recall/specificity per class and the confusion matrix."""
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    pred = (prob >= threshold).astype(int)

    tp = int(((pred == 1) & (truth == 1)).sum())
    tn = int(((pred == 0) & (truth == 0)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())

    positives = tp + fn
    negatives = tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives if positives else 0.0
    specificity = tn / negatives if negatives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    metrics = {
        "n": float(truth.size),
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / truth.size) if truth.size else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "positive_rate": float(truth.mean()) if truth.size else 0.0,
    }
    if len(np.unique(truth)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(truth, prob))
    return metrics


def select_threshold(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    min_recall: float = 0.95,
) -> float:
    """Highest decision threshold that still reaches ``min_recall`` on validation.

    Maximising the threshold subject to a recall floor maximises specificity --
    in screening that is exactly the trade-off we want: miss as few pneumonias
    as possible, then cut false alarms as far as the floor allows.
    """
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    positives = int(truth.sum())
    if positives == 0:
        raise ValueError("cannot select a threshold without positive labels")

    chosen = 0.0
    for candidate in np.unique(np.round(prob, 4)):
        predicted = prob >= candidate
        recall = float(((predicted == 1) & (truth == 1)).sum()) / positives
        if recall >= min_recall:
            chosen = float(candidate)
    return chosen


def metrics_table(metrics: dict[str, float]) -> str:
    """One-row markdown table, handy in the CLI output."""
    keys = ["accuracy", "roc_auc", "precision", "recall", "specificity", "f1"]
    header = "| " + " | ".join(keys) + " |"
    rule = "| " + " | ".join([":---:"] * len(keys)) + " |"
    values = "| " + " | ".join(f"{metrics.get(k, float('nan')):.4f}" for k in keys) + " |"
    return "\n".join([header, rule, values])
