"""Metric arithmetic and the threshold policy.

The threshold policy is a *clinical* decision encoded as a test: given a
hard recall floor, the function must return the highest threshold that still
meets it (i.e. the most specific model that misses at most the allowed share).
"""

from __future__ import annotations

import numpy as np
import pytest

from xray.metrics import binary_metrics, metrics_table, select_threshold


def test_perfect_separation() -> None:
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert metrics["accuracy"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_confusion_matrix_counts() -> None:
    metrics = binary_metrics([0, 0, 0, 1, 1], [0.9, 0.1, 0.2, 0.8, 0.3], 0.5)
    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 1.0
    assert metrics["tn"] == 2.0
    assert metrics["fn"] == 1.0
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(2 / 3)


def test_auc_absent_for_single_class() -> None:
    assert "roc_auc" not in binary_metrics([1, 1, 1], [0.2, 0.5, 0.9], 0.5)


def test_threshold_meets_recall_floor_and_is_maximal() -> None:
    labels = np.array([0] * 100 + [1] * 20)
    probs = np.concatenate([np.linspace(0.0, 0.6, 100), np.linspace(0.4, 1.0, 20)])

    threshold = select_threshold(labels, probs, min_recall=0.95)
    at_threshold = binary_metrics(labels, probs, threshold)
    assert at_threshold["recall"] >= 0.95

    # Maximality: no feasible candidate threshold is higher than the chosen one.
    feasible = [
        candidate
        for candidate in np.unique(np.round(probs, 4))
        if binary_metrics(labels, probs, candidate)["recall"] >= 0.95
    ]
    assert threshold == pytest.approx(float(max(feasible)))


def test_threshold_requires_positives() -> None:
    with pytest.raises(ValueError, match="positive"):
        select_threshold([0, 0, 0], [0.1, 0.2, 0.3])


def test_metrics_table_is_markdown() -> None:
    table = metrics_table({"accuracy": 0.9, "roc_auc": 0.95})
    lines = table.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("| accuracy")
    assert lines[2].startswith("| 0.9000")
