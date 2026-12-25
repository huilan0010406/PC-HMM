"""Dependency-free adjusted Rand index."""

from __future__ import annotations

import numpy as np


def _pairs(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    return float(np.sum(counts * (counts - 1.0) / 2.0))


def adjusted_rand_index(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    ignore_label: int | None = -1,
) -> float:
    """Compute the Hubert-Arabie adjusted Rand index."""

    truth = np.asarray(true_labels).reshape(-1)
    prediction = np.asarray(predicted_labels).reshape(-1)
    if truth.shape != prediction.shape:
        raise ValueError("label arrays must have the same shape")
    if ignore_label is not None:
        keep = (truth != ignore_label) & (prediction != ignore_label)
        truth, prediction = truth[keep], prediction[keep]
    if truth.size < 2:
        return 1.0
    _, true_inverse = np.unique(truth, return_inverse=True)
    _, predicted_inverse = np.unique(prediction, return_inverse=True)
    table = np.zeros((true_inverse.max() + 1, predicted_inverse.max() + 1), dtype=int)
    np.add.at(table, (true_inverse, predicted_inverse), 1)
    sum_combined = _pairs(table)
    sum_true = _pairs(table.sum(axis=1))
    sum_predicted = _pairs(table.sum(axis=0))
    total_pairs = truth.size * (truth.size - 1.0) / 2.0
    expected = sum_true * sum_predicted / total_pairs
    maximum = 0.5 * (sum_true + sum_predicted)
    denominator = maximum - expected
    if abs(denominator) < 1e-15:
        return 1.0
    return float((sum_combined - expected) / denominator)
