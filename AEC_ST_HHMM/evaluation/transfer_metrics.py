"""Recovery metrics for continuous subject-by-source transfer weights."""

from __future__ import annotations

import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def transfer_weight_metrics(
    estimate: np.ndarray,
    truth: np.ndarray,
    availability: np.ndarray,
) -> dict[str, float]:
    """Return MAE, RMSE, and Spearman correlation on observed cells."""

    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    if estimate.shape != truth.shape or truth.shape != availability.shape:
        raise ValueError("estimate, truth, and availability must have the same shape")
    estimated = estimate[availability]
    target = truth[availability]
    difference = estimated - target
    rank_estimated = _average_ranks(estimated)
    rank_target = _average_ranks(target)
    if np.std(rank_estimated) <= 1e-12 or np.std(rank_target) <= 1e-12:
        spearman = float("nan")
    else:
        spearman = float(np.corrcoef(rank_estimated, rank_target)[0, 1])
    return {
        "lambda_mae": float(np.mean(np.abs(difference))),
        "lambda_rmse": float(np.sqrt(np.mean(difference * difference))),
        "lambda_spearman": spearman,
    }
