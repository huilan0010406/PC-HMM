"""Recovery metrics for source-to-consensus correspondence matrices."""

from __future__ import annotations

from itertools import permutations

import numpy as np


def _best_predicted_to_truth_map(
    truth: np.ndarray, prediction: np.ndarray, n_clusters: int
) -> tuple[int, ...]:
    truth = np.asarray(truth, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    best = tuple(range(n_clusters))
    best_matches = -1
    for mapping in permutations(range(n_clusters)):
        mapped = np.asarray(mapping, dtype=int)[prediction]
        matches = int(np.sum(mapped == truth))
        if matches > best_matches:
            best = tuple(mapping)
            best_matches = matches
    return best


def align_correspondence_to_truth(
    estimate: np.ndarray,
    global_truth: np.ndarray,
    global_prediction: np.ndarray,
    source_truth: np.ndarray,
    source_prediction: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    """Align fitted global and source label names before matrix comparison."""

    estimate = np.asarray(estimate, dtype=float)
    n_sources, n_global, n_source_clusters = estimate.shape
    if n_global != n_source_clusters:
        raise ValueError("the current metric expects square correspondence matrices")
    global_map = _best_predicted_to_truth_map(
        global_truth, global_prediction, n_global
    )
    output = np.zeros_like(estimate)
    for source in range(n_sources):
        observed = np.asarray(availability[source], dtype=bool)
        source_map = _best_predicted_to_truth_map(
            source_truth[source, observed],
            source_prediction[source, observed],
            n_source_clusters,
        )
        for fitted_global in range(n_global):
            for fitted_source in range(n_source_clusters):
                output[
                    source, global_map[fitted_global], source_map[fitted_source]
                ] = estimate[source, fitted_global, fitted_source]
    return output


def correspondence_matrix_metrics(
    estimate: np.ndarray,
    truth: np.ndarray,
    global_truth: np.ndarray,
    global_prediction: np.ndarray,
    source_truth: np.ndarray,
    source_prediction: np.ndarray,
    availability: np.ndarray,
) -> dict[str, float]:
    """Return label-aligned MAE and RMSE for ``C_s``."""

    truth = np.asarray(truth, dtype=float)
    aligned = align_correspondence_to_truth(
        estimate,
        global_truth,
        global_prediction,
        source_truth,
        source_prediction,
        availability,
    )
    if aligned.shape != truth.shape:
        raise ValueError("estimated and true correspondence matrices must match")
    difference = aligned - truth
    return {
        "correspondence_mae": float(np.mean(np.abs(difference))),
        "correspondence_rmse": float(np.sqrt(np.mean(difference * difference))),
    }

