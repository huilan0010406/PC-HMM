"""Held-out predictive log-likelihood metrics for fitted source HMMs."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..model.forward_backward import forward_backward, logsumexp
from ..model.inference import CellData, _cell_to_trials
from ..model.variational_hmm import posterior_predictive_forward_backward


def predictive_log_likelihood_per_time(
    test_data: Sequence[Sequence[CellData]],
    source_models: Sequence[Sequence[object]],
    source_responsibilities: np.ndarray,
    availability: np.ndarray,
    cell_mask: np.ndarray | None = None,
) -> float:
    """Return held-out log likelihood divided by observed test time points.

    Length normalization is evaluation-only.  It is not used by any fitting
    objective or allocation update.
    """

    responsibilities = np.asarray(source_responsibilities, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    selected = availability if cell_mask is None else availability & np.asarray(cell_mask, dtype=bool)
    n_sources, n_subjects, n_clusters = responsibilities.shape
    if len(test_data) != n_sources or len(source_models) != n_sources:
        raise ValueError("test data, models, and responsibilities disagree on source count")
    total_log_likelihood = 0.0
    total_time = 0
    for source in range(n_sources):
        if len(test_data[source]) != n_subjects or len(source_models[source]) != n_clusters:
            raise ValueError("test data/model shapes do not match responsibilities")
        for subject in range(n_subjects):
            if not selected[source, subject]:
                continue
            trials = _cell_to_trials(test_data[source][subject])
            if not trials:
                continue
            cluster_log_likelihood = np.empty(n_clusters)
            for cluster, model in enumerate(source_models[source]):
                cluster_log_likelihood[cluster] = sum(
                    forward_backward(trial, model).log_likelihood for trial in trials
                )
            mixture_weights = responsibilities[source, subject]
            mixture_weights = mixture_weights / mixture_weights.sum()
            total_log_likelihood += float(
                logsumexp(
                    np.log(np.maximum(mixture_weights, 1e-300))
                    + cluster_log_likelihood
                )
            )
            total_time += sum(trial.shape[0] for trial in trials)
    if total_time == 0:
        raise ValueError("test data contain no observed time points")
    return total_log_likelihood / total_time


def child_predictive_log_likelihood_per_time(
    test_data: Sequence[Sequence[CellData]],
    candidate_child_posteriors: Sequence[Sequence[Sequence[object | None]]],
    source_responsibilities: np.ndarray,
    availability: np.ndarray,
    min_covar: float = 1e-6,
    cell_mask: np.ndarray | None = None,
) -> float:
    """Held-out mixture prediction using candidate subject-source child HMMs."""

    responsibilities = np.asarray(source_responsibilities, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    selected = availability if cell_mask is None else availability & np.asarray(cell_mask, dtype=bool)
    n_sources, n_subjects, n_clusters = responsibilities.shape
    total_log_likelihood = 0.0
    total_time = 0
    for source in range(n_sources):
        for subject in range(n_subjects):
            if not selected[source, subject]:
                continue
            trials = _cell_to_trials(test_data[source][subject])
            if not trials:
                continue
            candidates = candidate_child_posteriors[source][subject]
            if len(candidates) != n_clusters or any(item is None for item in candidates):
                raise ValueError("every observed cell needs one posterior per candidate cluster")
            cluster_log_likelihood = np.empty(n_clusters)
            for cluster, fitted in enumerate(candidates):
                cluster_log_likelihood[cluster] = sum(
                    posterior_predictive_forward_backward(
                        trial, fitted.posterior
                    ).log_likelihood
                    for trial in trials
                )
            weights = responsibilities[source, subject]
            weights = weights / weights.sum()
            total_log_likelihood += float(
                logsumexp(np.log(np.maximum(weights, 1e-300)) + cluster_log_likelihood)
            )
            total_time += sum(trial.shape[0] for trial in trials)
    if total_time == 0:
        raise ValueError("test data contain no observed time points")
    return total_log_likelihood / total_time
