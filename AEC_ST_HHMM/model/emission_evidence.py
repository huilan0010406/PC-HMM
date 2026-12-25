"""Global-versus-local sequence evidence used by selective transfer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .forward_backward import forward_backward, logsumexp


def _normalized_weights(weights: Sequence[float] | None, size: int) -> np.ndarray:
    if weights is None:
        return np.full(size, 1.0 / size)
    values = np.asarray(weights, dtype=float)
    if values.shape != (size,) or np.any(values < 0.0) or values.sum() <= 0.0:
        raise ValueError("mixture weights must be nonnegative and have positive sum")
    return values / values.sum()


def mixture_log_likelihood(
    sequences: Sequence[np.ndarray],
    models: Sequence[object],
    weights: Sequence[float] | None = None,
) -> float:
    """Log likelihood of a subject/source cell under an HMM mixture.

    Repeated trials are conditionally independent given one shared cell-level
    mixture allocation, consistent with a single ``Z_is``.
    """

    if not models:
        raise ValueError("at least one model is required")
    mixture_weights = _normalized_weights(weights, len(models))
    log_weights = np.log(np.maximum(mixture_weights, np.finfo(float).tiny))
    component_likelihoods = np.zeros(len(models), dtype=float)
    for sequence in sequences:
        component_likelihoods += np.array(
            [forward_backward(sequence, model).log_likelihood for model in models]
        )
    return float(logsumexp(log_weights + component_likelihoods))


def compute_emission_evidence(
    sequences: Sequence[np.ndarray] | np.ndarray,
    global_model: object | Sequence[object],
    local_model: object | Sequence[object],
    global_weights: Sequence[float] | None = None,
    local_weights: Sequence[float] | None = None,
) -> float:
    """Compute ``E_is = log p(Y_is|global) - log p(Y_is|local)``.

    No likelihood term is divided by sequence length.  This deliberately
    enforces the specification's prohibition on explicit length correction.
    """

    if isinstance(sequences, np.ndarray):
        trial_list = [sequences]
    else:
        trial_list = list(sequences)
    global_models = list(global_model) if isinstance(global_model, (list, tuple)) else [global_model]
    local_models = list(local_model) if isinstance(local_model, (list, tuple)) else [local_model]
    global_ll = mixture_log_likelihood(trial_list, global_models, global_weights)
    local_ll = mixture_log_likelihood(trial_list, local_models, local_weights)
    return float(global_ll - local_ll)
