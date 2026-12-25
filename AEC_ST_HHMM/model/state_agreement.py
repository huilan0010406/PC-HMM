"""Latent-state posterior agreement for AEC-ST-HHMM."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_state_agreement(
    global_gamma: np.ndarray | Sequence[np.ndarray],
    local_gamma: np.ndarray | Sequence[np.ndarray],
    local_state_order: Sequence[int] | None = None,
) -> float:
    """Compute the time-averaged posterior inner product.

    For repeated trials, the numerator and denominator are pooled over all
    time points. ``local_state_order`` reorders local states into the global
    state's labeling before agreement is evaluated.
    """

    global_trials = [global_gamma] if isinstance(global_gamma, np.ndarray) else list(global_gamma)
    local_trials = [local_gamma] if isinstance(local_gamma, np.ndarray) else list(local_gamma)
    if len(global_trials) != len(local_trials):
        raise ValueError("global and local posteriors must have the same number of trials")
    if not global_trials:
        raise ValueError("at least one posterior trial is required")

    numerator = 0.0
    total_time = 0
    for global_values, local_values in zip(global_trials, local_trials):
        global_values = np.asarray(global_values, dtype=float)
        local_values = np.asarray(local_values, dtype=float)
        if local_state_order is not None:
            local_values = local_values[:, np.asarray(local_state_order, dtype=int)]
        if global_values.shape != local_values.shape or global_values.ndim != 2:
            raise ValueError("paired posterior arrays must have shape (time, states)")
        numerator += float(np.sum(global_values * local_values))
        total_time += global_values.shape[0]
    if total_time == 0:
        raise ValueError("posterior trials cannot be empty")
    return numerator / total_time
