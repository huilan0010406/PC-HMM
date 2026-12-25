"""Transition and Gaussian-emission discrepancy for negative transfer."""

from __future__ import annotations

from itertools import permutations
from typing import NamedTuple, Sequence

import numpy as np

from .hmm_update import GaussianHMM


_EPS = 1e-12


class NegativeTransferResult(NamedTuple):
    total: float
    transition: float
    mean: float
    covariance: float
    state_order: tuple[int, ...]


def _safe_inverse(matrix: np.ndarray) -> np.ndarray:
    matrix = 0.5 * (matrix + matrix.T)
    jitter = 1e-9
    identity = np.eye(matrix.shape[0])
    for _ in range(8):
        try:
            return np.linalg.inv(matrix + jitter * identity)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    return np.linalg.pinv(matrix)


def _covariance_discrepancy(first: np.ndarray, second: np.ndarray) -> float:
    dimension = first.shape[0]
    value = 0.5 * (
        np.trace(_safe_inverse(second) @ first)
        + np.trace(_safe_inverse(first) @ second)
        - 2.0 * dimension
    )
    return float(max(value / max(dimension, 1), 0.0))


def best_state_permutation(reference: GaussianHMM, candidate: GaussianHMM) -> tuple[int, ...]:
    """Return candidate indices ordered to match the reference states."""

    if reference.n_states != candidate.n_states or reference.dimension != candidate.dimension:
        raise ValueError("models must have equal state counts and dimensions")
    n_states = reference.n_states
    cost = np.empty((n_states, n_states), dtype=float)
    for ref_state in range(n_states):
        for candidate_state in range(n_states):
            pooled = 0.5 * (
                reference.covariances[ref_state] + candidate.covariances[candidate_state]
            )
            difference = reference.means[ref_state] - candidate.means[candidate_state]
            mean_cost = float(difference @ _safe_inverse(pooled) @ difference)
            covariance_cost = _covariance_discrepancy(
                reference.covariances[ref_state], candidate.covariances[candidate_state]
            )
            cost[ref_state, candidate_state] = mean_cost + covariance_cost

    if n_states <= 8:
        return min(permutations(range(n_states)), key=lambda order: sum(cost[i, order[i]] for i in range(n_states)))

    # Large state spaces avoid factorial enumeration. This deterministic greedy
    # fallback is sufficient for diagnostics and preserves a one-to-one match.
    remaining = set(range(n_states))
    order: list[int] = []
    for ref_state in range(n_states):
        chosen = min(remaining, key=lambda item: cost[ref_state, item])
        order.append(chosen)
        remaining.remove(chosen)
    return tuple(order)


def reorder_hmm(model: GaussianHMM, state_order: Sequence[int]) -> GaussianHMM:
    """Reorder an HMM's state labels according to ``state_order``."""

    order = np.asarray(state_order, dtype=int)
    if sorted(order.tolist()) != list(range(model.n_states)):
        raise ValueError("state_order must be a permutation of all states")
    return GaussianHMM(
        initial=model.initial[order],
        transition=model.transition[np.ix_(order, order)],
        means=model.means[order],
        covariances=model.covariances[order],
    )


def _symmetric_categorical_kl(first: np.ndarray, second: np.ndarray) -> float:
    first = np.maximum(first, _EPS)
    second = np.maximum(second, _EPS)
    first = first / first.sum()
    second = second / second.sum()
    return float(0.5 * (np.sum(first * np.log(first / second)) + np.sum(second * np.log(second / first))))


def compute_negative_transfer(
    local_model: GaussianHMM,
    global_model: GaussianHMM,
    transition_weight: float = 1.0,
    mean_weight: float = 1.0,
    covariance_weight: float = 1.0,
    return_components: bool = False,
) -> float | NegativeTransferResult:
    """Compute ``N_is = D_A + D_mu + D_Sigma`` after state matching."""

    order = best_state_permutation(global_model, local_model)
    aligned = reorder_hmm(local_model, order)
    transition = np.mean(
        [
            _symmetric_categorical_kl(global_model.transition[state], aligned.transition[state])
            for state in range(global_model.n_states)
        ]
    )

    mean = 0.0
    covariance = 0.0
    for state in range(global_model.n_states):
        pooled = 0.5 * (global_model.covariances[state] + aligned.covariances[state])
        difference = global_model.means[state] - aligned.means[state]
        mean += float(difference @ _safe_inverse(pooled) @ difference) / global_model.dimension
        covariance += _covariance_discrepancy(
            global_model.covariances[state], aligned.covariances[state]
        )
    mean /= global_model.n_states
    covariance /= global_model.n_states
    total = transition_weight * transition + mean_weight * mean + covariance_weight * covariance
    result = NegativeTransferResult(
        total=float(max(total, 0.0)),
        transition=float(max(transition, 0.0)),
        mean=float(max(mean, 0.0)),
        covariance=float(max(covariance, 0.0)),
        state_order=tuple(order),
    )
    return result if return_components else result.total
