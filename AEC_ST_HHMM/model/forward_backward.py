"""Numerically stable forward-backward inference for Gaussian HMMs."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


_TINY = np.finfo(float).tiny


class ForwardBackwardResult(NamedTuple):
    """Posterior state and transition probabilities for one sequence."""

    gamma: np.ndarray
    xi: np.ndarray
    log_likelihood: float


def logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    """A small NumPy-only implementation of log-sum-exp."""

    values = np.asarray(values, dtype=float)
    maximum = np.max(values, axis=axis, keepdims=True)
    finite_maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    total = np.sum(np.exp(values - finite_maximum), axis=axis, keepdims=True)
    result = finite_maximum + np.log(np.maximum(total, _TINY))
    if axis is None:
        return np.asarray(result.squeeze())
    return np.squeeze(result, axis=axis)


def gaussian_log_prob(
    observations: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    min_covar: float = 1e-8,
) -> np.ndarray:
    """Return ``log N(y_t | mean_h, covariance_h)`` for all t and h."""

    observations = np.asarray(observations, dtype=float)
    means = np.asarray(means, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    if observations.ndim != 2:
        raise ValueError("observations must have shape (time, dimension)")
    if means.ndim != 2 or means.shape[1] != observations.shape[1]:
        raise ValueError("means must have shape (states, dimension)")
    if covariances.shape != (means.shape[0], means.shape[1], means.shape[1]):
        raise ValueError("covariances must have shape (states, dimension, dimension)")
    if observations.shape[0] == 0:
        raise ValueError("an HMM sequence cannot be empty")
    if not np.all(np.isfinite(observations)):
        raise ValueError("observations contain NaN or infinite values")

    n_states, dimension = means.shape
    output = np.empty((observations.shape[0], n_states), dtype=float)
    identity = np.eye(dimension)
    constant = dimension * np.log(2.0 * np.pi)

    for state in range(n_states):
        covariance = 0.5 * (covariances[state] + covariances[state].T)
        jitter = min_covar
        for _ in range(8):
            try:
                chol = np.linalg.cholesky(covariance + jitter * identity)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            raise np.linalg.LinAlgError("emission covariance is not positive definite")
        difference = observations - means[state]
        solved = np.linalg.solve(chol, difference.T)
        quadratic = np.sum(solved * solved, axis=0)
        log_determinant = 2.0 * np.sum(np.log(np.diag(chol)))
        output[:, state] = -0.5 * (constant + log_determinant + quadratic)
    return output


def forward_backward(observations: np.ndarray, model: object) -> ForwardBackwardResult:
    """Run log-domain forward-backward for a Gaussian HMM.

    ``model`` must expose ``initial``, ``transition``, ``means`` and
    ``covariances`` arrays. Keeping this function duck-typed avoids a circular
    dependency with :mod:`hmm_update`.
    """

    observations = np.asarray(observations, dtype=float)
    initial = np.asarray(model.initial, dtype=float)
    transition = np.asarray(model.transition, dtype=float)
    n_states = initial.size
    if transition.shape != (n_states, n_states):
        raise ValueError("transition matrix shape does not match initial probabilities")

    log_initial = np.log(np.maximum(initial, _TINY))
    log_transition = np.log(np.maximum(transition, _TINY))
    log_emission = gaussian_log_prob(observations, model.means, model.covariances)
    n_time = observations.shape[0]

    log_alpha = np.empty((n_time, n_states), dtype=float)
    log_alpha[0] = log_initial + log_emission[0]
    for time in range(1, n_time):
        log_alpha[time] = log_emission[time] + logsumexp(
            log_alpha[time - 1][:, None] + log_transition, axis=0
        )
    log_likelihood = float(logsumexp(log_alpha[-1]))

    log_beta = np.zeros((n_time, n_states), dtype=float)
    for time in range(n_time - 2, -1, -1):
        log_beta[time] = logsumexp(
            log_transition + log_emission[time + 1][None, :] + log_beta[time + 1][None, :],
            axis=1,
        )

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1)[:, None]
    gamma = np.exp(log_gamma)

    xi = np.empty((max(n_time - 1, 0), n_states, n_states), dtype=float)
    for time in range(n_time - 1):
        log_xi = (
            log_alpha[time][:, None]
            + log_transition
            + log_emission[time + 1][None, :]
            + log_beta[time + 1][None, :]
        )
        log_xi -= logsumexp(log_xi)
        xi[time] = np.exp(log_xi)

    return ForwardBackwardResult(gamma=gamma, xi=xi, log_likelihood=log_likelihood)
