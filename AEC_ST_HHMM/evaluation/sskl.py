"""Simple symmetric KL divergence for aligned Gaussian HMM parameters."""

from __future__ import annotations

from itertools import permutations
from typing import Sequence

import numpy as np

from ..model.hmm_update import GaussianHMM
from ..model.negative_transfer import best_state_permutation, reorder_hmm


_EPS = 1e-12


def _categorical_kl(first: np.ndarray, second: np.ndarray) -> float:
    first = np.maximum(np.asarray(first, dtype=float), _EPS)
    second = np.maximum(np.asarray(second, dtype=float), _EPS)
    first = first / first.sum()
    second = second / second.sum()
    return float(np.sum(first * (np.log(first) - np.log(second))))


def _gaussian_kl(
    mean_first: np.ndarray,
    covariance_first: np.ndarray,
    mean_second: np.ndarray,
    covariance_second: np.ndarray,
) -> float:
    dimension = mean_first.size
    covariance_first = 0.5 * (covariance_first + covariance_first.T)
    covariance_second = 0.5 * (covariance_second + covariance_second.T)
    inverse_second = np.linalg.pinv(covariance_second)
    difference = mean_second - mean_first
    sign_first, logdet_first = np.linalg.slogdet(covariance_first)
    sign_second, logdet_second = np.linalg.slogdet(covariance_second)
    if sign_first <= 0 or sign_second <= 0:
        raise ValueError("Gaussian covariance matrices must be positive definite")
    return 0.5 * float(
        np.trace(inverse_second @ covariance_first)
        + difference.T @ inverse_second @ difference
        - dimension
        + logdet_second
        - logdet_first
    )


def hmm_sskl(estimate: GaussianHMM, truth: GaussianHMM) -> float:
    """Compute state-aligned symmetric parameter KL for two HMMs."""

    order = best_state_permutation(truth, estimate)
    aligned = reorder_hmm(estimate, order)
    initial = 0.5 * (
        _categorical_kl(truth.initial, aligned.initial)
        + _categorical_kl(aligned.initial, truth.initial)
    )
    transition = np.mean(
        [
            0.5
            * (
                _categorical_kl(truth.transition[state], aligned.transition[state])
                + _categorical_kl(aligned.transition[state], truth.transition[state])
            )
            for state in range(truth.n_states)
        ]
    )
    emission = np.mean(
        [
            0.5
            * (
                _gaussian_kl(
                    truth.means[state],
                    truth.covariances[state],
                    aligned.means[state],
                    aligned.covariances[state],
                )
                + _gaussian_kl(
                    aligned.means[state],
                    aligned.covariances[state],
                    truth.means[state],
                    truth.covariances[state],
                )
            )
            for state in range(truth.n_states)
        ]
    )
    return float(initial + transition + emission)


def matched_collection_sskl(
    estimates: Sequence[GaussianHMM],
    truths: Sequence[GaussianHMM],
) -> float:
    """Match HMM mixture components and return their mean SSKL."""

    if len(estimates) != len(truths) or not estimates:
        raise ValueError("estimate and truth collections must have equal nonzero length")
    count = len(truths)
    cost = np.asarray(
        [[hmm_sskl(estimate, truth) for estimate in estimates] for truth in truths]
    )
    if count <= 8:
        order = min(
            permutations(range(count)),
            key=lambda candidate: sum(cost[index, candidate[index]] for index in range(count)),
        )
    else:
        remaining = set(range(count))
        selected = []
        for truth_index in range(count):
            choice = min(remaining, key=lambda item: cost[truth_index, item])
            selected.append(choice)
            remaining.remove(choice)
        order = tuple(selected)
    return float(np.mean([cost[index, order[index]] for index in range(count)]))


def mean_source_sskl(
    estimates: Sequence[Sequence[GaussianHMM]],
    truths: Sequence[Sequence[GaussianHMM]],
) -> float:
    """Average matched collection SSKL over sources."""

    if len(estimates) != len(truths) or not estimates:
        raise ValueError("source model collections must have equal nonzero length")
    return float(
        np.mean(
            [
                matched_collection_sskl(estimate_source, truth_source)
                for estimate_source, truth_source in zip(estimates, truths)
            ]
        )
    )
