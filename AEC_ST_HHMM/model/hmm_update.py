"""Gaussian HMM representation, initialization, and weighted EM updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .forward_backward import forward_backward


_EPS = 1e-12


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.maximum(np.asarray(vector, dtype=float), _EPS)
    return vector / vector.sum()


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.maximum(np.asarray(matrix, dtype=float), _EPS)
    return matrix / matrix.sum(axis=1, keepdims=True)


def _regularize_covariance(covariance: np.ndarray, minimum: float) -> np.ndarray:
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, minimum)
    return (eigenvectors * eigenvalues) @ eigenvectors.T


@dataclass
class GaussianHMM:
    """An HMM with full-covariance multivariate Gaussian emissions."""

    initial: np.ndarray
    transition: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    def __post_init__(self) -> None:
        self.initial = _normalize(self.initial)
        self.transition = _normalize_rows(self.transition)
        self.means = np.asarray(self.means, dtype=float)
        self.covariances = np.asarray(self.covariances, dtype=float)
        self.validate()

    @property
    def n_states(self) -> int:
        return int(self.initial.size)

    @property
    def dimension(self) -> int:
        return int(self.means.shape[1])

    def validate(self) -> None:
        if self.means.ndim != 2:
            raise ValueError("means must have shape (states, dimension)")
        expected_covariance_shape = (self.n_states, self.dimension, self.dimension)
        if self.transition.shape != (self.n_states, self.n_states):
            raise ValueError("transition must have shape (states, states)")
        if self.means.shape[0] != self.n_states:
            raise ValueError("means and initial probabilities disagree on state count")
        if self.covariances.shape != expected_covariance_shape:
            raise ValueError(f"covariances must have shape {expected_covariance_shape}")
        arrays = (self.initial, self.transition, self.means, self.covariances)
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("HMM parameters must be finite")

    def copy(self) -> "GaussianHMM":
        return GaussianHMM(
            self.initial.copy(),
            self.transition.copy(),
            self.means.copy(),
            self.covariances.copy(),
        )

    def to_dict(self) -> dict[str, list]:
        return {
            "initial": self.initial.tolist(),
            "transition": self.transition.tolist(),
            "means": self.means.tolist(),
            "covariances": self.covariances.tolist(),
        }


@dataclass
class HMMSufficientStatistics:
    initial: np.ndarray
    transitions: np.ndarray
    occupancy: np.ndarray
    first_moment: np.ndarray
    second_moment: np.ndarray
    weighted_log_likelihood: float
    effective_sequences: float


def _stack_observations(sequences: Iterable[np.ndarray]) -> np.ndarray:
    arrays = [np.asarray(sequence, dtype=float) for sequence in sequences]
    if not arrays:
        raise ValueError("at least one sequence is required")
    dimension = arrays[0].shape[1]
    if any(array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != dimension for array in arrays):
        raise ValueError("all sequences must be non-empty matrices with a common dimension")
    return np.concatenate(arrays, axis=0)


def _kmeans_observations(
    observations: np.ndarray,
    n_states: int,
    rng: np.random.Generator,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Small dependency-free k-means used only for HMM initialization."""

    n_observations = observations.shape[0]
    first = int(rng.integers(n_observations))
    centers = [observations[first]]
    distances = np.sum((observations - centers[0]) ** 2, axis=1)
    for _ in range(1, n_states):
        if distances.sum() <= _EPS:
            index = int(rng.integers(n_observations))
        else:
            index = int(rng.choice(n_observations, p=distances / distances.sum()))
        centers.append(observations[index])
        new_distances = np.sum((observations - centers[-1]) ** 2, axis=1)
        distances = np.minimum(distances, new_distances)
    centers_array = np.asarray(centers, dtype=float)

    labels = np.zeros(n_observations, dtype=int)
    for _ in range(max_iter):
        squared = np.sum((observations[:, None, :] - centers_array[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(squared, axis=1)
        if np.array_equal(labels, new_labels):
            labels = new_labels
            break
        labels = new_labels
        for state in range(n_states):
            members = observations[labels == state]
            if members.size:
                centers_array[state] = members.mean(axis=0)
            else:
                centers_array[state] = observations[int(rng.integers(n_observations))]
    return centers_array, labels


def initialize_hmm(
    sequences: Sequence[np.ndarray],
    n_states: int,
    rng: np.random.Generator,
    min_covar: float = 1e-4,
) -> GaussianHMM:
    """Initialize an HMM from pooled observations without external packages."""

    if n_states < 1:
        raise ValueError("n_states must be positive")
    observations = _stack_observations(sequences)
    means, labels = _kmeans_observations(observations, n_states, rng)
    dimension = observations.shape[1]
    if observations.shape[0] > 1:
        global_covariance = np.cov(observations, rowvar=False)
    else:
        global_covariance = np.eye(dimension)
    global_covariance = np.atleast_2d(global_covariance)
    global_covariance = _regularize_covariance(global_covariance, min_covar)

    covariances = np.empty((n_states, dimension, dimension), dtype=float)
    for state in range(n_states):
        members = observations[labels == state]
        if members.shape[0] > dimension:
            covariance = np.atleast_2d(np.cov(members, rowvar=False))
        else:
            covariance = global_covariance
        covariances[state] = _regularize_covariance(covariance, min_covar)

    if n_states == 1:
        transition = np.ones((1, 1))
    else:
        transition = np.full((n_states, n_states), 0.15 / (n_states - 1))
        np.fill_diagonal(transition, 0.85)
    return GaussianHMM(
        initial=np.full(n_states, 1.0 / n_states),
        transition=transition,
        means=means,
        covariances=covariances,
    )


def expected_sufficient_statistics(
    sequences: Sequence[np.ndarray],
    model: GaussianHMM,
    weights: Sequence[float] | None = None,
) -> HMMSufficientStatistics:
    """Collect forward-backward sufficient statistics with sequence weights."""

    if weights is None:
        weights_array = np.ones(len(sequences), dtype=float)
    else:
        weights_array = np.asarray(weights, dtype=float)
    if weights_array.shape != (len(sequences),):
        raise ValueError("weights must contain one value per sequence")
    if np.any(weights_array < 0.0) or not np.all(np.isfinite(weights_array)):
        raise ValueError("weights must be finite and nonnegative")

    n_states, dimension = model.n_states, model.dimension
    initial = np.zeros(n_states)
    transitions = np.zeros((n_states, n_states))
    occupancy = np.zeros(n_states)
    first_moment = np.zeros((n_states, dimension))
    second_moment = np.zeros((n_states, dimension, dimension))
    weighted_log_likelihood = 0.0

    for sequence, weight in zip(sequences, weights_array):
        if weight <= _EPS:
            continue
        sequence = np.asarray(sequence, dtype=float)
        posterior = forward_backward(sequence, model)
        initial += weight * posterior.gamma[0]
        if posterior.xi.size:
            transitions += weight * posterior.xi.sum(axis=0)
        state_weights = weight * posterior.gamma
        occupancy += state_weights.sum(axis=0)
        first_moment += state_weights.T @ sequence
        for state in range(n_states):
            second_moment[state] += (sequence * state_weights[:, state, None]).T @ sequence
        weighted_log_likelihood += weight * posterior.log_likelihood

    return HMMSufficientStatistics(
        initial=initial,
        transitions=transitions,
        occupancy=occupancy,
        first_moment=first_moment,
        second_moment=second_moment,
        weighted_log_likelihood=float(weighted_log_likelihood),
        effective_sequences=float(weights_array.sum()),
    )


def update_hmm(
    sequences: Sequence[np.ndarray],
    model: GaussianHMM,
    weights: Sequence[float] | None = None,
    prior: GaussianHMM | None = None,
    prior_strength: float = 0.0,
    min_covar: float = 1e-4,
) -> tuple[GaussianHMM, float]:
    """Perform one weighted MAP-EM HMM update.

    ``prior_strength`` acts as an effective number of parent observations.  A
    value of zero gives the ordinary maximum-likelihood M-step.
    """

    if prior_strength < 0.0:
        raise ValueError("prior_strength must be nonnegative")
    if prior is not None and (prior.n_states != model.n_states or prior.dimension != model.dimension):
        raise ValueError("prior and model must have the same HMM structure")
    statistics = expected_sufficient_statistics(sequences, model, weights)
    parent = prior if prior is not None else model
    strength = float(prior_strength)

    initial = _normalize(statistics.initial + strength * parent.initial + _EPS)
    transition = _normalize_rows(statistics.transitions + strength * parent.transition + _EPS)
    means = np.empty_like(model.means)
    covariances = np.empty_like(model.covariances)

    for state in range(model.n_states):
        count = statistics.occupancy[state]
        denominator = count + strength
        if denominator <= _EPS:
            means[state] = model.means[state]
            covariances[state] = model.covariances[state]
            continue
        means[state] = (
            statistics.first_moment[state] + strength * parent.means[state]
        ) / denominator
        parent_second = parent.covariances[state] + np.outer(parent.means[state], parent.means[state])
        second = (statistics.second_moment[state] + strength * parent_second) / denominator
        covariance = second - np.outer(means[state], means[state])
        covariances[state] = _regularize_covariance(covariance, min_covar)

    updated = GaussianHMM(initial, transition, means, covariances)
    return updated, statistics.weighted_log_likelihood


def fit_hmm(
    sequences: Sequence[np.ndarray],
    n_states: int,
    rng: np.random.Generator,
    weights: Sequence[float] | None = None,
    n_iter: int = 10,
    min_covar: float = 1e-4,
) -> GaussianHMM:
    """Initialize and fit a Gaussian HMM for a fixed number of EM iterations."""

    model = initialize_hmm(sequences, n_states, rng, min_covar)
    for _ in range(max(0, n_iter)):
        model, _ = update_hmm(sequences, model, weights=weights, min_covar=min_covar)
    return model


def blend_hmms(models: Sequence[GaussianHMM], weights: Sequence[float]) -> GaussianHMM:
    """Moment-match state-aligned HMMs into a single model."""

    if not models:
        raise ValueError("at least one HMM is required")
    weights_array = _normalize(np.asarray(weights, dtype=float))
    if weights_array.shape != (len(models),):
        raise ValueError("weights must contain one value per HMM")
    reference = models[0]
    if any(model.n_states != reference.n_states or model.dimension != reference.dimension for model in models):
        raise ValueError("all HMMs must have the same structure")

    initial = sum(weight * model.initial for weight, model in zip(weights_array, models))
    transition = sum(weight * model.transition for weight, model in zip(weights_array, models))
    means = sum(weight * model.means for weight, model in zip(weights_array, models))
    covariances = np.zeros_like(reference.covariances)
    for weight, model in zip(weights_array, models):
        difference = model.means - means
        for state in range(reference.n_states):
            covariances[state] += weight * (
                model.covariances[state] + np.outer(difference[state], difference[state])
            )
    return GaussianHMM(initial, transition, means, covariances)
