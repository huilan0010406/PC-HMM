"""Sampling and perturbation helpers for Gaussian HMM simulation."""

from __future__ import annotations

import numpy as np

from ..model.hmm_update import GaussianHMM


def generate_hmm_sequence(
    model: GaussianHMM,
    length: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one observation and hidden-state sequence from ``model``."""

    if length < 1:
        raise ValueError("length must be positive")
    states = np.empty(length, dtype=int)
    observations = np.empty((length, model.dimension), dtype=float)
    states[0] = int(rng.choice(model.n_states, p=model.initial))
    observations[0] = rng.multivariate_normal(
        model.means[states[0]], model.covariances[states[0]]
    )
    for time in range(1, length):
        states[time] = int(rng.choice(model.n_states, p=model.transition[states[time - 1]]))
        observations[time] = rng.multivariate_normal(
            model.means[states[time]], model.covariances[states[time]]
        )
    return observations, states


def make_cluster_hmm(
    cluster: int,
    n_states: int,
    dimension: int,
    rng: np.random.Generator,
    cluster_separation: float = 5.0,
) -> GaussianHMM:
    """Construct a separated but nontrivial ground-truth cluster HMM."""

    initial = rng.dirichlet(np.linspace(2.5, 1.0, n_states))
    transition = np.empty((n_states, n_states))
    for state in range(n_states):
        concentration = np.full(n_states, 0.8)
        concentration[state] = 7.0
        transition[state] = rng.dirichlet(concentration)
    if cluster_separation <= 0.0:
        raise ValueError("cluster_separation must be positive")
    base = np.full(dimension, cluster_separation * cluster)
    means = np.empty((n_states, dimension))
    for state in range(n_states):
        direction = np.zeros(dimension)
        direction[state % dimension] = 2.5 * (state - 0.5 * (n_states - 1))
        means[state] = base + direction + rng.normal(0.0, 0.15, dimension)
    covariances = np.empty((n_states, dimension, dimension))
    for state in range(n_states):
        diagonal = 0.6 + 0.2 * rng.random(dimension) + 0.1 * state
        covariances[state] = np.diag(diagonal)
    return GaussianHMM(initial, transition, means, covariances)


def perturb_hmm(
    model: GaussianHMM,
    rng: np.random.Generator,
    transition_scale: float = 0.08,
    mean_scale: float = 0.2,
    covariance_scale: float = 0.08,
    mean_shift: np.ndarray | None = None,
) -> GaussianHMM:
    """Perturb a parent HMM while keeping its state structure unchanged."""

    initial = np.maximum(model.initial + rng.normal(0.0, transition_scale, model.n_states), 1e-3)
    transition = np.maximum(
        model.transition + rng.normal(0.0, transition_scale, model.transition.shape),
        1e-3,
    )
    means = model.means + rng.normal(0.0, mean_scale, model.means.shape)
    if mean_shift is not None:
        means = means + np.asarray(mean_shift, dtype=float)
    covariances = np.empty_like(model.covariances)
    for state in range(model.n_states):
        scale = float(np.exp(rng.normal(0.0, covariance_scale)))
        covariances[state] = model.covariances[state] * scale
    return GaussianHMM(initial, transition, means, covariances)


def sample_child_hmm(
    parent: GaussianHMM,
    strength: float,
    rng: np.random.Generator,
) -> GaussianHMM:
    """Draw a cell-specific HMM around a source-cluster prototype.

    ``strength`` is the simulation analogue of kappa: larger values make the
    child closer to its parent, while preserving a continuous random-HMM DGP.
    """

    if strength <= 0.0:
        raise ValueError("child strength must be positive")
    initial = rng.dirichlet(np.maximum(strength * parent.initial, 1e-3))
    transition = np.vstack(
        [
            rng.dirichlet(np.maximum(strength * row, 1e-3))
            for row in parent.transition
        ]
    )
    means = np.empty_like(parent.means)
    covariances = np.empty_like(parent.covariances)
    for state in range(parent.n_states):
        means[state] = rng.multivariate_normal(
            parent.means[state], parent.covariances[state] / strength
        )
        scale = float(np.exp(rng.normal(0.0, np.sqrt(2.0 / strength))))
        covariances[state] = parent.covariances[state] * scale
    return GaussianHMM(initial, transition, means, covariances)
