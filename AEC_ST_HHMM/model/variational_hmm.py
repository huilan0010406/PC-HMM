"""Variational Bayesian Gaussian HMM building blocks.

The parent HMM is a source-cluster prototype.  A subject-source child HMM is
given a conjugate prior centred on that prototype and is the only HMM that
generates observations.  This module deliberately contains no clustering
logic; it supplies the local variational evidence used by the structured
allocation update.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma
from typing import Sequence

import numpy as np

from .forward_backward import ForwardBackwardResult, logsumexp
from .hmm_update import GaussianHMM, HMMSufficientStatistics


_EPS = 1e-12


def _digamma(value: np.ndarray | float) -> np.ndarray:
    """Accurate-enough positive-argument digamma without SciPy."""

    x = np.asarray(value, dtype=float)
    if np.any(x <= 0.0):
        raise ValueError("digamma is only used with positive arguments")
    work = x.copy()
    result = np.zeros_like(work)
    mask = work < 8.0
    while np.any(mask):
        result[mask] -= 1.0 / work[mask]
        work[mask] += 1.0
        mask = work < 8.0
    inverse = 1.0 / work
    inverse2 = inverse * inverse
    result += (
        np.log(work)
        - 0.5 * inverse
        - inverse2
        * (1.0 / 12.0 - inverse2 * (1.0 / 120.0 - inverse2 / 252.0))
    )
    return result


def _log_multivariate_gamma(value: float, dimension: int) -> float:
    return float(
        dimension * (dimension - 1) * np.log(np.pi) / 4.0
        + sum(lgamma(value + (1.0 - index) / 2.0) for index in range(1, dimension + 1))
    )


def _regularize(matrix: np.ndarray, minimum: float) -> np.ndarray:
    matrix = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, minimum)) @ vectors.T


def _normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.maximum(np.asarray(vector, dtype=float), _EPS)
    return vector / vector.sum()


@dataclass
class BayesianGaussianHMM:
    """Mean-field posterior for a Gaussian HMM.

    Initial and transition probabilities are Dirichlet.  Each emission has a
    Normal-Wishart posterior ``N(mu | m, (beta Lambda)^-1) W(Lambda | W, nu)``.
    """

    initial_alpha: np.ndarray
    transition_alpha: np.ndarray
    mean: np.ndarray
    beta: np.ndarray
    wishart_scale: np.ndarray
    degrees: np.ndarray

    def copy(self) -> "BayesianGaussianHMM":
        return BayesianGaussianHMM(
            self.initial_alpha.copy(),
            self.transition_alpha.copy(),
            self.mean.copy(),
            self.beta.copy(),
            self.wishart_scale.copy(),
            self.degrees.copy(),
        )

    @property
    def n_states(self) -> int:
        return int(self.initial_alpha.size)

    @property
    def dimension(self) -> int:
        return int(self.mean.shape[1])

    def expected_log_initial(self) -> np.ndarray:
        return _digamma(self.initial_alpha) - _digamma(self.initial_alpha.sum())

    def expected_log_transition(self) -> np.ndarray:
        return _digamma(self.transition_alpha) - _digamma(
            self.transition_alpha.sum(axis=1)
        )[:, None]

    def expected_log_emission(self, observations: np.ndarray) -> np.ndarray:
        observations = np.asarray(observations, dtype=float)
        output = np.empty((observations.shape[0], self.n_states), dtype=float)
        dimension = self.dimension
        for state in range(self.n_states):
            sign, logdet = np.linalg.slogdet(self.wishart_scale[state])
            if sign <= 0.0:
                raise np.linalg.LinAlgError("Wishart scale must be positive definite")
            indices = np.arange(1, dimension + 1)
            expected_log_precision = float(
                np.sum(_digamma((self.degrees[state] + 1.0 - indices) / 2.0))
                + dimension * np.log(2.0)
                + logdet
            )
            difference = observations - self.mean[state]
            quadratic = np.einsum(
                "td,df,tf->t",
                difference,
                self.wishart_scale[state],
                difference,
            )
            output[:, state] = 0.5 * (
                expected_log_precision
                - dimension * np.log(2.0 * np.pi)
                - dimension / self.beta[state]
                - self.degrees[state] * quadratic
            )
        return output

    def posterior_mean_model(self, min_covar: float = 1e-6) -> GaussianHMM:
        """Return plug-in likelihood parameters, excluding mean uncertainty."""

        initial = _normalise(self.initial_alpha)
        transition = np.vstack([_normalise(row) for row in self.transition_alpha])
        covariance = np.empty_like(self.wishart_scale)
        for state in range(self.n_states):
            expected_precision = self.degrees[state] * self.wishart_scale[state]
            covariance[state] = _regularize(
                np.linalg.inv(expected_precision),
                min_covar,
            )
        return GaussianHMM(initial, transition, self.mean.copy(), covariance)

    def posterior_predictive_log_emission(
        self, observations: np.ndarray, min_covar: float = 1e-8
    ) -> np.ndarray:
        """Multivariate Student-t posterior predictive emission density."""

        observations = np.asarray(observations, dtype=float)
        dimension = self.dimension
        output = np.empty((observations.shape[0], self.n_states))
        for state in range(self.n_states):
            degrees = float(self.degrees[state] - dimension + 1.0)
            if degrees <= 0.0:
                raise ValueError("posterior predictive degrees must be positive")
            scale = (
                (self.beta[state] + 1.0)
                / (self.beta[state] * degrees)
                * np.linalg.inv(self.wishart_scale[state])
            )
            scale = _regularize(scale, min_covar)
            sign, logdet = np.linalg.slogdet(scale)
            if sign <= 0.0:
                raise np.linalg.LinAlgError("predictive scale must be positive definite")
            difference = observations - self.mean[state]
            quadratic = np.einsum(
                "td,df,tf->t", difference, np.linalg.inv(scale), difference
            )
            constant = (
                lgamma((degrees + dimension) / 2.0)
                - lgamma(degrees / 2.0)
                - 0.5 * (dimension * np.log(degrees * np.pi) + logdet)
            )
            output[:, state] = constant - 0.5 * (degrees + dimension) * np.log1p(
                quadratic / degrees
            )
        return output


def posterior_from_model(
    model: GaussianHMM,
    concentration: float = 8.0,
    emission_strength: float = 2.0,
    min_covar: float = 1e-6,
) -> BayesianGaussianHMM:
    """Construct a proper conjugate distribution centred on a fitted HMM."""

    dimension = model.dimension
    degrees = np.full(model.n_states, dimension + 2.0 + emission_strength)
    scale = np.empty_like(model.covariances)
    for state in range(model.n_states):
        covariance = _regularize(model.covariances[state], min_covar)
        scale[state] = _regularize(
            np.linalg.inv(covariance) / degrees[state], min_covar
        )
    return BayesianGaussianHMM(
        initial_alpha=1.0 + concentration * model.initial,
        transition_alpha=1.0 + concentration * model.transition,
        mean=model.means.copy(),
        beta=np.full(model.n_states, max(emission_strength, 1e-3)),
        wishart_scale=scale,
        degrees=degrees,
    )


def child_prior_from_parent(
    parent: BayesianGaussianHMM,
    strength: float,
    min_covar: float = 1e-6,
) -> BayesianGaussianHMM:
    """Create the conditional child-HMM prior centred on a parent posterior."""

    model = parent.posterior_mean_model(min_covar)
    concentration = max(float(strength), 1e-3)
    dimension = model.dimension
    degrees = np.full(model.n_states, dimension + 2.0 + concentration)
    scale = np.empty_like(model.covariances)
    for state in range(model.n_states):
        covariance = _regularize(model.covariances[state], min_covar)
        scale[state] = _regularize(
            np.linalg.inv(covariance) / degrees[state], min_covar
        )
    return BayesianGaussianHMM(
        initial_alpha=np.maximum(concentration * model.initial, _EPS),
        transition_alpha=np.maximum(
            concentration * model.transition, _EPS
        ),
        mean=model.means.copy(),
        beta=np.full(model.n_states, concentration),
        wishart_scale=scale,
        degrees=degrees,
    )


def variational_forward_backward(
    observations: np.ndarray,
    posterior: BayesianGaussianHMM,
) -> ForwardBackwardResult:
    """Forward-backward using expected log HMM potentials."""

    log_initial = posterior.expected_log_initial()
    log_transition = posterior.expected_log_transition()
    log_emission = posterior.expected_log_emission(observations)
    n_time, n_states = log_emission.shape
    log_alpha = np.empty((n_time, n_states))
    log_alpha[0] = log_initial + log_emission[0]
    for time in range(1, n_time):
        log_alpha[time] = log_emission[time] + logsumexp(
            log_alpha[time - 1][:, None] + log_transition, axis=0
        )
    log_normalizer = float(logsumexp(log_alpha[-1]))
    log_beta = np.zeros((n_time, n_states))
    for time in range(n_time - 2, -1, -1):
        log_beta[time] = logsumexp(
            log_transition
            + log_emission[time + 1][None, :]
            + log_beta[time + 1][None, :],
            axis=1,
        )
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1)[:, None]
    gamma = np.exp(log_gamma)
    xi = np.empty((max(0, n_time - 1), n_states, n_states))
    for time in range(n_time - 1):
        value = (
            log_alpha[time][:, None]
            + log_transition
            + log_emission[time + 1][None, :]
            + log_beta[time + 1][None, :]
        )
        value -= logsumexp(value)
        xi[time] = np.exp(value)
    return ForwardBackwardResult(gamma, xi, log_normalizer)


def posterior_predictive_forward_backward(
    observations: np.ndarray,
    posterior: BayesianGaussianHMM,
) -> ForwardBackwardResult:
    """Forward-backward under the integrated Student-t child prediction."""

    initial = posterior.initial_alpha / posterior.initial_alpha.sum()
    transition = posterior.transition_alpha / posterior.transition_alpha.sum(
        axis=1, keepdims=True
    )
    log_initial = np.log(np.maximum(initial, _EPS))
    log_transition = np.log(np.maximum(transition, _EPS))
    log_emission = posterior.posterior_predictive_log_emission(observations)
    n_time, n_states = log_emission.shape
    log_alpha = np.empty((n_time, n_states))
    log_alpha[0] = log_initial + log_emission[0]
    for time in range(1, n_time):
        log_alpha[time] = log_emission[time] + logsumexp(
            log_alpha[time - 1][:, None] + log_transition, axis=0
        )
    log_normalizer = float(logsumexp(log_alpha[-1]))
    log_beta = np.zeros((n_time, n_states))
    for time in range(n_time - 2, -1, -1):
        log_beta[time] = logsumexp(
            log_transition
            + log_emission[time + 1][None, :]
            + log_beta[time + 1][None, :],
            axis=1,
        )
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1)[:, None]
    gamma = np.exp(log_gamma)
    xi = np.empty((max(0, n_time - 1), n_states, n_states))
    for time in range(n_time - 1):
        value = (
            log_alpha[time][:, None]
            + log_transition
            + log_emission[time + 1][None, :]
            + log_beta[time + 1][None, :]
        )
        value -= logsumexp(value)
        xi[time] = np.exp(value)
    return ForwardBackwardResult(gamma, xi, log_normalizer)


def collect_statistics(
    sequences: Sequence[np.ndarray],
    posterior: BayesianGaussianHMM,
    weights: Sequence[float] | None = None,
) -> HMMSufficientStatistics:
    if weights is None:
        weights_array = np.ones(len(sequences))
    else:
        weights_array = np.asarray(weights, dtype=float)
    if weights_array.shape != (len(sequences),):
        raise ValueError("weights must contain one value per sequence")
    states, dimension = posterior.n_states, posterior.dimension
    initial = np.zeros(states)
    transitions = np.zeros((states, states))
    occupancy = np.zeros(states)
    first = np.zeros((states, dimension))
    second = np.zeros((states, dimension, dimension))
    normalizer = 0.0
    for sequence, weight in zip(sequences, weights_array):
        if weight <= _EPS:
            continue
        fb = variational_forward_backward(sequence, posterior)
        initial += weight * fb.gamma[0]
        if fb.xi.size:
            transitions += weight * fb.xi.sum(axis=0)
        state_weight = weight * fb.gamma
        occupancy += state_weight.sum(axis=0)
        first += state_weight.T @ sequence
        for state in range(states):
            second[state] += (sequence * state_weight[:, state, None]).T @ sequence
        normalizer += weight * fb.log_likelihood
    return HMMSufficientStatistics(
        initial,
        transitions,
        occupancy,
        first,
        second,
        float(normalizer),
        float(weights_array.sum()),
    )


def conjugate_update(
    prior: BayesianGaussianHMM,
    statistics: HMMSufficientStatistics,
    min_covar: float = 1e-6,
) -> BayesianGaussianHMM:
    posterior = prior.copy()
    posterior.initial_alpha += statistics.initial
    posterior.transition_alpha += statistics.transitions
    dimension = prior.dimension
    for state in range(prior.n_states):
        count = float(statistics.occupancy[state])
        if count <= _EPS:
            continue
        sample_mean = statistics.first_moment[state] / count
        scatter = (
            statistics.second_moment[state]
            - count * np.outer(sample_mean, sample_mean)
        )
        scatter = _regularize(scatter, 0.0)
        beta0 = prior.beta[state]
        beta = beta0 + count
        difference = sample_mean - prior.mean[state]
        inverse_scale = (
            np.linalg.inv(prior.wishart_scale[state])
            + scatter
            + (beta0 * count / beta) * np.outer(difference, difference)
        )
        posterior.mean[state] = (beta0 * prior.mean[state] + count * sample_mean) / beta
        posterior.beta[state] = beta
        posterior.degrees[state] = prior.degrees[state] + count
        posterior.wishart_scale[state] = _regularize(
            np.linalg.inv(_regularize(inverse_scale, min_covar)), min_covar
        )
        if posterior.degrees[state] <= dimension - 1:
            raise ValueError("invalid Wishart degrees of freedom")
    return posterior


def _dirichlet_kl(alpha: np.ndarray, prior: np.ndarray) -> float:
    alpha = np.asarray(alpha, dtype=float)
    prior = np.asarray(prior, dtype=float)
    return float(
        lgamma(float(alpha.sum()))
        - sum(lgamma(float(value)) for value in alpha.flat)
        - lgamma(float(prior.sum()))
        + sum(lgamma(float(value)) for value in prior.flat)
        + np.sum((alpha - prior) * (_digamma(alpha) - _digamma(alpha.sum())))
    )


def _normal_wishart_kl(
    posterior: BayesianGaussianHMM,
    prior: BayesianGaussianHMM,
    state: int,
) -> float:
    dimension = posterior.dimension
    wq = posterior.wishart_scale[state]
    wp = prior.wishart_scale[state]
    nq = float(posterior.degrees[state])
    np_ = float(prior.degrees[state])
    bq = float(posterior.beta[state])
    bp = float(prior.beta[state])
    sign_q, logdet_q = np.linalg.slogdet(wq)
    sign_p, logdet_p = np.linalg.slogdet(wp)
    if sign_q <= 0.0 or sign_p <= 0.0:
        return float("inf")
    indices = np.arange(1, dimension + 1)
    expected_logdet = float(
        np.sum(_digamma((nq + 1.0 - indices) / 2.0))
        + dimension * np.log(2.0)
        + logdet_q
    )
    log_z_q = (
        nq * dimension * np.log(2.0) / 2.0
        + nq * logdet_q / 2.0
        + _log_multivariate_gamma(nq / 2.0, dimension)
    )
    log_z_p = (
        np_ * dimension * np.log(2.0) / 2.0
        + np_ * logdet_p / 2.0
        + _log_multivariate_gamma(np_ / 2.0, dimension)
    )
    wishart_kl = (
        0.5 * (nq - np_) * expected_logdet
        - 0.5 * nq * dimension
        + 0.5 * nq * np.trace(np.linalg.solve(wp, wq))
        - log_z_q
        + log_z_p
    )
    difference = posterior.mean[state] - prior.mean[state]
    normal_kl = 0.5 * (
        dimension * (bp / bq - 1.0 + np.log(bq / bp))
        + bp * nq * difference @ wq @ difference
    )
    return float(max(wishart_kl + normal_kl, 0.0))


def kl_divergence(
    posterior: BayesianGaussianHMM,
    prior: BayesianGaussianHMM,
) -> float:
    value = _dirichlet_kl(posterior.initial_alpha, prior.initial_alpha)
    for state in range(prior.n_states):
        value += _dirichlet_kl(
            posterior.transition_alpha[state], prior.transition_alpha[state]
        )
        value += _normal_wishart_kl(posterior, prior, state)
    return float(value)


@dataclass
class LocalChildFit:
    posterior: BayesianGaussianHMM
    statistics: HMMSufficientStatistics
    evidence_lower_bound: float
    initial_data_weight: float
    transition_data_weight: np.ndarray
    emission_data_weight: np.ndarray


def fit_local_child(
    sequences: Sequence[np.ndarray],
    prior: BayesianGaussianHMM,
    n_iter: int = 2,
    min_covar: float = 1e-6,
) -> LocalChildFit:
    """Coordinate update for one candidate child HMM and its local ELBO."""

    posterior = prior.copy()
    statistics = collect_statistics(sequences, posterior)
    for _ in range(max(1, n_iter)):
        posterior = conjugate_update(prior, statistics, min_covar)
        statistics = collect_statistics(sequences, posterior)
    evidence = statistics.weighted_log_likelihood - kl_divergence(posterior, prior)
    initial_prior_mass = float(prior.initial_alpha.sum())
    transition_prior_mass = prior.transition_alpha.sum(axis=1)
    emission_prior_mass = prior.beta
    return LocalChildFit(
        posterior,
        statistics,
        float(evidence),
        float(
            statistics.effective_sequences
            / (initial_prior_mass + statistics.effective_sequences)
        ),
        statistics.transitions.sum(axis=1)
        / (transition_prior_mass + statistics.transitions.sum(axis=1)),
        statistics.occupancy
        / (emission_prior_mass + statistics.occupancy),
    )


def parent_update(
    sequences: Sequence[np.ndarray],
    weights: Sequence[float],
    prior: BayesianGaussianHMM,
    current: BayesianGaussianHMM,
    n_iter: int = 1,
    min_covar: float = 1e-6,
) -> BayesianGaussianHMM:
    """Update a source-cluster parent from responsibility-weighted sequences."""

    posterior = current.copy()
    for _ in range(max(1, n_iter)):
        statistics = collect_statistics(sequences, posterior, weights)
        posterior = conjugate_update(prior, statistics, min_covar)
    return posterior
