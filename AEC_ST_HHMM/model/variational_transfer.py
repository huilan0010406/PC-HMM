"""Logistic-normal variational coupling for partial-consensus allocations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .variational_hmm import _digamma


_EPS = 1e-12
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(12)
_GH_WEIGHTS = _GH_WEIGHTS / np.sqrt(np.pi)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    output = np.empty_like(value)
    positive = value >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


@dataclass
class LogisticNormalState:
    """Mean-field Gaussian posterior for ``eta_is = mu + a_s + b_i``."""

    intercept_mean: float
    intercept_variance: float
    source_mean: np.ndarray
    source_variance: np.ndarray
    subject_mean: np.ndarray
    subject_variance: np.ndarray

    def copy(self) -> "LogisticNormalState":
        return LogisticNormalState(
            float(self.intercept_mean),
            float(self.intercept_variance),
            self.source_mean.copy(),
            self.source_variance.copy(),
            self.subject_mean.copy(),
            self.subject_variance.copy(),
        )

    def eta_moments(self) -> tuple[np.ndarray, np.ndarray]:
        mean = (
            self.intercept_mean
            + self.source_mean[:, None]
            + self.subject_mean[None, :]
        )
        variance = (
            self.intercept_variance
            + self.source_variance[:, None]
            + self.subject_variance[None, :]
        )
        return mean, variance

    def lambda_moments(
        self, availability: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mean, variance = self.eta_moments()
        nodes = mean[..., None] + np.sqrt(2.0 * variance[..., None]) * _GH_NODES
        values = _sigmoid(nodes)
        first = np.sum(values * _GH_WEIGHTS, axis=-1)
        second = np.sum(values * values * _GH_WEIGHTS, axis=-1)
        first = np.where(availability, first, np.nan)
        return first, np.where(availability, np.maximum(second - first * first, 0.0), np.nan)


def initialize_logistic_normal(
    n_sources: int,
    n_subjects: int,
    initial_transfer: float,
    intercept_precision: float,
    source_precision: float,
    subject_precision: float,
) -> LogisticNormalState:
    clipped = np.clip(initial_transfer, 1e-6, 1.0 - 1e-6)
    return LogisticNormalState(
        intercept_mean=float(np.log(clipped / (1.0 - clipped))),
        intercept_variance=1.0 / max(intercept_precision, 1e-3),
        source_mean=np.zeros(n_sources),
        source_variance=np.full(n_sources, 1.0 / max(source_precision, 1e-3)),
        subject_mean=np.zeros(n_subjects),
        subject_variance=np.full(n_subjects, 1.0 / max(subject_precision, 1e-3)),
    )


def expected_log_allocation(
    state: LogisticNormalState | None,
    source_alpha: np.ndarray,
    availability: np.ndarray,
    fixed_transfer: float | None = None,
    clip: float = 1e-9,
) -> np.ndarray:
    """Return ``E log p(Z_is=k | G_i=g, eta_is, pi_s)``.

    The diagonal mixture term has no conjugate expectation.  We integrate the
    logistic-normal variable by Gauss-Hermite quadrature and plug in the
    Dirichlet posterior mean for that one term.  Off-diagonal background terms
    use the exact Dirichlet expected log probability.
    """

    n_sources, n_subjects = availability.shape
    n_clusters = source_alpha.shape[1]
    output = np.zeros((n_sources, n_subjects, n_clusters, n_clusters))
    pi_mean = source_alpha / source_alpha.sum(axis=1, keepdims=True)
    expected_log_pi = _digamma(source_alpha) - _digamma(source_alpha.sum(axis=1))[:, None]
    if fixed_transfer is not None and fixed_transfer <= 0.0:
        for source, subject in zip(*np.where(availability)):
            output[source, subject] = np.repeat(
                expected_log_pi[source][None, :], n_clusters, axis=0
            )
        return output
    if fixed_transfer is not None and fixed_transfer >= 1.0:
        output.fill(-np.inf)
        for source, subject in zip(*np.where(availability)):
            np.fill_diagonal(output[source, subject], 0.0)
        return output
    if fixed_transfer is None:
        if state is None:
            raise ValueError("adaptive transfer requires a variational state")
        eta_mean, eta_variance = state.eta_moments()
    else:
        eta_mean = np.zeros((n_sources, n_subjects))
        eta_variance = np.zeros_like(eta_mean)

    for source, subject in zip(*np.where(availability)):
        if fixed_transfer is None:
            eta = eta_mean[source, subject] + np.sqrt(
                2.0 * eta_variance[source, subject]
            ) * _GH_NODES
            lambdas = np.clip(_sigmoid(eta), clip, 1.0 - clip)
            expected_log_background = float(
                np.sum(_GH_WEIGHTS * np.log1p(-lambdas))
            )
        else:
            lambdas = np.array([np.clip(fixed_transfer, clip, 1.0 - clip)])
            expected_log_background = float(np.log1p(-lambdas[0]))
        for global_cluster in range(n_clusters):
            output[source, subject, global_cluster] = (
                expected_log_background + expected_log_pi[source]
            )
            mixture = lambdas + (1.0 - lambdas) * pi_mean[source, global_cluster]
            if fixed_transfer is None:
                diagonal = float(np.sum(_GH_WEIGHTS * np.log(np.maximum(mixture, clip))))
            else:
                diagonal = float(np.log(max(float(mixture[0]), clip)))
            output[source, subject, global_cluster, global_cluster] = diagonal
    return output


def _expected_cell_terms(
    mean: float,
    variance: float,
    joint: np.ndarray,
    pi: np.ndarray,
) -> tuple[float, float, float]:
    eta = mean + np.sqrt(2.0 * variance) * _GH_NODES
    lambdas = np.clip(_sigmoid(eta), 1e-9, 1.0 - 1e-9)
    values = np.zeros_like(lambdas)
    gradients = np.zeros_like(lambdas)
    curvatures = np.zeros_like(lambdas)
    n_clusters = joint.shape[0]
    for global_cluster in range(n_clusters):
        for source_cluster in range(n_clusters):
            responsibility = joint[global_cluster, source_cluster]
            if responsibility <= _EPS:
                continue
            same = global_cluster == source_cluster
            allocation = (
                lambdas + (1.0 - lambdas) * pi[source_cluster]
                if same
                else (1.0 - lambdas) * pi[source_cluster]
            )
            values += responsibility * np.log(np.maximum(allocation, _EPS))
            if same:
                copied_probability = lambdas / np.maximum(allocation, _EPS)
                gradients += responsibility * (copied_probability - lambdas)
                curvatures += responsibility * (
                    copied_probability * (1.0 - copied_probability)
                    - lambdas * (1.0 - lambdas)
                )
            else:
                gradients -= responsibility * lambdas
                curvatures -= responsibility * lambdas * (1.0 - lambdas)
    return (
        float(np.sum(_GH_WEIGHTS * values)),
        float(np.sum(_GH_WEIGHTS * gradients)),
        float(np.sum(_GH_WEIGHTS * curvatures)),
    )


def gaussian_kl(
    state: LogisticNormalState,
    intercept_mean: float,
    intercept_precision: float,
    source_precision: float,
    subject_precision: float,
) -> float:
    def one(mean: np.ndarray, variance: np.ndarray, prior_mean: float, precision: float) -> float:
        precision = max(float(precision), 1e-9)
        return float(
            0.5
            * np.sum(
                precision * (variance + (mean - prior_mean) ** 2)
                - 1.0
                - np.log(np.maximum(precision * variance, _EPS))
            )
        )

    return (
        one(
            np.array([state.intercept_mean]),
            np.array([state.intercept_variance]),
            intercept_mean,
            intercept_precision,
        )
        + one(state.source_mean, state.source_variance, 0.0, source_precision)
        + one(state.subject_mean, state.subject_variance, 0.0, subject_precision)
    )


def transfer_elbo(
    state: LogisticNormalState,
    joint: np.ndarray,
    source_alpha: np.ndarray,
    availability: np.ndarray,
    prior_intercept_mean: float,
    prior_intercept_precision: float,
    source_precision: float,
    subject_precision: float,
) -> float:
    eta_mean, eta_variance = state.eta_moments()
    pi = source_alpha / source_alpha.sum(axis=1, keepdims=True)
    value = 0.0
    for source, subject in zip(*np.where(availability)):
        value += _expected_cell_terms(
            eta_mean[source, subject],
            eta_variance[source, subject],
            joint[source, subject],
            pi[source],
        )[0]
    return float(
        value
        - gaussian_kl(
            state,
            prior_intercept_mean,
            prior_intercept_precision,
            source_precision,
            subject_precision,
        )
    )


def update_logistic_normal(
    state: LogisticNormalState,
    joint: np.ndarray,
    source_alpha: np.ndarray,
    availability: np.ndarray,
    prior_intercept_mean: float,
    prior_intercept_precision: float,
    source_precision: float,
    subject_precision: float,
    learning_rate: float = 0.5,
    max_step: float = 0.75,
) -> LogisticNormalState:
    """One damped nonconjugate variational update with ELBO line search."""

    eta_mean, eta_variance = state.eta_moments()
    pi = source_alpha / source_alpha.sum(axis=1, keepdims=True)
    gradient = np.zeros_like(eta_mean)
    curvature = np.zeros_like(eta_mean)
    for source, subject in zip(*np.where(availability)):
        _, gradient[source, subject], curvature[source, subject] = _expected_cell_terms(
            eta_mean[source, subject],
            eta_variance[source, subject],
            joint[source, subject],
            pi[source],
        )
    information = np.maximum(-curvature, 1e-4)

    intercept_precision = max(prior_intercept_precision, 1e-9)
    source_precision = max(source_precision, 1e-9)
    subject_precision = max(subject_precision, 1e-9)
    mu_gradient = gradient[availability].sum() - intercept_precision * (
        state.intercept_mean - prior_intercept_mean
    )
    mu_information = information[availability].sum() + intercept_precision
    source_gradient = np.sum(np.where(availability, gradient, 0.0), axis=1) - (
        source_precision * state.source_mean
    )
    source_information = np.sum(np.where(availability, information, 0.0), axis=1) + source_precision
    subject_gradient = np.sum(np.where(availability, gradient, 0.0), axis=0) - (
        subject_precision * state.subject_mean
    )
    subject_information = np.sum(np.where(availability, information, 0.0), axis=0) + subject_precision

    proposal = state.copy()
    proposal.intercept_mean += float(
        np.clip(learning_rate * mu_gradient / mu_information, -max_step, max_step)
    )
    proposal.source_mean += np.clip(
        learning_rate * source_gradient / source_information, -max_step, max_step
    )
    proposal.subject_mean += np.clip(
        learning_rate * subject_gradient / subject_information, -max_step, max_step
    )

    # Bonnet's identity: d E[f(eta)] / d Var(eta) = .5 E[f''(eta)].
    cell_variance_gradient = 0.5 * curvature
    mu_v_gradient = cell_variance_gradient[availability].sum() + 0.5 * (
        1.0 / state.intercept_variance - intercept_precision
    )
    source_v_gradient = np.sum(
        np.where(availability, cell_variance_gradient, 0.0), axis=1
    ) + 0.5 * (1.0 / state.source_variance - source_precision)
    subject_v_gradient = np.sum(
        np.where(availability, cell_variance_gradient, 0.0), axis=0
    ) + 0.5 * (1.0 / state.subject_variance - subject_precision)
    proposal.intercept_variance *= float(
        np.exp(np.clip(0.1 * learning_rate * state.intercept_variance * mu_v_gradient, -0.5, 0.5))
    )
    proposal.source_variance *= np.exp(
        np.clip(0.1 * learning_rate * state.source_variance * source_v_gradient, -0.5, 0.5)
    )
    proposal.subject_variance *= np.exp(
        np.clip(0.1 * learning_rate * state.subject_variance * subject_v_gradient, -0.5, 0.5)
    )
    proposal.intercept_variance = float(np.clip(proposal.intercept_variance, 1e-4, 25.0))
    proposal.source_variance = np.clip(proposal.source_variance, 1e-4, 25.0)
    proposal.subject_variance = np.clip(proposal.subject_variance, 1e-4, 25.0)

    # Enforce the sum-to-zero constraints while preserving every eta mean.
    source_shift = float(np.mean(proposal.source_mean))
    subject_shift = float(np.mean(proposal.subject_mean))
    proposal.source_mean -= source_shift
    proposal.subject_mean -= subject_shift
    proposal.intercept_mean += source_shift + subject_shift

    base = transfer_elbo(
        state,
        joint,
        source_alpha,
        availability,
        prior_intercept_mean,
        prior_intercept_precision,
        source_precision,
        subject_precision,
    )
    for fraction in (1.0, 0.5, 0.25, 0.125):
        candidate = state.copy()
        candidate.intercept_mean += fraction * (proposal.intercept_mean - state.intercept_mean)
        candidate.intercept_variance += fraction * (
            proposal.intercept_variance - state.intercept_variance
        )
        candidate.source_mean += fraction * (proposal.source_mean - state.source_mean)
        candidate.source_variance += fraction * (
            proposal.source_variance - state.source_variance
        )
        candidate.subject_mean += fraction * (proposal.subject_mean - state.subject_mean)
        candidate.subject_variance += fraction * (
            proposal.subject_variance - state.subject_variance
        )
        candidate_value = transfer_elbo(
            candidate,
            joint,
            source_alpha,
            availability,
            prior_intercept_mean,
            prior_intercept_precision,
            source_precision,
            subject_precision,
        )
        if candidate_value >= base - 1e-9:
            return candidate
    return state.copy()


def update_source_dirichlet(
    joint: np.ndarray,
    lambda_mean: np.ndarray,
    source_alpha_prior: float,
    availability: np.ndarray,
    current_alpha: np.ndarray,
    transfer_state: LogisticNormalState | None = None,
) -> np.ndarray:
    """Update background weights using posterior-averaged non-copy mass.

    On a diagonal ``G=Z`` cell the background responsibility is nonlinear in
    lambda.  Using it at ``E(lambda)`` discards the uncertainty represented by
    the logistic-normal posterior.  When that posterior is available, average
    the responsibility with the same Gauss--Hermite rule used elsewhere in
    the transfer block.  Fixed-boundary calls retain the exact plug-in limit.
    """

    n_sources, _, n_clusters, _ = joint.shape
    pi = current_alpha / current_alpha.sum(axis=1, keepdims=True)
    if transfer_state is not None:
        eta_mean, eta_variance = transfer_state.eta_moments()
    counts = np.zeros((n_sources, n_clusters))
    for source, subject in zip(*np.where(availability)):
        raw_lambda = float(lambda_mean[source, subject])
        if raw_lambda <= 0.0:
            lam = 0.0
        elif raw_lambda >= 1.0:
            lam = 1.0
        else:
            lam = float(np.clip(raw_lambda, 1e-9, 1.0 - 1e-9))
        if transfer_state is not None:
            eta = eta_mean[source, subject] + np.sqrt(
                2.0 * eta_variance[source, subject]
            ) * _GH_NODES
            lambda_nodes = np.clip(_sigmoid(eta), 1e-9, 1.0 - 1e-9)
        for global_cluster in range(n_clusters):
            for source_cluster in range(n_clusters):
                probability = joint[source, subject, global_cluster, source_cluster]
                if global_cluster == source_cluster:
                    if transfer_state is None:
                        denominator = lam + (1.0 - lam) * pi[source, source_cluster]
                        background = (
                            (1.0 - lam)
                            * pi[source, source_cluster]
                            / max(denominator, _EPS)
                        )
                    else:
                        denominator = lambda_nodes + (
                            1.0 - lambda_nodes
                        ) * pi[source, source_cluster]
                        background = float(
                            np.sum(
                                _GH_WEIGHTS
                                * (1.0 - lambda_nodes)
                                * pi[source, source_cluster]
                                / np.maximum(denominator, _EPS)
                            )
                        )
                else:
                    background = 1.0
                counts[source, source_cluster] += probability * background
    return source_alpha_prior + counts
