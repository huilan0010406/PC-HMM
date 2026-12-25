"""Bayesian consensus clustering with Gaussian-HMM source likelihoods.

This module preserves the consensus/local allocation model of Lock and
Dunson (2013).  The only data-model adaptation is to replace their generic
source density ``f_s`` by a Gaussian-HMM sequence likelihood.  Inference uses
a deterministic mean-field/weighted-EM implementation so that the comparator
shares the same HMM numerical engine and stopping budget as AEC-ST-HHMM.

Reference
---------
Lock, E. F. and Dunson, D. B. (2013). Bayesian consensus clustering.
Bioinformatics 29(20), 2610--2616. https://doi.org/10.1093/bioinformatics/btt425
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..model.forward_backward import forward_backward
from ..model.hmm_update import GaussianHMM, fit_hmm, update_hmm
from ..model.inference import (
    AECSTHHMMConfig,
    CellData,
    _initialize_allocations,
    _normalize_data,
    _subject_features,
)


_EPS = 1e-12


@dataclass
class BCCConfig:
    """Configuration for the HMM-likelihood adaptation of BCC."""

    n_clusters: int
    n_states: int
    max_iter: int = 100
    min_iter: int = 5
    tolerance: float = 1e-4
    initial_hmm_iterations: int = 5
    hmm_iterations_per_step: int = 1
    cluster_concentration: float = 1.0
    adherence_prior_a: float = 1.0
    adherence_prior_b: float = 1.0
    min_covar: float = 1e-4
    random_state: int = 0
    verbose: bool = False

    def validate(self) -> None:
        if self.n_clusters < 2:
            raise ValueError("BCC requires at least two clusters")
        if self.n_states < 1:
            raise ValueError("n_states must be positive")
        if self.max_iter < 1 or self.min_iter < 1 or self.min_iter > self.max_iter:
            raise ValueError("iteration limits are invalid")
        if self.tolerance <= 0.0 or self.initial_hmm_iterations < 0:
            raise ValueError("tolerance must be positive and initialization iterations nonnegative")
        if self.hmm_iterations_per_step < 1:
            raise ValueError("hmm_iterations_per_step must be positive")
        if self.cluster_concentration <= 0.0:
            raise ValueError("cluster_concentration must be positive")
        if self.adherence_prior_a <= 0.0 or self.adherence_prior_b <= 0.0:
            raise ValueError("adherence prior shapes must be positive")
        if self.min_covar <= 0.0:
            raise ValueError("min_covar must be positive")

    @classmethod
    def from_aec_config(cls, config: AECSTHHMMConfig) -> "BCCConfig":
        """Copy only shared numerical controls from an AEC configuration."""

        return cls(
            n_clusters=config.n_clusters,
            n_states=config.n_states,
            max_iter=config.max_iter,
            min_iter=config.min_iter,
            tolerance=config.tolerance,
            initial_hmm_iterations=config.initial_hmm_iterations,
            hmm_iterations_per_step=config.hmm_iterations_per_step,
            cluster_concentration=config.cluster_concentration,
            min_covar=config.min_covar,
            random_state=config.random_state,
            verbose=config.verbose,
        )


@dataclass
class BCCResult:
    """Posterior consensus/local allocations and source-specific HMMs."""

    source_models: list[list[GaussianHMM]]
    global_responsibilities: np.ndarray
    source_responsibilities: np.ndarray
    adherence: np.ndarray
    cluster_prior: np.ndarray
    availability: np.ndarray
    objective_history: list[float]
    delta_history: list[float]
    converged: bool
    n_iter: int
    config: BCCConfig = field(repr=False)

    @property
    def global_labels(self) -> np.ndarray:
        return np.argmax(self.global_responsibilities, axis=1)

    @property
    def source_labels(self) -> np.ndarray:
        labels = np.argmax(self.source_responsibilities, axis=2).astype(int)
        labels[~self.availability] = -1
        return labels

    def summary(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "n_iter": self.n_iter,
            "n_sources": int(self.availability.shape[0]),
            "n_subjects": int(self.availability.shape[1]),
            "n_clusters": self.config.n_clusters,
            "n_states": self.config.n_states,
            "mean_adherence": float(np.mean(self.adherence)),
            "objective": float(self.objective_history[-1]),
        }


def bcc_adherence_probabilities(n_clusters: int, adherence: float) -> np.ndarray:
    """Return ``P(L_is=k | C_i=c, alpha_s)`` for all ``c, k``.

    Rows index the consensus cluster and columns index the source-specific
    cluster.  This is Equation (1) of Lock and Dunson's BCC model.
    """

    if n_clusters < 2:
        raise ValueError("n_clusters must be at least two")
    lower = 1.0 / n_clusters
    if not lower <= adherence <= 1.0:
        raise ValueError("adherence must lie in [1/K, 1]")
    probabilities = np.full(
        (n_clusters, n_clusters),
        (1.0 - adherence) / (n_clusters - 1),
        dtype=float,
    )
    np.fill_diagonal(probabilities, adherence)
    return probabilities


def _truncated_beta_moments(
    shape_a: float,
    shape_b: float,
    lower: float,
    quadrature_points: int = 64,
) -> tuple[float, float, float]:
    """Numerically integrate E(alpha), E(log alpha), E(log(1-alpha))."""

    nodes, weights = np.polynomial.legendre.leggauss(quadrature_points)
    values = lower + 0.5 * (nodes + 1.0) * (1.0 - lower)
    scaled_weights = 0.5 * (1.0 - lower) * weights
    log_kernel = (
        (shape_a - 1.0) * np.log(values)
        + (shape_b - 1.0) * np.log1p(-values)
        + np.log(scaled_weights)
    )
    log_kernel -= np.max(log_kernel)
    normalized = np.exp(log_kernel)
    normalized /= normalized.sum()
    mean = float(np.dot(normalized, values))
    expected_log = float(np.dot(normalized, np.log(values)))
    expected_log_complement = float(np.dot(normalized, np.log1p(-values)))
    return mean, expected_log, expected_log_complement


def _log_adherence_matrix(
    n_clusters: int,
    expected_log: float,
    expected_log_complement: float,
) -> np.ndarray:
    matrix = np.full(
        (n_clusters, n_clusters),
        expected_log_complement - np.log(n_clusters - 1),
        dtype=float,
    )
    np.fill_diagonal(matrix, expected_log)
    return matrix


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, dtype=float) - np.max(values)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def _digamma(values: np.ndarray | float) -> np.ndarray:
    """Dependency-free digamma approximation for positive arguments."""

    x = np.asarray(values, dtype=float).copy()
    if np.any(x <= 0.0):
        raise ValueError("digamma arguments must be positive")
    result = np.zeros_like(x)
    while np.any(x < 8.0):
        mask = x < 8.0
        result[mask] -= 1.0 / x[mask]
        x[mask] += 1.0
    inverse = 1.0 / x
    inverse2 = inverse * inverse
    result += (
        np.log(x)
        - 0.5 * inverse
        - inverse2 / 12.0
        + inverse2 * inverse2 / 120.0
        - inverse2 * inverse2 * inverse2 / 252.0
    )
    return result


def _initialize_source_models(
    data: list[list[list[np.ndarray]]],
    responsibilities: np.ndarray,
    config: BCCConfig,
    rng: np.random.Generator,
) -> list[list[GaussianHMM]]:
    labels = np.argmax(responsibilities, axis=1)
    pooled_trials = [trial for source in data for subject in source for trial in subject]
    models: list[list[GaussianHMM]] = []
    for source_data in data:
        all_source_trials = [trial for subject in source_data for trial in subject]
        fallback = all_source_trials or pooled_trials
        source_models: list[GaussianHMM] = []
        for cluster in range(config.n_clusters):
            trials = [
                trial
                for subject, subject_trials in enumerate(source_data)
                if labels[subject] == cluster
                for trial in subject_trials
            ]
            source_models.append(
                fit_hmm(
                    trials or fallback,
                    config.n_states,
                    rng,
                    n_iter=config.initial_hmm_iterations,
                    min_covar=config.min_covar,
                )
            )
        models.append(source_models)
    return models


def _evaluate_source_models(
    data: list[list[list[np.ndarray]]],
    source_models: list[list[GaussianHMM]],
    availability: np.ndarray,
) -> np.ndarray:
    n_sources, n_subjects = availability.shape
    n_clusters = len(source_models[0])
    log_likelihood = np.full((n_sources, n_subjects, n_clusters), -np.inf)
    for source, subject in zip(*np.where(availability)):
        for cluster, model in enumerate(source_models[source]):
            log_likelihood[source, subject, cluster] = sum(
                forward_backward(trial, model).log_likelihood
                for trial in data[source][subject]
            )
    return log_likelihood


def _update_source_models(
    data: list[list[list[np.ndarray]]],
    source_models: list[list[GaussianHMM]],
    responsibilities: np.ndarray,
    config: BCCConfig,
) -> list[list[GaussianHMM]]:
    updated_sources: list[list[GaussianHMM]] = []
    for source, cluster_models in enumerate(source_models):
        sequences = [trial for subject in data[source] for trial in subject]
        if not sequences:
            updated_sources.append([model.copy() for model in cluster_models])
            continue
        updated_clusters: list[GaussianHMM] = []
        for cluster, model in enumerate(cluster_models):
            weights = [
                float(responsibilities[source, subject, cluster])
                for subject, subject_trials in enumerate(data[source])
                for _ in subject_trials
            ]
            updated = model
            if np.sum(weights) > _EPS:
                for _ in range(config.hmm_iterations_per_step):
                    updated, _ = update_hmm(
                        sequences,
                        updated,
                        weights=weights,
                        min_covar=config.min_covar,
                    )
            updated_clusters.append(updated)
        updated_sources.append(updated_clusters)
    return updated_sources


def _bcc_objective(
    local_log_likelihood: np.ndarray,
    consensus: np.ndarray,
    local: np.ndarray,
    expected_log_prior: np.ndarray,
    log_adherence: Sequence[np.ndarray],
    availability: np.ndarray,
) -> float:
    value = float(np.sum(consensus * expected_log_prior[None, :]))
    value -= float(np.sum(consensus * np.log(np.maximum(consensus, _EPS))))
    for source, subject in zip(*np.where(availability)):
        local_q = local[source, subject]
        value += float(np.dot(local_q, local_log_likelihood[source, subject]))
        value += float(
            np.sum(consensus[subject, :, None] * local_q[None, :] * log_adherence[source])
        )
        value -= float(np.sum(local_q * np.log(np.maximum(local_q, _EPS))))
    return value


def fit_bcc(
    data: Sequence[Sequence[CellData]],
    config: BCCConfig | AECSTHHMMConfig,
) -> BCCResult:
    """Fit the Lock--Dunson BCC allocation model with HMM likelihoods.

    ``data[source][subject]`` follows the same interface as AEC-ST-HHMM.
    Missing cells are omitted from the BCC likelihood and coupling terms.
    Passing an AEC configuration is supported for fair shared-budget runs;
    transfer-specific AEC settings are deliberately ignored.
    """

    if isinstance(config, AECSTHHMMConfig):
        config = BCCConfig.from_aec_config(config)
    config.validate()
    normalized_data, availability, _ = _normalize_data(data)
    n_sources, n_subjects = availability.shape
    rng = np.random.default_rng(config.random_state)

    consensus = _initialize_allocations(
        _subject_features(normalized_data), config.n_clusters, rng
    )
    local = np.repeat(consensus[None, :, :], n_sources, axis=0)
    local[~availability] = 0.0
    source_models = _initialize_source_models(normalized_data, consensus, config, rng)

    concentration = np.full(config.n_clusters, config.cluster_concentration)
    posterior_concentration = concentration + consensus.sum(axis=0)
    cluster_prior = posterior_concentration / posterior_concentration.sum()
    lower = 1.0 / config.n_clusters
    adherence = np.empty(n_sources)
    expected_logs = np.empty(n_sources)
    expected_log_complements = np.empty(n_sources)
    for source in range(n_sources):
        adherence[source], expected_logs[source], expected_log_complements[source] = (
            _truncated_beta_moments(
                config.adherence_prior_a,
                config.adherence_prior_b,
                lower,
            )
        )

    objective_history: list[float] = []
    delta_history: list[float] = []
    converged = False
    for iteration in range(1, config.max_iter + 1):
        if iteration > 1:
            source_models = _update_source_models(
                normalized_data, source_models, local, config
            )
        local_log_likelihood = _evaluate_source_models(
            normalized_data, source_models, availability
        )
        old_consensus = consensus.copy()
        old_local = local.copy()
        old_adherence = adherence.copy()

        log_adherence = [
            _log_adherence_matrix(
                config.n_clusters,
                expected_logs[source],
                expected_log_complements[source],
            )
            for source in range(n_sources)
        ]
        for source, subject in zip(*np.where(availability)):
            coupling = consensus[subject] @ log_adherence[source]
            local[source, subject] = _softmax(
                local_log_likelihood[source, subject] + coupling
            )

        expected_log_prior = _digamma(posterior_concentration) - _digamma(
            float(posterior_concentration.sum())
        )
        for subject in range(n_subjects):
            log_probability = expected_log_prior.copy()
            for source in np.flatnonzero(availability[:, subject]):
                log_probability += log_adherence[source] @ local[source, subject]
            consensus[subject] = _softmax(log_probability)

        posterior_concentration = concentration + consensus.sum(axis=0)
        cluster_prior = posterior_concentration / posterior_concentration.sum()
        expected_log_prior = _digamma(posterior_concentration) - _digamma(
            float(posterior_concentration.sum())
        )

        for source in range(n_sources):
            observed = availability[source]
            expected_matches = float(
                np.sum(consensus[observed] * local[source, observed])
            )
            observed_count = int(np.sum(observed))
            shape_a = config.adherence_prior_a + expected_matches
            shape_b = config.adherence_prior_b + observed_count - expected_matches
            adherence[source], expected_logs[source], expected_log_complements[source] = (
                _truncated_beta_moments(shape_a, shape_b, lower)
            )

        log_adherence = [
            _log_adherence_matrix(
                config.n_clusters,
                expected_logs[source],
                expected_log_complements[source],
            )
            for source in range(n_sources)
        ]
        objective = _bcc_objective(
            local_log_likelihood,
            consensus,
            local,
            expected_log_prior,
            log_adherence,
            availability,
        )
        objective_history.append(objective)
        delta = max(
            float(np.max(np.abs(consensus - old_consensus))),
            float(np.max(np.abs(local - old_local))),
            float(np.max(np.abs(adherence - old_adherence))),
        )
        delta_history.append(delta)
        if config.verbose:
            print(
                f"BCC-HMM iter={iteration:03d} objective={objective:.6f} "
                f"delta={delta:.3e} mean_alpha={np.mean(adherence):.3f}"
            )
        if iteration >= config.min_iter and delta < config.tolerance:
            converged = True
            break

    return BCCResult(
        source_models=source_models,
        global_responsibilities=consensus,
        source_responsibilities=local,
        adherence=adherence,
        cluster_prior=cluster_prior,
        availability=availability,
        objective_history=objective_history,
        delta_history=delta_history,
        converged=converged,
        n_iter=iteration,
        config=config,
    )
