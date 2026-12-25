"""Two-stage EMHMM with co-clustering baseline.

The published EMHMM co-clustering procedure first estimates one HMM for
every observed subject--source cell and then clusters the fixed individual
HMM distributions with a common subject allocation across sources.  This
module implements that published two-stage structure with the Gaussian-HMM
engine used by the rest of this package.

The HEM expectation is approximated reproducibly by short virtual sequences
drawn from each fitted individual HMM.  Representative source HMMs are fitted
to those virtual samples while the subject responsibilities are shared across
all observed sources.  Individual HMMs are never updated during co-clustering.

Reference
---------
Hsiao, J. H., Lan, H., Zheng, Y., and Chan, A. B. (2021). Eye movement
analysis with hidden Markov models (EMHMM) with co-clustering. Behavior
Research Methods 53, 2473--2486. https://doi.org/10.3758/s13428-021-01541-5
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
class EMHMMCoClusteringConfig:
    """Configuration for the two-stage EMHMM co-clustering adaptation."""

    n_clusters: int
    n_states: int
    max_iter: int = 100
    min_iter: int = 5
    tolerance: float = 1e-4
    individual_hmm_iterations: int = 10
    representative_initial_iterations: int = 5
    hmm_iterations_per_step: int = 1
    virtual_sequences_per_cell: int = 3
    virtual_sequence_length: int = 25
    cluster_concentration: float = 1.0
    min_covar: float = 1e-4
    random_state: int = 0
    verbose: bool = False

    def validate(self) -> None:
        if self.n_clusters < 2 or self.n_states < 1:
            raise ValueError("EMHMM co-clustering requires K>=2 and H>=1")
        if self.max_iter < 1 or self.min_iter < 1 or self.min_iter > self.max_iter:
            raise ValueError("iteration limits are invalid")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.individual_hmm_iterations < 1:
            raise ValueError("individual_hmm_iterations must be positive")
        if self.representative_initial_iterations < 1:
            raise ValueError("representative_initial_iterations must be positive")
        if self.hmm_iterations_per_step < 1:
            raise ValueError("hmm_iterations_per_step must be positive")
        if self.virtual_sequences_per_cell < 1 or self.virtual_sequence_length < 2:
            raise ValueError("virtual-sample controls are invalid")
        if self.cluster_concentration <= 0.0 or self.min_covar <= 0.0:
            raise ValueError("concentrations and covariance floors must be positive")

    @classmethod
    def from_aec_config(cls, config: AECSTHHMMConfig) -> "EMHMMCoClusteringConfig":
        """Copy shared fitting controls while preserving a genuine two-stage fit."""

        return cls(
            n_clusters=config.n_clusters,
            n_states=config.n_states,
            max_iter=config.max_iter,
            min_iter=config.min_iter,
            tolerance=config.tolerance,
            individual_hmm_iterations=max(10, config.initial_hmm_iterations),
            representative_initial_iterations=max(5, config.initial_hmm_iterations),
            hmm_iterations_per_step=config.hmm_iterations_per_step,
            cluster_concentration=config.cluster_concentration,
            min_covar=config.min_covar,
            random_state=config.random_state,
            verbose=config.verbose,
        )


@dataclass
class EMHMMCoClusteringResult:
    """Fitted individual HMMs, source prototypes, and shared allocations."""

    source_models: list[list[GaussianHMM]]
    individual_models: list[list[GaussianHMM | None]]
    global_responsibilities: np.ndarray
    source_responsibilities: np.ndarray
    cluster_prior: np.ndarray
    availability: np.ndarray
    objective_history: list[float]
    delta_history: list[float]
    converged: bool
    n_iter: int
    config: EMHMMCoClusteringConfig = field(repr=False)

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
            "objective": float(self.objective_history[-1]),
        }


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, dtype=float) - float(np.max(values))
    probability = np.exp(shifted)
    return probability / np.maximum(probability.sum(), _EPS)


def _sample_hmm(model: GaussianHMM, length: int, rng: np.random.Generator) -> np.ndarray:
    observations = np.empty((length, model.dimension), dtype=float)
    state = int(rng.choice(model.n_states, p=model.initial))
    for time in range(length):
        observations[time] = rng.multivariate_normal(
            model.means[state], model.covariances[state]
        )
        if time + 1 < length:
            state = int(rng.choice(model.n_states, p=model.transition[state]))
    return observations


def _fit_individual_hmms(
    data: list[list[list[np.ndarray]]],
    availability: np.ndarray,
    config: EMHMMCoClusteringConfig,
    rng: np.random.Generator,
) -> list[list[GaussianHMM | None]]:
    models: list[list[GaussianHMM | None]] = []
    for source in range(availability.shape[0]):
        source_models: list[GaussianHMM | None] = []
        for subject in range(availability.shape[1]):
            if not availability[source, subject]:
                source_models.append(None)
                continue
            source_models.append(
                fit_hmm(
                    data[source][subject],
                    config.n_states,
                    rng,
                    n_iter=config.individual_hmm_iterations,
                    min_covar=config.min_covar,
                )
            )
        models.append(source_models)
    return models


def _virtual_samples(
    individual_models: list[list[GaussianHMM | None]],
    availability: np.ndarray,
    config: EMHMMCoClusteringConfig,
    rng: np.random.Generator,
) -> list[list[list[np.ndarray]]]:
    samples: list[list[list[np.ndarray]]] = []
    for source in range(availability.shape[0]):
        source_samples: list[list[np.ndarray]] = []
        for subject in range(availability.shape[1]):
            model = individual_models[source][subject]
            if model is None:
                source_samples.append([])
                continue
            source_samples.append(
                [
                    _sample_hmm(model, config.virtual_sequence_length, rng)
                    for _ in range(config.virtual_sequences_per_cell)
                ]
            )
        samples.append(source_samples)
    return samples


def _initial_representatives(
    samples: list[list[list[np.ndarray]]],
    availability: np.ndarray,
    responsibilities: np.ndarray,
    config: EMHMMCoClusteringConfig,
    rng: np.random.Generator,
) -> list[list[GaussianHMM]]:
    hard = np.argmax(responsibilities, axis=1)
    pooled = [sequence for source in samples for cell in source for sequence in cell]
    representatives: list[list[GaussianHMM]] = []
    for source, source_samples in enumerate(samples):
        source_pool = [sequence for cell in source_samples for sequence in cell]
        fallback = source_pool or pooled
        cluster_models: list[GaussianHMM] = []
        for cluster in range(config.n_clusters):
            cluster_sequences = [
                sequence
                for subject, cell in enumerate(source_samples)
                if availability[source, subject] and hard[subject] == cluster
                for sequence in cell
            ]
            cluster_models.append(
                fit_hmm(
                    cluster_sequences or fallback,
                    config.n_states,
                    rng,
                    n_iter=config.representative_initial_iterations,
                    min_covar=config.min_covar,
                )
            )
        representatives.append(cluster_models)
    return representatives


def _expected_log_likelihood(
    samples: list[list[list[np.ndarray]]],
    representatives: list[list[GaussianHMM]],
    availability: np.ndarray,
) -> np.ndarray:
    n_sources, n_subjects = availability.shape
    n_clusters = len(representatives[0])
    evidence = np.zeros((n_sources, n_subjects, n_clusters), dtype=float)
    for source, subject in zip(*np.where(availability)):
        cell_samples = samples[source][subject]
        for cluster, model in enumerate(representatives[source]):
            # Equal virtual length/count makes this a comparable Monte-Carlo
            # HEM expectation for every observed cell and source.
            evidence[source, subject, cluster] = float(
                np.mean(
                    [
                        forward_backward(sequence, model).log_likelihood
                        for sequence in cell_samples
                    ]
                )
            )
    return evidence


def _update_representatives(
    samples: list[list[list[np.ndarray]]],
    representatives: list[list[GaussianHMM]],
    responsibilities: np.ndarray,
    config: EMHMMCoClusteringConfig,
) -> list[list[GaussianHMM]]:
    updated: list[list[GaussianHMM]] = []
    for source, cluster_models in enumerate(representatives):
        sequences = [sequence for cell in samples[source] for sequence in cell]
        source_models: list[GaussianHMM] = []
        for cluster, model in enumerate(cluster_models):
            weights = [
                float(responsibilities[subject, cluster])
                for subject, cell in enumerate(samples[source])
                for _ in cell
            ]
            candidate = model
            if sequences and float(np.sum(weights)) > _EPS:
                for _ in range(config.hmm_iterations_per_step):
                    candidate, _ = update_hmm(
                        sequences,
                        candidate,
                        weights=weights,
                        min_covar=config.min_covar,
                    )
            source_models.append(candidate)
        updated.append(source_models)
    return updated


def fit_emhmm_coclustering(
    data: Sequence[Sequence[CellData]],
    config: EMHMMCoClusteringConfig | AECSTHHMMConfig,
) -> EMHMMCoClusteringResult:
    """Fit the published two-stage, complete-consensus co-clustering baseline.

    Missing cells are omitted.  Every observed source for a subject contributes
    to one shared responsibility vector, so the fitted local labels satisfy
    ``Z_is = G_i`` exactly, as in EMHMM with co-clustering.
    """

    if isinstance(config, AECSTHHMMConfig):
        config = EMHMMCoClusteringConfig.from_aec_config(config)
    config.validate()
    normalized, availability, _ = _normalize_data(data)
    rng = np.random.default_rng(config.random_state)

    responsibilities = _initialize_allocations(
        _subject_features(normalized), config.n_clusters, rng
    )
    individual_models = _fit_individual_hmms(
        normalized, availability, config, rng
    )
    samples = _virtual_samples(individual_models, availability, config, rng)
    representatives = _initial_representatives(
        samples, availability, responsibilities, config, rng
    )

    objective_history: list[float] = []
    delta_history: list[float] = []
    converged = False
    for iteration in range(1, config.max_iter + 1):
        if iteration > 1:
            representatives = _update_representatives(
                samples, representatives, responsibilities, config
            )
        evidence = _expected_log_likelihood(
            samples, representatives, availability
        )
        old = responsibilities.copy()
        concentration = (
            config.cluster_concentration + responsibilities.sum(axis=0)
        )
        log_prior = np.log(concentration / concentration.sum())
        for subject in range(availability.shape[1]):
            observed = np.flatnonzero(availability[:, subject])
            responsibilities[subject] = _softmax(
                log_prior + evidence[observed, subject].sum(axis=0)
            )
        cluster_prior = (
            config.cluster_concentration + responsibilities.sum(axis=0)
        )
        cluster_prior /= cluster_prior.sum()
        objective = float(
            np.sum(responsibilities * np.log(np.maximum(cluster_prior, _EPS))[None, :])
            + sum(
                np.dot(
                    responsibilities[subject],
                    evidence[np.flatnonzero(availability[:, subject]), subject].sum(axis=0),
                )
                for subject in range(availability.shape[1])
            )
            - np.sum(responsibilities * np.log(np.maximum(responsibilities, _EPS)))
        )
        objective_history.append(objective)
        delta = float(np.max(np.abs(responsibilities - old)))
        delta_history.append(delta)
        if config.verbose:
            print(
                f"EMHMM co-clustering iter={iteration:03d} "
                f"objective={objective:.6f} delta={delta:.3e}"
            )
        if iteration >= config.min_iter and delta < config.tolerance:
            converged = True
            break

    source_responsibilities = np.repeat(
        responsibilities[None, :, :], availability.shape[0], axis=0
    )
    source_responsibilities[~availability] = 0.0
    return EMHMMCoClusteringResult(
        source_models=representatives,
        individual_models=individual_models,
        global_responsibilities=responsibilities,
        source_responsibilities=source_responsibilities,
        cluster_prior=cluster_prior,
        availability=availability,
        objective_history=objective_history,
        delta_history=delta_history,
        converged=converged,
        n_iter=iteration,
        config=config,
    )
