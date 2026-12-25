"""Source allocation and cross-source global-cluster updates."""

from __future__ import annotations

import numpy as np

from .forward_backward import logsumexp
from .transfer_update import TransferTerms


_EPS = 1e-12


def normalize_probabilities(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=float), _EPS)
    return values / values.sum(axis=axis, keepdims=True)


def update_source_allocations(
    global_allocations: np.ndarray,
    local_allocations: np.ndarray,
    transfer_weights: np.ndarray,
    availability: np.ndarray | None = None,
) -> np.ndarray:
    """Apply ``q(Z_is)=lambda_is q(G_i)+(1-lambda_is) pi_is`` exactly."""

    global_allocations = normalize_probabilities(global_allocations)
    local_allocations = normalize_probabilities(local_allocations)
    transfer_weights = np.asarray(transfer_weights, dtype=float)
    if local_allocations.ndim != 3:
        raise ValueError("local_allocations must have shape (sources, subjects, clusters)")
    sources, subjects, _ = local_allocations.shape
    if global_allocations.shape != local_allocations.shape[1:]:
        raise ValueError("global and local allocation shapes are incompatible")
    if transfer_weights.shape != (sources, subjects):
        raise ValueError("transfer_weights must have shape (sources, subjects)")
    if np.any((transfer_weights < 0.0) | (transfer_weights > 1.0)):
        raise ValueError("transfer weights must lie in [0, 1]")
    blended = (
        transfer_weights[:, :, None] * global_allocations[None, :, :]
        + (1.0 - transfer_weights[:, :, None]) * local_allocations
    )
    blended = normalize_probabilities(blended)
    if availability is not None:
        availability = np.asarray(availability, dtype=bool)
        if availability.shape != (sources, subjects):
            raise ValueError("availability must have shape (sources, subjects)")
        blended[~availability] = 0.0
    return blended


def update_global_clusters(
    source_allocations: np.ndarray,
    transfer_weights: np.ndarray,
    availability: np.ndarray,
    cluster_prior: np.ndarray | None = None,
) -> np.ndarray:
    """Pool source responsibilities into the global assignment posterior.

    Transfer weights control whether a source is trusted as global evidence.
    This pooling contains no observation-count or sequence-length parameter.
    """

    source_allocations = np.asarray(source_allocations, dtype=float)
    transfer_weights = np.asarray(transfer_weights, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    if source_allocations.ndim != 3:
        raise ValueError("source_allocations must have shape (sources, subjects, clusters)")
    sources, subjects, clusters = source_allocations.shape
    if transfer_weights.shape != (sources, subjects) or availability.shape != (sources, subjects):
        raise ValueError("weight and availability shapes must match source allocations")
    if cluster_prior is None:
        prior = np.full(clusters, 1.0 / clusters)
    else:
        prior = normalize_probabilities(np.asarray(cluster_prior, dtype=float))
        if prior.shape != (clusters,):
            raise ValueError("cluster_prior must contain one probability per cluster")

    output = np.empty((subjects, clusters), dtype=float)
    for subject in range(subjects):
        log_posterior = np.log(np.maximum(prior, _EPS))
        used_weight = 0.0
        for source in range(sources):
            if not availability[source, subject]:
                continue
            weight = transfer_weights[source, subject]
            if weight <= _EPS:
                continue
            log_posterior += weight * np.log(
                np.maximum(source_allocations[source, subject], _EPS)
            )
            used_weight += weight
        if used_weight <= _EPS:
            output[subject] = prior
        else:
            log_posterior -= np.max(log_posterior)
            output[subject] = normalize_probabilities(np.exp(log_posterior))
    return output


def update_cluster_prior(global_allocations: np.ndarray, concentration: float = 1.0) -> np.ndarray:
    """Dirichlet-smoothed global mixture weights, analogous to VBcoco P_eta."""

    if concentration <= 0.0:
        raise ValueError("concentration must be positive")
    counts = np.asarray(global_allocations, dtype=float).sum(axis=0)
    return normalize_probabilities(counts + concentration)


def update_source_priors(
    source_allocations: np.ndarray,
    availability: np.ndarray,
    concentration: float = 1.0,
) -> np.ndarray:
    """Dirichlet-smoothed source-specific background cluster frequencies."""

    if concentration <= 0.0:
        raise ValueError("concentration must be positive")
    allocations = np.asarray(source_allocations, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    if allocations.ndim != 3 or allocations.shape[:2] != availability.shape:
        raise ValueError("allocation and availability shapes are incompatible")
    counts = np.sum(allocations * availability[:, :, None], axis=1)
    return normalize_probabilities(counts + concentration, axis=1)


def update_source_priors_from_transfer(
    global_responsibilities: np.ndarray,
    source_responsibilities: np.ndarray,
    allocation_transfer_responsibility: np.ndarray,
    availability: np.ndarray,
    concentration: float = 1.0,
    joint_responsibilities: np.ndarray | None = None,
) -> np.ndarray:
    """M-step for ``pi_s`` using the continuous local-allocation responsibility."""

    if concentration <= 0.0:
        raise ValueError("concentration must be positive")
    q_global = np.asarray(global_responsibilities, dtype=float)
    q_source = np.asarray(source_responsibilities, dtype=float)
    allocation_transfer = np.asarray(allocation_transfer_responsibility, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = q_source.shape
    expected_shape = (sources, subjects, clusters, clusters)
    if q_global.shape != (subjects, clusters) or allocation_transfer.shape != expected_shape:
        raise ValueError("responsibility shapes are incompatible")
    if joint_responsibilities is None:
        joint_q = q_global[None, :, :, None] * q_source[:, :, None, :]
    else:
        joint_q = np.asarray(joint_responsibilities, dtype=float)
        if joint_q.shape != expected_shape:
            raise ValueError("joint_responsibilities shape is incompatible")
    counts = np.sum(
        joint_q * (1.0 - allocation_transfer) * availability[:, :, None, None],
        axis=(1, 2),
    )
    return normalize_probabilities(counts + concentration, axis=1)


def update_joint_allocations(
    global_responsibilities: np.ndarray,
    source_responsibilities: np.ndarray,
    cluster_prior: np.ndarray,
    terms: TransferTerms,
    availability: np.ndarray,
    *,
    inner_iterations: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Coordinate-ascent updates for the version-2 mean-field posterior."""

    q_global = normalize_probabilities(np.asarray(global_responsibilities, dtype=float))
    q_source = np.asarray(source_responsibilities, dtype=float).copy()
    availability = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = q_source.shape
    if q_global.shape != (subjects, clusters):
        raise ValueError("global and source responsibility shapes are incompatible")
    if availability.shape != (sources, subjects):
        raise ValueError("availability shape is incompatible")
    prior = normalize_probabilities(np.asarray(cluster_prior, dtype=float))
    log_factor = terms.log_allocation + terms.log_emission_mixture
    if log_factor.shape != (sources, subjects, clusters, clusters):
        raise ValueError("transfer term shape is incompatible")

    for _ in range(max(1, inner_iterations)):
        for source in range(sources):
            for subject in np.flatnonzero(availability[source]):
                log_values = np.sum(
                    q_global[subject, :, None] * log_factor[source, subject],
                    axis=0,
                )
                log_values -= np.max(log_values)
                q_source[source, subject] = normalize_probabilities(np.exp(log_values))
        for subject in range(subjects):
            log_values = np.log(np.maximum(prior, _EPS))
            for source in np.flatnonzero(availability[:, subject]):
                log_values += np.sum(
                    q_source[source, subject, None, :]
                    * log_factor[source, subject],
                    axis=1,
                )
            log_values -= np.max(log_values)
            q_global[subject] = normalize_probabilities(np.exp(log_values))
    q_source[~availability] = 0.0
    return q_global, q_source


def update_exact_allocations(
    local_ll: np.ndarray,
    cluster_prior: np.ndarray,
    source_priors: np.ndarray,
    transfer_weights: np.ndarray,
    availability: np.ndarray,
    *,
    clip: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact E-step after analytically marginalizing every source label.

    Returns ``q(G)``, marginal ``q(Z)``, cellwise joint ``q(G,Z)``, and one
    observed-data log evidence value per subject.
    """

    local_ll = np.asarray(local_ll, dtype=float)
    source_priors = np.asarray(source_priors, dtype=float)
    transfer_weights = np.asarray(transfer_weights, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = local_ll.shape
    if source_priors.shape != (sources, clusters):
        raise ValueError("source_priors shape is incompatible")
    if transfer_weights.shape != (sources, subjects):
        raise ValueError("transfer_weights shape is incompatible")
    prior = normalize_probabilities(np.asarray(cluster_prior, dtype=float))
    if not 0.0 <= clip < 0.5:
        raise ValueError("clip must lie in [0, 0.5)")
    weights = np.clip(
        np.where(availability, transfer_weights, 0.5), clip, 1.0 - clip
    )
    identity = np.eye(clusters)
    q_global = np.empty((subjects, clusters), dtype=float)
    q_source = np.zeros((sources, subjects, clusters), dtype=float)
    joint = np.zeros((sources, subjects, clusters, clusters), dtype=float)
    log_evidence = np.empty(subjects, dtype=float)

    for subject in range(subjects):
        observed_sources = np.flatnonzero(availability[:, subject])
        cell_factors: dict[int, np.ndarray] = {}
        log_global = np.log(np.maximum(prior, _EPS))
        for source in observed_sources:
            allocation = (
                weights[source, subject] * identity
                + (1.0 - weights[source, subject])
                * source_priors[source][None, :]
            )
            log_allocation = np.full_like(allocation, -np.inf)
            positive = allocation > 0.0
            log_allocation[positive] = np.log(allocation[positive])
            factor = log_allocation + local_ll[source, subject][None, :]
            cell_factors[int(source)] = factor
            log_global += np.array([logsumexp(row) for row in factor])
        log_evidence[subject] = logsumexp(log_global)
        q_global[subject] = np.exp(log_global - log_evidence[subject])
        for source in observed_sources:
            factor = cell_factors[int(source)]
            conditional = np.empty_like(factor)
            for global_cluster in range(clusters):
                conditional[global_cluster] = np.exp(
                    factor[global_cluster] - logsumexp(factor[global_cluster])
                )
            joint[source, subject] = q_global[subject, :, None] * conditional
            q_source[source, subject] = np.sum(joint[source, subject], axis=0)
    return q_global, q_source, joint, log_evidence


def update_full_transfer_allocations(
    source_ll: np.ndarray,
    cluster_prior: np.ndarray,
    availability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact lambda=1 update: source labels equal the global label."""

    source_ll = np.asarray(source_ll, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = source_ll.shape
    prior = normalize_probabilities(np.asarray(cluster_prior, dtype=float))
    q_global = np.empty((subjects, clusters), dtype=float)
    for subject in range(subjects):
        log_values = np.log(np.maximum(prior, _EPS))
        for source in np.flatnonzero(availability[:, subject]):
            log_values += source_ll[source, subject]
        log_values -= np.max(log_values)
        q_global[subject] = normalize_probabilities(np.exp(log_values))
    q_source = np.repeat(q_global[None, :, :], sources, axis=0)
    q_source[~availability] = 0.0
    return q_global, q_source


def update_no_transfer_allocations(
    local_ll: np.ndarray,
    source_priors: np.ndarray,
    cluster_prior: np.ndarray,
    availability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact lambda=0 update: source labels are independent of the global label."""

    local_ll = np.asarray(local_ll, dtype=float)
    source_priors = np.asarray(source_priors, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = local_ll.shape
    q_source = np.zeros_like(local_ll)
    for source in range(sources):
        for subject in np.flatnonzero(availability[source]):
            log_values = np.log(np.maximum(source_priors[source], _EPS)) + local_ll[source, subject]
            log_values -= np.max(log_values)
            q_source[source, subject] = normalize_probabilities(np.exp(log_values))
    q_global = np.repeat(
        normalize_probabilities(np.asarray(cluster_prior, dtype=float))[None, :],
        subjects,
        axis=0,
    )
    return q_global, q_source


def emission_component_weights(
    global_responsibilities: np.ndarray,
    source_responsibilities: np.ndarray,
    global_emission_responsibility: np.ndarray,
    availability: np.ndarray,
    joint_responsibilities: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return parent-pooling and source-HMM sequence weights.

    The fourth argument is the continuous global-allocation responsibility
    ``R^A``.  Source HMMs generate every observed sequence conditional on Z,
    while global HMMs pool only the expected transferred allocations.
    """

    q_global = np.asarray(global_responsibilities, dtype=float)
    q_source = np.asarray(source_responsibilities, dtype=float)
    emission = np.asarray(global_emission_responsibility, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    if joint_responsibilities is None:
        joint_q = q_global[None, :, :, None] * q_source[:, :, None, :]
    else:
        joint_q = np.asarray(joint_responsibilities, dtype=float)
        if joint_q.shape != emission.shape:
            raise ValueError("joint_responsibilities shape is incompatible")
    global_weights = np.sum(joint_q * emission, axis=3)
    source_weights = q_source.copy()
    global_weights *= availability[:, :, None]
    source_weights *= availability[:, :, None]
    return global_weights, source_weights


def observed_data_objective(
    subject_log_evidence: np.ndarray,
    transfer_penalty: float = 0.0,
    log_prior_regularizer: float = 0.0,
) -> float:
    """Exact observed allocation likelihood minus hierarchy/MAP penalties."""

    values = np.asarray(subject_log_evidence, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("subject_log_evidence must be a finite vector")
    return float(np.sum(values) + log_prior_regularizer - transfer_penalty)


def variational_objective(
    global_responsibilities: np.ndarray,
    source_responsibilities: np.ndarray,
    cluster_prior: np.ndarray,
    terms: TransferTerms,
    availability: np.ndarray,
    transfer_penalty: float = 0.0,
) -> float:
    """Version-2 penalized mean-field objective for fixed HMM parameters."""

    q_global = np.asarray(global_responsibilities, dtype=float)
    q_source = np.asarray(source_responsibilities, dtype=float)
    availability = np.asarray(availability, dtype=bool)
    prior = normalize_probabilities(np.asarray(cluster_prior, dtype=float))
    log_factor = terms.log_allocation + terms.log_emission_mixture
    value = float(np.sum(q_global * np.log(np.maximum(prior[None, :], _EPS))))
    value -= float(np.sum(q_global * np.log(np.maximum(q_global, _EPS))))
    for source, subject in zip(*np.where(availability)):
        joint_q = q_global[subject, :, None] * q_source[source, subject, None, :]
        value += float(np.sum(joint_q * log_factor[source, subject]))
        value -= float(
            np.sum(
                q_source[source, subject]
                * np.log(np.maximum(q_source[source, subject], _EPS))
            )
        )
    return value - float(transfer_penalty)
