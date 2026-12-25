"""Structured variational consensus with source-level adherence.

For source ``s``, a shared ``rho_s`` controls diagonal correspondence while
each global row retains a separate off-diagonal deviation distribution. This
reduces small-sample variance without forcing source-specific labels to equal
the consensus labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .variational_hmm import _digamma, _dirichlet_kl
from .variational_inference import _structured_allocation_update


_EPS = 1e-12


@dataclass
class SourceAdherenceConsensusResult:
    global_responsibilities: np.ndarray
    source_responsibilities: np.ndarray
    joint_responsibilities: np.ndarray
    correspondence_matrix: np.ndarray
    adherence_beta: np.ndarray
    deviation_alpha: np.ndarray
    iterations: int
    converged: bool
    source_adherence_beta: np.ndarray | None = None
    objective: float = float("nan")
    selected_restart: int = 0


def fit_symmetric_adherence_consensus(
    local_evidence: np.ndarray,
    availability: np.ndarray,
    initial_global: np.ndarray,
    initial_source: np.ndarray,
    *,
    cluster_concentration: float = 1.0,
    adherence_strength: float = 12.0,
    adherence_mean: float = 0.75,
    anchor_probabilities: np.ndarray | None = None,
    anchor_strength: float = 0.0,
    initialization_restarts: int = 8,
    random_state: int = 0,
    max_iter: int = 100,
    tolerance: float = 1e-4,
) -> SourceAdherenceConsensusResult:
    """Coordinate VI for a source-specific symmetric reliability channel.

    ``C_s(g,g)=rho_s`` and ``C_s(g,k)=(1-rho_s)/(K-1)`` for ``k != g``.
    This is the parsimonious one-coin confusion model: continuous source
    adaptation is retained while the poorly identified rowwise confusion
    parameters are removed.
    """

    evidence = np.asarray(local_evidence, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = evidence.shape
    if clusters < 2:
        raise ValueError("symmetric adherence requires at least two clusters")
    if initialization_restarts < 1:
        raise ValueError("initialization_restarts must be positive")
    beta_prior, _ = _prior(
        sources,
        clusters,
        adherence_strength,
        adherence_mean,
        1.0,
    )
    cluster_prior = np.full(clusters, cluster_concentration / clusters)
    global_anchor = None
    if anchor_strength > 0.0:
        if anchor_probabilities is None:
            raise ValueError("positive anchor_strength requires anchor_probabilities")
        global_anchor = anchor_strength * np.log(
            np.maximum(anchor_probabilities, 1e-8)
        )
    rng = np.random.default_rng(random_state)
    candidates: list[SourceAdherenceConsensusResult] = []

    for restart in range(initialization_restarts):
        if restart == 0:
            q_global = np.asarray(initial_global, dtype=float).copy()
        elif restart == 1:
            q_global = np.zeros((subjects, clusters), dtype=float)
            for subject in range(subjects):
                active = np.flatnonzero(observed[:, subject])
                q_global[subject] = np.mean(
                    initial_source[active, subject], axis=0
                )
                q_global[subject] /= q_global[subject].sum()
        else:
            q_global = rng.dirichlet(np.ones(clusters), size=subjects)
        q_source = np.asarray(initial_source, dtype=float).copy()
        joint = q_global[None, :, :, None] * q_source[:, :, None, :]
        joint *= observed[:, :, None, None]
        converged = False
        allocation_bound = float("-inf")

        for iteration in range(1, max_iter + 1):
            previous_global = q_global.copy()
            previous_source = q_source.copy()
            counts = np.where(observed[:, :, None, None], joint, 0.0).sum(
                axis=1
            )
            beta = beta_prior.copy()
            for source in range(sources):
                diagonal = float(np.trace(counts[source]))
                beta[source, 0] += diagonal
                beta[source, 1] += float(counts[source].sum() - diagonal)
            expected_log_rho = _digamma(beta[:, 0]) - _digamma(
                beta.sum(axis=1)
            )
            expected_log_off = (
                _digamma(beta[:, 1])
                - _digamma(beta.sum(axis=1))
                - np.log(clusters - 1.0)
            )
            expected = np.zeros(
                (sources, subjects, clusters, clusters), dtype=float
            )
            for source, subject in zip(*np.where(observed)):
                expected[source, subject].fill(expected_log_off[source])
                np.fill_diagonal(
                    expected[source, subject], expected_log_rho[source]
                )
            cluster_alpha = cluster_prior + q_global.sum(axis=0)
            q_global, q_source, joint, allocation_bound = (
                _structured_allocation_update(
                    evidence,
                    expected,
                    cluster_alpha,
                    observed,
                    global_anchor,
                )
            )
            delta = max(
                float(np.max(np.abs(q_global - previous_global))),
                float(np.max(np.abs(q_source - previous_source))),
            )
            if delta < tolerance:
                converged = True
                break

        # Recompute the final variational factors and a truth-free selection
        # objective for the multi-start latent-class block.
        counts = np.where(observed[:, :, None, None], joint, 0.0).sum(axis=1)
        beta = beta_prior.copy()
        for source in range(sources):
            diagonal = float(np.trace(counts[source]))
            beta[source, 0] += diagonal
            beta[source, 1] += float(counts[source].sum() - diagonal)
        cluster_alpha = cluster_prior + q_global.sum(axis=0)
        objective = allocation_bound - _dirichlet_kl(cluster_alpha, cluster_prior)
        objective -= sum(
            _dirichlet_kl(beta[source], beta_prior[source])
            for source in range(sources)
        )
        rho = beta[:, 0] / beta.sum(axis=1)
        correspondence = np.empty((sources, clusters, clusters), dtype=float)
        for source in range(sources):
            correspondence[source].fill((1.0 - rho[source]) / (clusters - 1))
            np.fill_diagonal(correspondence[source], rho[source])
        candidates.append(
            SourceAdherenceConsensusResult(
                global_responsibilities=q_global,
                source_responsibilities=q_source,
                joint_responsibilities=joint,
                correspondence_matrix=correspondence,
                adherence_beta=beta,
                deviation_alpha=np.zeros_like(correspondence),
                iterations=iteration,
                converged=converged,
                source_adherence_beta=beta,
                objective=float(objective),
                selected_restart=restart,
            )
        )
    return max(candidates, key=lambda candidate: candidate.objective)


def fit_row_adherence_consensus(
    local_evidence: np.ndarray,
    availability: np.ndarray,
    initial_global: np.ndarray,
    initial_source: np.ndarray,
    *,
    cluster_concentration: float = 1.0,
    adherence_strength: float = 12.0,
    adherence_mean: float = 0.75,
    source_pooling_strength: float = 0.0,
    initialization_restarts: int = 8,
    random_state: int = 0,
    max_iter: int = 100,
    tolerance: float = 1e-4,
) -> SourceAdherenceConsensusResult:
    """Coordinate VI for class-specific reliability and uniform deviations.

    Each row has its own diagonal probability ``rho_sg``.  Off-diagonal mass
    is uniform, which keeps only one free parameter per correspondence row.
    ``source_pooling_strength`` optionally shrinks row means toward the
    current source-level reliability estimate.
    """

    evidence = np.asarray(local_evidence, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = evidence.shape
    if clusters < 2:
        raise ValueError("row adherence requires at least two clusters")
    if adherence_strength <= 0.0 or not 0.0 < adherence_mean < 1.0:
        raise ValueError("invalid adherence prior")
    if source_pooling_strength < 0.0 or initialization_restarts < 1:
        raise ValueError("invalid pooling strength or restart count")
    cluster_prior = np.full(clusters, cluster_concentration / clusters)
    base_prior = np.empty((sources, clusters, 2), dtype=float)
    base_prior[:, :, 0] = adherence_strength * adherence_mean
    base_prior[:, :, 1] = adherence_strength * (1.0 - adherence_mean)
    rng = np.random.default_rng(random_state)
    candidates: list[SourceAdherenceConsensusResult] = []

    for restart in range(initialization_restarts):
        if restart == 0:
            q_global = np.asarray(initial_global, dtype=float).copy()
        elif restart == 1:
            q_global = np.zeros((subjects, clusters), dtype=float)
            for subject in range(subjects):
                active = np.flatnonzero(observed[:, subject])
                q_global[subject] = np.mean(
                    initial_source[active, subject], axis=0
                )
                q_global[subject] /= q_global[subject].sum()
        else:
            q_global = rng.dirichlet(np.ones(clusters), size=subjects)
        q_source = np.asarray(initial_source, dtype=float).copy()
        joint = q_global[None, :, :, None] * q_source[:, :, None, :]
        joint *= observed[:, :, None, None]
        converged = False
        allocation_bound = float("-inf")

        for iteration in range(1, max_iter + 1):
            previous_global = q_global.copy()
            previous_source = q_source.copy()
            counts = np.where(observed[:, :, None, None], joint, 0.0).sum(
                axis=1
            )
            row_prior = base_prior.copy()
            if source_pooling_strength > 0.0:
                for source in range(sources):
                    diagonal = float(np.trace(counts[source]))
                    total = float(counts[source].sum())
                    source_mean = (
                        adherence_strength * adherence_mean + diagonal
                    ) / (adherence_strength + total)
                    row_prior[source, :, 0] += (
                        source_pooling_strength * source_mean
                    )
                    row_prior[source, :, 1] += (
                        source_pooling_strength * (1.0 - source_mean)
                    )
            beta = row_prior.copy()
            for source in range(sources):
                for global_cluster in range(clusters):
                    beta[source, global_cluster, 0] += counts[
                        source, global_cluster, global_cluster
                    ]
                    beta[source, global_cluster, 1] += (
                        counts[source, global_cluster].sum()
                        - counts[source, global_cluster, global_cluster]
                    )
            log_rho = _digamma(beta[:, :, 0]) - _digamma(beta.sum(axis=2))
            log_off = (
                _digamma(beta[:, :, 1])
                - _digamma(beta.sum(axis=2))
                - np.log(clusters - 1.0)
            )
            expected = np.zeros(
                (sources, subjects, clusters, clusters), dtype=float
            )
            for source, subject in zip(*np.where(observed)):
                for global_cluster in range(clusters):
                    expected[source, subject, global_cluster].fill(
                        log_off[source, global_cluster]
                    )
                    expected[
                        source, subject, global_cluster, global_cluster
                    ] = log_rho[source, global_cluster]
            cluster_alpha = cluster_prior + q_global.sum(axis=0)
            q_global, q_source, joint, allocation_bound = (
                _structured_allocation_update(
                    evidence,
                    expected,
                    cluster_alpha,
                    observed,
                    None,
                )
            )
            delta = max(
                float(np.max(np.abs(q_global - previous_global))),
                float(np.max(np.abs(q_source - previous_source))),
            )
            if delta < tolerance:
                converged = True
                break

        counts = np.where(observed[:, :, None, None], joint, 0.0).sum(axis=1)
        row_prior = base_prior.copy()
        if source_pooling_strength > 0.0:
            for source in range(sources):
                diagonal = float(np.trace(counts[source]))
                total = float(counts[source].sum())
                source_mean = (
                    adherence_strength * adherence_mean + diagonal
                ) / (adherence_strength + total)
                row_prior[source, :, 0] += source_pooling_strength * source_mean
                row_prior[source, :, 1] += source_pooling_strength * (
                    1.0 - source_mean
                )
        beta = row_prior.copy()
        for source in range(sources):
            for global_cluster in range(clusters):
                beta[source, global_cluster, 0] += counts[
                    source, global_cluster, global_cluster
                ]
                beta[source, global_cluster, 1] += (
                    counts[source, global_cluster].sum()
                    - counts[source, global_cluster, global_cluster]
                )
        cluster_alpha = cluster_prior + q_global.sum(axis=0)
        objective = allocation_bound - _dirichlet_kl(cluster_alpha, cluster_prior)
        for source in range(sources):
            for global_cluster in range(clusters):
                objective -= _dirichlet_kl(
                    beta[source, global_cluster],
                    row_prior[source, global_cluster],
                )
        rho = beta[:, :, 0] / beta.sum(axis=2)
        correspondence = np.empty((sources, clusters, clusters), dtype=float)
        for source in range(sources):
            for global_cluster in range(clusters):
                correspondence[source, global_cluster].fill(
                    (1.0 - rho[source, global_cluster]) / (clusters - 1)
                )
                correspondence[
                    source, global_cluster, global_cluster
                ] = rho[source, global_cluster]
        candidates.append(
            SourceAdherenceConsensusResult(
                global_responsibilities=q_global,
                source_responsibilities=q_source,
                joint_responsibilities=joint,
                correspondence_matrix=correspondence,
                adherence_beta=beta,
                deviation_alpha=np.zeros_like(correspondence),
                iterations=iteration,
                converged=converged,
                source_adherence_beta=None,
                objective=float(objective),
                selected_restart=restart,
            )
        )
    return max(candidates, key=lambda candidate: candidate.objective)


def fit_low_rank_adherence_consensus(
    local_evidence: np.ndarray,
    availability: np.ndarray,
    initial_global: np.ndarray,
    initial_source: np.ndarray,
    *,
    cluster_concentration: float = 1.0,
    adherence_strength: float = 4.0,
    adherence_mean: float = 0.75,
    rank: int = 1,
    factor_precision: float = 2.0,
    factor_steps: int = 80,
    factor_learning_rate: float = 0.03,
    initialization_restarts: int = 12,
    random_state: int = 0,
    max_iter: int = 100,
    tolerance: float = 1e-4,
) -> SourceAdherenceConsensusResult:
    """Variational EM with low-rank off-diagonal confusion logits.

    A source-level ``rho_s`` controls the total diagonal mass. Conditional on
    a deviation, off-diagonal logits are
    ``a[g,k] + u[s]' v[g,k]``.  This represents systematic source-by-cluster
    heterogeneity without estimating a free confusion row for every pair.
    """

    evidence = np.asarray(local_evidence, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = evidence.shape
    if clusters < 2 or rank < 1:
        raise ValueError("low-rank adherence requires K >= 2 and positive rank")
    if factor_precision <= 0.0 or factor_steps < 1:
        raise ValueError("factor precision and step count must be positive")
    if factor_learning_rate <= 0.0 or initialization_restarts < 1:
        raise ValueError("learning rate and restart count must be positive")
    beta_prior, _ = _prior(
        sources,
        clusters,
        adherence_strength,
        adherence_mean,
        1.0,
    )
    cluster_prior = np.full(clusters, cluster_concentration / clusters)
    rng = np.random.default_rng(random_state)
    candidates: list[SourceAdherenceConsensusResult] = []

    def off_diagonal_probabilities(intercept, source_factor, row_factor):
        logits = intercept[None, :, :] + np.einsum(
            "sr,gkr->sgk", source_factor, row_factor
        )
        probabilities = np.zeros_like(logits)
        for global_cluster in range(clusters):
            indices = np.asarray(
                [k for k in range(clusters) if k != global_cluster], dtype=int
            )
            block = logits[:, global_cluster, indices]
            block -= block.max(axis=1, keepdims=True)
            block = np.exp(block)
            block /= block.sum(axis=1, keepdims=True)
            probabilities[:, global_cluster, indices] = block
        return probabilities

    def optimize_factors(counts, intercept, source_factor, row_factor):
        first_moment = [
            np.zeros_like(intercept),
            np.zeros_like(source_factor),
            np.zeros_like(row_factor),
        ]
        second_moment = [array.copy() for array in first_moment]
        parameters = [intercept, source_factor, row_factor]
        for step in range(1, factor_steps + 1):
            probabilities = off_diagonal_probabilities(*parameters)
            residual = np.zeros_like(probabilities)
            for source in range(sources):
                for global_cluster in range(clusters):
                    indices = np.asarray(
                        [k for k in range(clusters) if k != global_cluster],
                        dtype=int,
                    )
                    total = float(counts[source, global_cluster, indices].sum())
                    residual[source, global_cluster, indices] = (
                        counts[source, global_cluster, indices]
                        - total
                        * probabilities[source, global_cluster, indices]
                    )
            gradients = [
                residual.sum(axis=0) - factor_precision * parameters[0],
                np.einsum("sgk,gkr->sr", residual, parameters[2])
                - factor_precision * parameters[1],
                np.einsum("sgk,sr->gkr", residual, parameters[1])
                - factor_precision * parameters[2],
            ]
            for index in range(3):
                first_moment[index] = (
                    0.9 * first_moment[index] + 0.1 * gradients[index]
                )
                second_moment[index] = (
                    0.999 * second_moment[index]
                    + 0.001 * gradients[index] ** 2
                )
                corrected_first = first_moment[index] / (1.0 - 0.9**step)
                corrected_second = second_moment[index] / (1.0 - 0.999**step)
                parameters[index] += factor_learning_rate * corrected_first / (
                    np.sqrt(corrected_second) + 1e-8
                )
            # Remove softmax and bilinear translation indeterminacies.
            for global_cluster in range(clusters):
                indices = np.asarray(
                    [k for k in range(clusters) if k != global_cluster], dtype=int
                )
                parameters[0][global_cluster, indices] -= np.mean(
                    parameters[0][global_cluster, indices]
                )
                parameters[2][global_cluster, indices] -= np.mean(
                    parameters[2][global_cluster, indices], axis=0
                )
            parameters[1] -= parameters[1].mean(axis=0, keepdims=True)
        return parameters

    for restart in range(initialization_restarts):
        if restart == 0:
            q_global = np.asarray(initial_global, dtype=float).copy()
        elif restart == 1:
            q_global = np.zeros((subjects, clusters), dtype=float)
            for subject in range(subjects):
                active = np.flatnonzero(observed[:, subject])
                q_global[subject] = np.mean(
                    initial_source[active, subject], axis=0
                )
                q_global[subject] /= q_global[subject].sum()
        else:
            q_global = rng.dirichlet(np.ones(clusters), size=subjects)
        q_source = np.asarray(initial_source, dtype=float).copy()
        joint = q_global[None, :, :, None] * q_source[:, :, None, :]
        joint *= observed[:, :, None, None]
        intercept = np.zeros((clusters, clusters), dtype=float)
        source_factor = rng.normal(0.0, 0.15, (sources, rank))
        row_factor = rng.normal(0.0, 0.15, (clusters, clusters, rank))
        for global_cluster in range(clusters):
            intercept[global_cluster, global_cluster] = 0.0
            row_factor[global_cluster, global_cluster] = 0.0
        converged = False
        allocation_bound = float("-inf")

        for iteration in range(1, max_iter + 1):
            previous_global = q_global.copy()
            previous_source = q_source.copy()
            counts = np.where(observed[:, :, None, None], joint, 0.0).sum(
                axis=1
            )
            beta = beta_prior.copy()
            for source in range(sources):
                diagonal = float(np.trace(counts[source]))
                beta[source, 0] += diagonal
                beta[source, 1] += float(counts[source].sum() - diagonal)
            intercept, source_factor, row_factor = optimize_factors(
                counts, intercept, source_factor, row_factor
            )
            off_probability = off_diagonal_probabilities(
                intercept, source_factor, row_factor
            )
            log_rho = _digamma(beta[:, 0]) - _digamma(beta.sum(axis=1))
            log_deviation = _digamma(beta[:, 1]) - _digamma(
                beta.sum(axis=1)
            )
            expected = np.zeros(
                (sources, subjects, clusters, clusters), dtype=float
            )
            for source, subject in zip(*np.where(observed)):
                expected[source, subject] = (
                    log_deviation[source]
                    + np.log(np.maximum(off_probability[source], _EPS))
                )
                np.fill_diagonal(
                    expected[source, subject], log_rho[source]
                )
            cluster_alpha = cluster_prior + q_global.sum(axis=0)
            q_global, q_source, joint, allocation_bound = (
                _structured_allocation_update(
                    evidence,
                    expected,
                    cluster_alpha,
                    observed,
                    None,
                )
            )
            delta = max(
                float(np.max(np.abs(q_global - previous_global))),
                float(np.max(np.abs(q_source - previous_source))),
            )
            if delta < tolerance:
                converged = True
                break

        counts = np.where(observed[:, :, None, None], joint, 0.0).sum(axis=1)
        beta = beta_prior.copy()
        for source in range(sources):
            diagonal = float(np.trace(counts[source]))
            beta[source, 0] += diagonal
            beta[source, 1] += float(counts[source].sum() - diagonal)
        cluster_alpha = cluster_prior + q_global.sum(axis=0)
        objective = allocation_bound - _dirichlet_kl(cluster_alpha, cluster_prior)
        objective -= sum(
            _dirichlet_kl(beta[source], beta_prior[source])
            for source in range(sources)
        )
        objective -= 0.5 * factor_precision * (
            float(np.sum(intercept**2))
            + float(np.sum(source_factor**2))
            + float(np.sum(row_factor**2))
        )
        rho = beta[:, 0] / beta.sum(axis=1)
        off_probability = off_diagonal_probabilities(
            intercept, source_factor, row_factor
        )
        correspondence = np.empty_like(off_probability)
        for source in range(sources):
            correspondence[source] = (1.0 - rho[source]) * off_probability[source]
            np.fill_diagonal(correspondence[source], rho[source])
        candidates.append(
            SourceAdherenceConsensusResult(
                global_responsibilities=q_global,
                source_responsibilities=q_source,
                joint_responsibilities=joint,
                correspondence_matrix=correspondence,
                adherence_beta=beta,
                deviation_alpha=(
                    intercept[None, :, :]
                    + np.einsum("sr,gkr->sgk", source_factor, row_factor)
                ),
                iterations=iteration,
                converged=converged,
                source_adherence_beta=beta,
                objective=float(objective),
                selected_restart=restart,
            )
        )
    return max(candidates, key=lambda candidate: candidate.objective)


def _prior(
    sources: int,
    clusters: int,
    adherence_strength: float,
    adherence_mean: float,
    deviation_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    if adherence_strength <= 0.0 or deviation_strength <= 0.0:
        raise ValueError("prior strengths must be positive")
    if not 0.0 < adherence_mean < 1.0:
        raise ValueError("adherence_mean must lie in (0, 1)")
    beta = np.empty((sources, 2), dtype=float)
    beta[:, 0] = adherence_strength * adherence_mean
    beta[:, 1] = adherence_strength * (1.0 - adherence_mean)
    deviation = np.zeros((sources, clusters, clusters), dtype=float)
    if clusters == 1:
        return beta, deviation
    off_value = deviation_strength / (clusters - 1)
    for source in range(sources):
        for global_cluster in range(clusters):
            for source_cluster in range(clusters):
                if source_cluster != global_cluster:
                    deviation[source, global_cluster, source_cluster] = off_value
    return beta, deviation


def _update(
    beta_prior: np.ndarray,
    deviation_prior: np.ndarray,
    joint: np.ndarray,
    availability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    observed_joint = np.where(availability[:, :, None, None], joint, 0.0)
    counts = observed_joint.sum(axis=1)
    sources, clusters, _ = counts.shape
    beta = beta_prior.copy()
    deviation = deviation_prior.copy()
    for source in range(sources):
        diagonal_count = float(np.trace(counts[source]))
        beta[source, 0] += diagonal_count
        beta[source, 1] += float(counts[source].sum() - diagonal_count)
        for global_cluster in range(clusters):
            for source_cluster in range(clusters):
                if source_cluster != global_cluster:
                    deviation[source, global_cluster, source_cluster] += counts[
                        source, global_cluster, source_cluster
                    ]
    return beta, deviation


def _expected_log(
    beta: np.ndarray,
    deviation: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    sources, clusters, _ = deviation.shape
    subjects = availability.shape[1]
    output = np.zeros((sources, subjects, clusters, clusters), dtype=float)
    expected_log_rho = _digamma(beta[:, 0]) - _digamma(beta.sum(axis=1))
    expected_log_one_minus = _digamma(beta[:, 1]) - _digamma(
        beta.sum(axis=1)
    )
    for source, subject in zip(*np.where(availability)):
        for global_cluster in range(clusters):
            output[source, subject, global_cluster, global_cluster] = (
                expected_log_rho[source]
            )
            indices = np.asarray(
                [index for index in range(clusters) if index != global_cluster],
                dtype=int,
            )
            row = deviation[source, global_cluster, indices]
            output[source, subject, global_cluster, indices] = (
                expected_log_one_minus[source]
                + _digamma(row)
                - _digamma(np.sum(row))
            )
    return output


def _mean_correspondence(beta: np.ndarray, deviation: np.ndarray) -> np.ndarray:
    sources, clusters, _ = deviation.shape
    output = np.zeros_like(deviation)
    rho = beta[:, 0] / beta.sum(axis=1)
    for source in range(sources):
        for global_cluster in range(clusters):
            output[source, global_cluster, global_cluster] = rho[source]
            indices = np.asarray(
                [index for index in range(clusters) if index != global_cluster],
                dtype=int,
            )
            row = deviation[source, global_cluster, indices]
            output[source, global_cluster, indices] = (
                (1.0 - rho[source]) * row / np.maximum(np.sum(row), _EPS)
            )
    return output


def fit_source_adherence_consensus(
    local_evidence: np.ndarray,
    availability: np.ndarray,
    initial_global: np.ndarray,
    initial_source: np.ndarray,
    initial_joint: np.ndarray,
    *,
    cluster_concentration: float = 1.0,
    adherence_strength: float = 12.0,
    adherence_mean: float = 0.75,
    deviation_strength: float = 1.0,
    anchor_probabilities: np.ndarray | None = None,
    anchor_strength: float = 0.0,
    max_iter: int = 100,
    tolerance: float = 1e-4,
) -> SourceAdherenceConsensusResult:
    """Coordinate VI for fixed local HMM evidence and structured C_s."""

    evidence = np.asarray(local_evidence, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = evidence.shape
    q_global = np.asarray(initial_global, dtype=float).copy()
    q_source = np.asarray(initial_source, dtype=float).copy()
    joint = np.asarray(initial_joint, dtype=float).copy()
    cluster_prior = np.full(clusters, cluster_concentration / clusters)
    beta_prior, deviation_prior = _prior(
        sources,
        clusters,
        adherence_strength,
        adherence_mean,
        deviation_strength,
    )
    beta, deviation = _update(beta_prior, deviation_prior, joint, observed)
    global_anchor = None
    if anchor_strength > 0.0:
        if anchor_probabilities is None:
            raise ValueError("positive anchor_strength requires anchor_probabilities")
        global_anchor = anchor_strength * np.log(
            np.maximum(anchor_probabilities, 1e-8)
        )
    converged = False
    for iteration in range(1, max_iter + 1):
        previous_global = q_global.copy()
        previous_source = q_source.copy()
        expected = _expected_log(beta, deviation, observed)
        cluster_alpha = cluster_prior + q_global.sum(axis=0)
        q_global, q_source, joint, _ = _structured_allocation_update(
            evidence,
            expected,
            cluster_alpha,
            observed,
            global_anchor,
        )
        beta, deviation = _update(
            beta_prior, deviation_prior, joint, observed
        )
        delta = max(
            float(np.max(np.abs(q_global - previous_global))),
            float(np.max(np.abs(q_source - previous_source))),
        )
        if delta < tolerance:
            converged = True
            break
    return SourceAdherenceConsensusResult(
        global_responsibilities=q_global,
        source_responsibilities=q_source,
        joint_responsibilities=joint,
        correspondence_matrix=_mean_correspondence(beta, deviation),
        adherence_beta=beta,
        deviation_alpha=deviation,
        iterations=iteration,
        converged=converged,
    )


def fit_partial_adherence_consensus(
    local_evidence: np.ndarray,
    availability: np.ndarray,
    initial_global: np.ndarray,
    initial_source: np.ndarray,
    initial_joint: np.ndarray,
    *,
    cluster_concentration: float = 1.0,
    source_adherence_strength: float = 4.0,
    adherence_mean: float = 0.75,
    row_pooling_strength: float = 12.0,
    deviation_strength: float = 1.0,
    anchor_probabilities: np.ndarray | None = None,
    anchor_strength: float = 0.0,
    max_iter: int = 100,
    tolerance: float = 1e-4,
) -> SourceAdherenceConsensusResult:
    """Empirical hierarchical VI with row adherence pooled by source.

    The source-level Beta posterior supplies the center of a row-specific Beta
    distribution. ``row_pooling_strength`` continuously interpolates between
    noisy rowwise adherence and a common source adherence.
    """

    if row_pooling_strength <= 0.0:
        raise ValueError("row_pooling_strength must be positive")
    evidence = np.asarray(local_evidence, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = evidence.shape
    q_global = np.asarray(initial_global, dtype=float).copy()
    q_source = np.asarray(initial_source, dtype=float).copy()
    joint = np.asarray(initial_joint, dtype=float).copy()
    cluster_prior = np.full(clusters, cluster_concentration / clusters)
    source_beta_prior, deviation_prior = _prior(
        sources,
        clusters,
        source_adherence_strength,
        adherence_mean,
        deviation_strength,
    )
    global_anchor = None
    if anchor_strength > 0.0:
        if anchor_probabilities is None:
            raise ValueError("positive anchor_strength requires anchor_probabilities")
        global_anchor = anchor_strength * np.log(
            np.maximum(anchor_probabilities, 1e-8)
        )

    def update_partial(current_joint):
        observed_joint = np.where(
            observed[:, :, None, None], current_joint, 0.0
        )
        counts = observed_joint.sum(axis=1)
        source_beta = source_beta_prior.copy()
        row_beta = np.empty((sources, clusters, 2), dtype=float)
        deviation = deviation_prior.copy()
        for source in range(sources):
            diagonal_counts = np.diag(counts[source])
            row_totals = counts[source].sum(axis=1)
            source_beta[source, 0] += float(diagonal_counts.sum())
            source_beta[source, 1] += float(
                row_totals.sum() - diagonal_counts.sum()
            )
            source_mean = source_beta[source, 0] / source_beta[source].sum()
            row_beta[source, :, 0] = (
                row_pooling_strength * source_mean + diagonal_counts
            )
            row_beta[source, :, 1] = (
                row_pooling_strength * (1.0 - source_mean)
                + row_totals
                - diagonal_counts
            )
            for global_cluster in range(clusters):
                for source_cluster in range(clusters):
                    if source_cluster != global_cluster:
                        deviation[source, global_cluster, source_cluster] += counts[
                            source, global_cluster, source_cluster
                        ]
        return source_beta, row_beta, deviation

    def expected_log_partial(row_beta, deviation):
        output = np.zeros((sources, subjects, clusters, clusters), dtype=float)
        log_rho = _digamma(row_beta[:, :, 0]) - _digamma(
            row_beta.sum(axis=2)
        )
        log_off = _digamma(row_beta[:, :, 1]) - _digamma(
            row_beta.sum(axis=2)
        )
        for source, subject in zip(*np.where(observed)):
            for global_cluster in range(clusters):
                output[source, subject, global_cluster, global_cluster] = (
                    log_rho[source, global_cluster]
                )
                indices = np.asarray(
                    [index for index in range(clusters) if index != global_cluster]
                )
                residual = deviation[source, global_cluster, indices]
                output[source, subject, global_cluster, indices] = (
                    log_off[source, global_cluster]
                    + _digamma(residual)
                    - _digamma(residual.sum())
                )
        return output

    source_beta, row_beta, deviation = update_partial(joint)
    converged = False
    for iteration in range(1, max_iter + 1):
        previous_global = q_global.copy()
        previous_source = q_source.copy()
        expected = expected_log_partial(row_beta, deviation)
        cluster_alpha = cluster_prior + q_global.sum(axis=0)
        q_global, q_source, joint, _ = _structured_allocation_update(
            evidence,
            expected,
            cluster_alpha,
            observed,
            global_anchor,
        )
        source_beta, row_beta, deviation = update_partial(joint)
        delta = max(
            float(np.max(np.abs(q_global - previous_global))),
            float(np.max(np.abs(q_source - previous_source))),
        )
        if delta < tolerance:
            converged = True
            break
    correspondence = np.zeros((sources, clusters, clusters), dtype=float)
    rho = row_beta[:, :, 0] / row_beta.sum(axis=2)
    for source in range(sources):
        for global_cluster in range(clusters):
            correspondence[source, global_cluster, global_cluster] = rho[
                source, global_cluster
            ]
            indices = np.asarray(
                [index for index in range(clusters) if index != global_cluster]
            )
            residual = deviation[source, global_cluster, indices]
            correspondence[source, global_cluster, indices] = (
                (1.0 - rho[source, global_cluster])
                * residual
                / np.maximum(residual.sum(), _EPS)
            )
    return SourceAdherenceConsensusResult(
        global_responsibilities=q_global,
        source_responsibilities=q_source,
        joint_responsibilities=joint,
        correspondence_matrix=correspondence,
        adherence_beta=row_beta,
        deviation_alpha=deviation,
        iterations=iteration,
        converged=converged,
        source_adherence_beta=source_beta,
    )
