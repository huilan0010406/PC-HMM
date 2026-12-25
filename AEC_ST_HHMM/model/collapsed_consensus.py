"""Collapsed allocation inference for the consensus/correspondence block.

The global mixture weights and source correspondence matrices are integrated
out analytically.  A blocked Gibbs update samples one subject's global label
and all observed source labels jointly, conditional on fixed local HMM
evidence.  This removes the mean-field feedback between q(G) and q(C_s).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .forward_backward import logsumexp


_EPS = 1e-12


@dataclass
class CollapsedConsensusResult:
    global_responsibilities: np.ndarray
    source_responsibilities: np.ndarray
    joint_responsibilities: np.ndarray
    global_labels: np.ndarray
    marginal_global_labels: np.ndarray
    pear_global_labels: np.ndarray
    correspondence_posterior_alpha: np.ndarray
    posterior_similarity: np.ndarray
    retained_samples: int
    chain_psm_disagreement: float


def _categorical(log_probability: np.ndarray, rng: np.random.Generator) -> int:
    values = np.asarray(log_probability, dtype=float)
    values -= float(logsumexp(values))
    probability = np.exp(values)
    probability /= probability.sum()
    return int(rng.choice(values.size, p=probability))


def _draw_rows(probabilities: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.asarray(
        [_categorical(np.log(np.maximum(row, _EPS)), rng) for row in probabilities],
        dtype=int,
    )


def _counts(
    global_labels: np.ndarray,
    source_labels: np.ndarray,
    availability: np.ndarray,
    clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    global_counts = np.bincount(global_labels, minlength=clusters).astype(float)
    correspondence_counts = np.zeros(
        (availability.shape[0], clusters, clusters), dtype=float
    )
    for source, subject in zip(*np.where(availability)):
        correspondence_counts[
            source, global_labels[subject], source_labels[source, subject]
        ] += 1.0
    return global_counts, correspondence_counts


def _best_label_map(reference: np.ndarray, candidate: np.ndarray, clusters: int) -> np.ndarray:
    mapping = max(
        permutations(range(clusters)),
        key=lambda order: int(
            np.sum(np.asarray(order, dtype=int)[candidate] == reference)
        ),
    )
    return np.asarray(mapping, dtype=int)


def _posterior_similarity(samples: np.ndarray) -> np.ndarray:
    subjects = samples.shape[1]
    output = np.zeros((subjects, subjects), dtype=float)
    for labels in samples:
        output += labels[:, None] == labels[None, :]
    return output / samples.shape[0]


def _adjusted_rand(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=int)
    second = np.asarray(second, dtype=int)
    first_labels, first_inverse = np.unique(first, return_inverse=True)
    second_labels, second_inverse = np.unique(second, return_inverse=True)
    contingency = np.zeros((first_labels.size, second_labels.size), dtype=int)
    np.add.at(contingency, (first_inverse, second_inverse), 1)

    def choose_two(values: np.ndarray) -> float:
        values = np.asarray(values, dtype=float)
        return float(np.sum(values * (values - 1.0) / 2.0))

    pairs = first.size * (first.size - 1.0) / 2.0
    if pairs <= 0.0:
        return 1.0
    cell_pairs = choose_two(contingency)
    first_pairs = choose_two(contingency.sum(axis=1))
    second_pairs = choose_two(contingency.sum(axis=0))
    expected = first_pairs * second_pairs / pairs
    maximum = 0.5 * (first_pairs + second_pairs)
    denominator = maximum - expected
    if abs(denominator) <= _EPS:
        return 1.0 if np.array_equal(first_inverse, second_inverse) else 0.0
    return float((cell_pairs - expected) / denominator)


def _pear_partition(
    samples: np.ndarray, additional_candidate: np.ndarray | None = None
) -> np.ndarray:
    """Select the candidate maximizing posterior expected adjusted Rand."""

    candidates = np.unique(samples, axis=0)
    if additional_candidate is not None:
        candidates = np.unique(
            np.vstack((candidates, np.asarray(additional_candidate, dtype=int))),
            axis=0,
        )
    scores = np.asarray(
        [
            np.mean([_adjusted_rand(candidate, draw) for draw in samples])
            for candidate in candidates
        ]
    )
    return candidates[int(np.argmax(scores))].copy()


def collapsed_consensus_gibbs(
    local_evidence: np.ndarray,
    availability: np.ndarray,
    cluster_prior_alpha: np.ndarray,
    correspondence_prior_alpha: np.ndarray,
    initial_global_probabilities: np.ndarray,
    initial_source_probabilities: np.ndarray,
    *,
    burn_in: int = 100,
    samples: int = 100,
    thinning: int = 2,
    chains: int = 4,
    annealing_start: float = 0.5,
    random_state: int = 0,
) -> CollapsedConsensusResult:
    """Run blocked collapsed Gibbs and return Rao--Blackwellized summaries.

    During burn-in only, the local HMM evidence is deterministically annealed
    from ``annealing_start`` to one. Retained draws always target temperature
    one. A Dahl least-squares draw summarizes the global partition.
    """

    evidence = np.asarray(local_evidence, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    cluster_prior = np.asarray(cluster_prior_alpha, dtype=float)
    correspondence_prior = np.asarray(correspondence_prior_alpha, dtype=float)
    initial_global = np.asarray(initial_global_probabilities, dtype=float)
    initial_source = np.asarray(initial_source_probabilities, dtype=float)
    sources, subjects, clusters = evidence.shape
    if observed.shape != (sources, subjects):
        raise ValueError("availability has incompatible dimensions")
    if cluster_prior.shape != (clusters,):
        raise ValueError("cluster_prior_alpha has incompatible dimensions")
    if correspondence_prior.shape != (sources, clusters, clusters):
        raise ValueError("correspondence_prior_alpha has incompatible dimensions")
    if initial_global.shape != (subjects, clusters):
        raise ValueError("initial global probabilities have incompatible dimensions")
    if initial_source.shape != (sources, subjects, clusters):
        raise ValueError("initial source probabilities have incompatible dimensions")
    if burn_in < 0 or samples < 1 or thinning < 1 or chains < 1:
        raise ValueError("invalid collapsed Gibbs iteration settings")
    if not 0.0 < annealing_start <= 1.0:
        raise ValueError("annealing_start must lie in (0, 1]")

    centered_evidence = evidence.copy()
    for source, subject in zip(*np.where(observed)):
        centered_evidence[source, subject] -= np.max(
            centered_evidence[source, subject]
        )
    rng_master = np.random.default_rng(random_state)
    retained_global: list[np.ndarray] = []
    retained_source: list[np.ndarray] = []
    chain_psms: list[np.ndarray] = []
    total_sweeps = burn_in + samples * thinning

    for chain in range(chains):
        rng = np.random.default_rng(int(rng_master.integers(0, 2**32 - 1)))
        if chain == 0:
            global_labels = np.argmax(initial_global, axis=1).astype(int)
            source_labels = np.argmax(initial_source, axis=2).astype(int)
        else:
            global_labels = _draw_rows(initial_global, rng)
            source_labels = np.zeros((sources, subjects), dtype=int)
            for source, subject in zip(*np.where(observed)):
                source_labels[source, subject] = _categorical(
                    np.log(np.maximum(initial_source[source, subject], _EPS)), rng
                )
        global_counts, correspondence_counts = _counts(
            global_labels, source_labels, observed, clusters
        )
        chain_global: list[np.ndarray] = []

        for sweep in range(total_sweeps):
            if sweep < burn_in and burn_in > 0:
                fraction = (sweep + 1) / burn_in
                inverse_temperature = annealing_start + fraction * (
                    1.0 - annealing_start
                )
            else:
                inverse_temperature = 1.0
            for subject in rng.permutation(subjects):
                previous_global = int(global_labels[subject])
                global_counts[previous_global] -= 1.0
                observed_sources = np.flatnonzero(observed[:, subject])
                for source in observed_sources:
                    correspondence_counts[
                        source,
                        previous_global,
                        source_labels[source, subject],
                    ] -= 1.0

                global_log_probability = np.log(
                    np.maximum(cluster_prior + global_counts, _EPS)
                )
                for source in observed_sources:
                    row_counts = correspondence_counts[source]
                    row_log_probability = np.log(
                        np.maximum(correspondence_prior[source] + row_counts, _EPS)
                    )
                    row_log_probability -= np.log(
                        np.maximum(
                            correspondence_prior[source].sum(axis=1)
                            + row_counts.sum(axis=1),
                            _EPS,
                        )
                    )[:, None]
                    row_log_probability += (
                        inverse_temperature
                        * centered_evidence[source, subject][None, :]
                    )
                    global_log_probability += logsumexp(
                        row_log_probability, axis=1
                    )

                new_global = _categorical(global_log_probability, rng)
                global_labels[subject] = new_global
                global_counts[new_global] += 1.0
                for source in observed_sources:
                    source_log_probability = np.log(
                        np.maximum(
                            correspondence_prior[source, new_global]
                            + correspondence_counts[source, new_global],
                            _EPS,
                        )
                    )
                    source_log_probability += (
                        inverse_temperature * centered_evidence[source, subject]
                    )
                    new_source = _categorical(source_log_probability, rng)
                    source_labels[source, subject] = new_source
                    correspondence_counts[source, new_global, new_source] += 1.0

            if sweep >= burn_in and (sweep - burn_in) % thinning == 0:
                retained_global.append(global_labels.copy())
                retained_source.append(source_labels.copy())
                chain_global.append(global_labels.copy())
        chain_psms.append(_posterior_similarity(np.asarray(chain_global)))

    global_samples = np.asarray(retained_global, dtype=int)
    source_samples = np.asarray(retained_source, dtype=int)
    posterior_similarity = _posterior_similarity(global_samples)
    distances = np.asarray(
        [
            np.sum(
                ((labels[:, None] == labels[None, :]) - posterior_similarity) ** 2
            )
            for labels in global_samples
        ]
    )
    dahl_labels = global_samples[int(np.argmin(distances))].copy()
    pear_labels = _pear_partition(
        global_samples, np.argmax(initial_global, axis=1)
    )
    pear_labels = _best_label_map(dahl_labels, pear_labels, clusters)[pear_labels]

    q_global = np.zeros((subjects, clusters), dtype=float)
    q_source = np.zeros((sources, subjects, clusters), dtype=float)
    joint = np.zeros((sources, subjects, clusters, clusters), dtype=float)
    for draw, (global_labels, source_labels) in enumerate(
        zip(global_samples, source_samples)
    ):
        mapping = _best_label_map(dahl_labels, global_labels, clusters)
        aligned_global = mapping[global_labels]
        for subject in range(subjects):
            q_global[subject, aligned_global[subject]] += 1.0
        for source, subject in zip(*np.where(observed)):
            source_cluster = source_labels[source, subject]
            q_source[source, subject, source_cluster] += 1.0
            joint[
                source, subject, aligned_global[subject], source_cluster
            ] += 1.0
    retained = global_samples.shape[0]
    q_global /= retained
    q_source[observed] /= retained
    joint /= retained
    correspondence_alpha = correspondence_prior + joint.sum(axis=1)
    marginal_labels = np.argmax(q_global, axis=1)
    if len(chain_psms) > 1:
        disagreements = [
            float(np.sqrt(np.mean((chain_psms[first] - chain_psms[second]) ** 2)))
            for first in range(len(chain_psms))
            for second in range(first + 1, len(chain_psms))
        ]
        chain_disagreement = float(np.mean(disagreements))
    else:
        chain_disagreement = 0.0
    return CollapsedConsensusResult(
        global_responsibilities=q_global,
        source_responsibilities=q_source,
        joint_responsibilities=joint,
        global_labels=dahl_labels,
        marginal_global_labels=marginal_labels,
        pear_global_labels=pear_labels,
        correspondence_posterior_alpha=correspondence_alpha,
        posterior_similarity=posterior_similarity,
        retained_samples=retained,
        chain_psm_disagreement=chain_disagreement,
    )
