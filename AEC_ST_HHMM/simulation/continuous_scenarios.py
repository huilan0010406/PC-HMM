"""Source-correspondence simulation scenarios for formal experiments.

The truth is a source-specific row-stochastic matrix
``C_star[s, g, k] = P(Z_is=k | G_i=g)``.  No binary transfer indicator and no
cell-specific transfer parameter are generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from ..model.hmm_update import GaussianHMM
from .generate_hmm_data import (
    generate_hmm_sequence,
    make_cluster_hmm,
    perturb_hmm,
    sample_child_hmm,
)


@dataclass
class ContinuousSimulationScenario:
    name: str
    train_data: list[list[np.ndarray | None]]
    test_data: list[list[np.ndarray | None]]
    global_labels: np.ndarray
    source_labels: np.ndarray
    global_models: list[GaussianHMM]
    source_models: list[list[GaussianHMM]]
    child_models: list[list[GaussianHMM]]
    train_lengths: np.ndarray
    test_lengths: np.ndarray
    length_groups: np.ndarray
    true_child_strength: float
    true_correspondence_matrices: np.ndarray
    true_diagonal_probabilities: np.ndarray
    # Deprecated compatibility summary: C_star[s, G_i, G_i] for each cell.
    true_transfer_weights: np.ndarray
    source_discrepancy: np.ndarray
    availability: np.ndarray

    @property
    def data(self) -> list[list[np.ndarray | None]]:
        """Training data alias used by the fitting interfaces."""

        return self.train_data


def _canonical_name(name: str) -> str:
    aliases = {
        "homogeneous": "high_consensus",
        "continuous_heterogeneity": "systematic_heterogeneity",
    }
    return aliases.get(name, name)


def _default_lengths(
    name: str,
    n_sources: int,
    n_subjects: int,
) -> tuple[np.ndarray, np.ndarray]:
    if _canonical_name(name) == "unequal_length_missing":
        template = np.asarray([50, 28, 14, 7], dtype=float)
        multipliers = np.asarray([0.75, 1.0, 1.5])
        train = np.empty((n_sources, n_subjects), dtype=int)
        for source in range(n_sources):
            base = template[min(source, len(template) - 1)]
            for subject in range(n_subjects):
                train[source, subject] = max(
                    5, int(round(base * multipliers[subject % len(multipliers)]))
                )
    else:
        tiers = np.asarray([10, 35, 100], dtype=int)
        train = np.empty((n_sources, n_subjects), dtype=int)
        for source in range(n_sources):
            for subject in range(n_subjects):
                train[source, subject] = tiers[(source + subject) % len(tiers)]
    test = np.maximum(10, np.minimum(40, train // 2))
    return train, test


def _length_matrix(
    values: Sequence[int] | None,
    default: np.ndarray,
    n_sources: int,
    n_subjects: int,
) -> np.ndarray:
    if values is None:
        return default
    array = np.asarray(values, dtype=int)
    if array.shape == (n_sources,):
        array = np.repeat(array[:, None], n_subjects, axis=1)
    if array.shape != (n_sources, n_subjects) or np.any(array < 1):
        raise ValueError(
            "lengths must have shape (sources,) or (sources, subjects)"
        )
    return array


def _correspondence_truth(
    name: str, n_sources: int, n_clusters: int
) -> np.ndarray:
    """Construct identifiable but genuinely heterogeneous source mappings."""

    canonical = _canonical_name(name)
    matrices = np.zeros((n_sources, n_clusters, n_clusters), dtype=float)
    if canonical == "exact_homogeneous":
        matrices[:] = np.eye(n_clusters, dtype=float)
        return matrices

    if canonical == "high_consensus":
        diagonal = np.linspace(0.92, 0.80, n_sources)
        for source in range(n_sources):
            off = (1.0 - diagonal[source]) / (n_clusters - 1)
            matrices[source].fill(off)
            np.fill_diagonal(matrices[source], diagonal[source])
        return matrices

    if canonical == "reliability_heterogeneity":
        diagonal = np.linspace(0.88, 0.58, n_sources)
        for source in range(n_sources):
            off = (1.0 - diagonal[source]) / (n_clusters - 1)
            matrices[source].fill(off)
            np.fill_diagonal(matrices[source], diagonal[source])
        return matrices

    if canonical == "diag_gated_directional":
        # The data-generating correspondence exactly follows the proposed
        # diagonal-gated directional family.  Reliability varies by source,
        # while the off-diagonal destination is systematically non-uniform.
        reliability = np.linspace(0.85, 0.60, n_sources)
        for source in range(n_sources):
            for global_cluster in range(n_clusters):
                matrices[source, global_cluster, global_cluster] = reliability[
                    source
                ]
                off_clusters = [
                    cluster
                    for cluster in range(n_clusters)
                    if cluster != global_cluster
                ]
                if len(off_clusters) == 1:
                    matrices[source, global_cluster, off_clusters[0]] = (
                        1.0 - reliability[source]
                    )
                    continue
                preferred = off_clusters[
                    (source + global_cluster) % len(off_clusters)
                ]
                for cluster in off_clusters:
                    direction = 0.85 if cluster == preferred else 0.15 / (
                        len(off_clusters) - 1
                    )
                    matrices[source, global_cluster, cluster] = (
                        (1.0 - reliability[source]) * direction
                    )
        return matrices

    severities = np.linspace(0.14, 0.46, n_sources)
    for source in range(n_sources):
        for global_cluster in range(n_clusters):
            modulation = 0.85 + 0.30 * (
                (global_cluster + source) % n_clusters
            ) / max(n_clusters - 1, 1)
            off_mass = min(0.48, severities[source] * modulation)
            diagonal = 1.0 - off_mass
            matrices[source, global_cluster, global_cluster] = diagonal
            off_clusters = [
                cluster for cluster in range(n_clusters) if cluster != global_cluster
            ]
            preferred = off_clusters[(global_cluster + source) % len(off_clusters)]
            if len(off_clusters) == 1:
                matrices[source, global_cluster, preferred] = off_mass
            else:
                matrices[source, global_cluster, preferred] = 0.72 * off_mass
                remainder = 0.28 * off_mass / (len(off_clusters) - 1)
                for cluster in off_clusters:
                    if cluster != preferred:
                        matrices[source, global_cluster, cluster] = remainder
    return matrices


def matched_correspondence_truth(
    truth: Literal["T0", "T1", "T2", "T3"],
    n_sources: int,
    n_clusters: int,
) -> np.ndarray:
    """Return the pre-specified nested-ablation correspondence truth.

    T1 reuses the released BCC-aligned reliability truth.  T3 reuses the
    released systematic-heterogeneity truth.  T2 is the intervening
    source-by-cluster adherence family: each source sees the same registered
    high/medium/low levels in a source-specific cyclic order, with exactly
    exchangeable off-diagonal destinations.
    """

    if truth == "T0":
        return _correspondence_truth(
            "exact_homogeneous", n_sources, n_clusters
        )
    if truth == "T1":
        return _correspondence_truth(
            "reliability_heterogeneity", n_sources, n_clusters
        )
    if truth == "T3":
        return _correspondence_truth(
            "systematic_heterogeneity", n_sources, n_clusters
        )
    if truth != "T2":
        raise ValueError("truth must be one of T0, T1, T2, T3")
    if n_sources < 1 or n_clusters < 2:
        raise ValueError("matched truth requires S >= 1 and K >= 2")
    # For K=3 these are the preregistered high/medium/low adherence values.
    levels = np.linspace(0.90, 0.54, n_clusters)
    matrices = np.empty((n_sources, n_clusters, n_clusters), dtype=float)
    for source in range(n_sources):
        source_levels = np.roll(levels, source % n_clusters)
        for global_cluster in range(n_clusters):
            diagonal = float(source_levels[global_cluster])
            matrices[source, global_cluster].fill(
                (1.0 - diagonal) / (n_clusters - 1)
            )
            matrices[source, global_cluster, global_cluster] = diagonal
    return matrices


def _source_discrepancy(name: str, n_sources: int) -> np.ndarray:
    if _canonical_name(name) == "exact_homogeneous":
        return np.zeros(n_sources, dtype=float)
    if _canonical_name(name) == "high_consensus":
        return np.linspace(0.05, 0.20, n_sources)
    if _canonical_name(name) == "diag_gated_directional":
        return np.linspace(0.10, 0.55, n_sources)
    return np.linspace(0.10, 0.75, n_sources)


def make_continuous_scenario(
    name: Literal[
        "high_consensus",
        "systematic_heterogeneity",
        "unequal_length_missing",
        "homogeneous",
        "continuous_heterogeneity",
        "reliability_heterogeneity",
        "diag_gated_directional",
        "exact_homogeneous",
    ],
    n_subjects: int = 24,
    n_sources: int = 4,
    n_clusters: int = 3,
    n_states: int = 2,
    dimension: int = 2,
    train_lengths: Sequence[int] | None = None,
    test_lengths: Sequence[int] | None = None,
    missing_rate: float | None = None,
    true_child_strength: float = 8.0,
    cluster_separation: float = 2.25,
    random_state: int = 0,
    correspondence_override: np.ndarray | None = None,
    scenario_label: str | None = None,
) -> ContinuousSimulationScenario:
    """Generate one correspondence-matrix train/test simulation replicate."""

    valid_names = {
        "high_consensus",
        "systematic_heterogeneity",
        "unequal_length_missing",
        "homogeneous",
        "continuous_heterogeneity",
        "reliability_heterogeneity",
        "diag_gated_directional",
        "exact_homogeneous",
    }
    if name not in valid_names:
        raise ValueError(f"name must be one of {sorted(valid_names)}")
    canonical_name = _canonical_name(name)
    if n_subjects < n_clusters or n_sources < 1 or n_clusters < 2:
        raise ValueError("scenario dimensions are invalid")
    rng = np.random.default_rng(random_state)

    if true_child_strength <= 0.0:
        raise ValueError("true_child_strength must be positive")
    default_train, default_test = _default_lengths(
        canonical_name, n_sources, n_subjects
    )
    train_lengths_array = _length_matrix(
        train_lengths, default_train, n_sources, n_subjects
    )
    test_lengths_array = _length_matrix(
        test_lengths, default_test, n_sources, n_subjects
    )
    length_groups = np.full((n_sources, n_subjects), "long", dtype="<U6")
    length_groups[train_lengths_array <= 50] = "medium"
    length_groups[train_lengths_array <= 15] = "short"
    if missing_rate is None:
        missing_rate = 0.20 if canonical_name == "unequal_length_missing" else 0.0
    if not 0.0 <= missing_rate < 1.0:
        raise ValueError("missing_rate must lie in [0, 1)")

    global_models = [
        make_cluster_hmm(
            cluster,
            n_states,
            dimension,
            rng,
            cluster_separation=cluster_separation,
        )
        for cluster in range(n_clusters)
    ]
    discrepancy = _source_discrepancy(canonical_name, n_sources)
    source_models: list[list[GaussianHMM]] = []
    for source in range(n_sources):
        angle = 2.0 * np.pi * source / max(n_sources, 1)
        direction = np.zeros(dimension)
        direction[0] = np.cos(angle)
        if dimension > 1:
            direction[1] = np.sin(angle)
        severity = float(discrepancy[source])
        source_models.append(
            [
                perturb_hmm(
                    global_models[cluster],
                    rng,
                    transition_scale=0.02 + 0.28 * severity,
                    mean_scale=0.05 + 0.80 * severity,
                    covariance_scale=0.05 + 0.45 * severity,
                    mean_shift=1.20 * severity * direction,
                )
                for cluster in range(n_clusters)
            ]
        )

    global_labels = np.arange(n_subjects, dtype=int) % n_clusters
    rng.shuffle(global_labels)
    if correspondence_override is None:
        true_correspondence = _correspondence_truth(
            canonical_name, n_sources, n_clusters
        )
    else:
        true_correspondence = np.asarray(
            correspondence_override, dtype=float
        ).copy()
        expected_shape = (n_sources, n_clusters, n_clusters)
        if true_correspondence.shape != expected_shape:
            raise ValueError(
                f"correspondence_override must have shape {expected_shape}"
            )
        if np.any(true_correspondence < 0.0) or not np.allclose(
            true_correspondence.sum(axis=2), 1.0
        ):
            raise ValueError(
                "correspondence_override must be nonnegative and row stochastic"
            )
    true_diagonal = np.diagonal(true_correspondence, axis1=1, axis2=2)
    true_transfer_weights = np.empty((n_sources, n_subjects), dtype=float)

    source_labels = np.empty((n_sources, n_subjects), dtype=int)
    for source in range(n_sources):
        for subject in range(n_subjects):
            global_cluster = global_labels[subject]
            probabilities = true_correspondence[source, global_cluster]
            true_transfer_weights[source, subject] = true_diagonal[
                source, global_cluster
            ]
            source_labels[source, subject] = int(rng.choice(n_clusters, p=probabilities))

    availability = rng.random((n_sources, n_subjects)) >= missing_rate
    for subject in range(n_subjects):
        if not np.any(availability[:, subject]):
            availability[int(rng.integers(n_sources)), subject] = True

    child_models: list[list[GaussianHMM]] = []
    for source in range(n_sources):
        source_children = []
        for subject in range(n_subjects):
            source_children.append(
                sample_child_hmm(
                    source_models[source][source_labels[source, subject]],
                    true_child_strength,
                    rng,
                )
            )
        child_models.append(source_children)

    train_data: list[list[np.ndarray | None]] = []
    test_data: list[list[np.ndarray | None]] = []
    for source in range(n_sources):
        source_train: list[np.ndarray | None] = []
        source_test: list[np.ndarray | None] = []
        for subject in range(n_subjects):
            if not availability[source, subject]:
                source_train.append(None)
                source_test.append(None)
                continue
            model = child_models[source][subject]
            train_sequence, _ = generate_hmm_sequence(
                model, int(train_lengths_array[source, subject]), rng
            )
            test_sequence, _ = generate_hmm_sequence(
                model, int(test_lengths_array[source, subject]), rng
            )
            source_train.append(train_sequence)
            source_test.append(test_sequence)
        train_data.append(source_train)
        test_data.append(source_test)

    return ContinuousSimulationScenario(
        name=scenario_label or canonical_name,
        train_data=train_data,
        test_data=test_data,
        global_labels=global_labels,
        source_labels=source_labels,
        global_models=global_models,
        source_models=source_models,
        child_models=child_models,
        train_lengths=train_lengths_array,
        test_lengths=test_lengths_array,
        length_groups=length_groups,
        true_child_strength=float(true_child_strength),
        true_correspondence_matrices=true_correspondence,
        true_diagonal_probabilities=true_diagonal,
        true_transfer_weights=true_transfer_weights,
        source_discrepancy=discrepancy,
        availability=availability,
    )
