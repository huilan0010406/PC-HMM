"""The homogeneous, mixed-availability, and negative-transfer scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from ..model.hmm_update import GaussianHMM
from .generate_hmm_data import generate_hmm_sequence, make_cluster_hmm, perturb_hmm


@dataclass
class SimulationScenario:
    name: str
    data: list[list[np.ndarray | None]]
    global_labels: np.ndarray
    source_labels: np.ndarray
    global_models: list[GaussianHMM]
    source_models: list[list[GaussianHMM]]
    sequence_lengths: np.ndarray
    negative_sources: np.ndarray


def make_scenario(
    name: Literal["homogeneous", "mixed_length", "negative_transfer"],
    n_subjects: int = 32,
    n_sources: int = 4,
    n_clusters: int = 2,
    n_states: int = 2,
    dimension: int = 2,
    lengths: Sequence[int] | None = None,
    missing_rate: float = 0.0,
    random_state: int = 0,
) -> SimulationScenario:
    """Generate one of the three experiments in the implementation spec."""

    if name not in {"homogeneous", "mixed_length", "negative_transfer"}:
        raise ValueError("unknown scenario")
    if n_subjects < n_clusters or n_sources < 1:
        raise ValueError("scenario sizes are invalid")
    if not 0.0 <= missing_rate < 1.0:
        raise ValueError("missing_rate must lie in [0, 1)")
    rng = np.random.default_rng(random_state)
    if lengths is None:
        if name == "mixed_length":
            standard = [500, 200, 50, 20]
            lengths_array = np.asarray(
                [standard[min(source, len(standard) - 1)] for source in range(n_sources)]
            )
        else:
            lengths_array = np.full(n_sources, 80, dtype=int)
    else:
        lengths_array = np.asarray(lengths, dtype=int)
        if lengths_array.shape != (n_sources,) or np.any(lengths_array < 1):
            raise ValueError("lengths must contain one positive length per source")

    global_models = [
        make_cluster_hmm(cluster, n_states, dimension, rng)
        for cluster in range(n_clusters)
    ]
    global_labels = np.arange(n_subjects, dtype=int) % n_clusters
    rng.shuffle(global_labels)
    source_labels = np.repeat(global_labels[None, :], n_sources, axis=0)
    negative_sources = np.zeros(n_sources, dtype=bool)
    if name == "negative_transfer":
        negative_sources[n_sources // 2 :] = True
        for source in np.flatnonzero(negative_sources):
            source_labels[source] = rng.integers(0, n_clusters, size=n_subjects)

    source_models: list[list[GaussianHMM]] = []
    for source in range(n_sources):
        cluster_models: list[GaussianHMM] = []
        for cluster in range(n_clusters):
            if negative_sources[source]:
                shift = np.full(dimension, 3.5 + 1.5 * source)
                cluster_models.append(
                    perturb_hmm(
                        global_models[cluster],
                        rng,
                        transition_scale=0.35,
                        mean_scale=0.8,
                        covariance_scale=0.5,
                        mean_shift=shift,
                    )
                )
            else:
                cluster_models.append(perturb_hmm(global_models[cluster], rng))
        source_models.append(cluster_models)

    data: list[list[np.ndarray | None]] = []
    for source in range(n_sources):
        source_data: list[np.ndarray | None] = []
        for subject in range(n_subjects):
            if rng.random() < missing_rate:
                source_data.append(None)
                continue
            sequence, _ = generate_hmm_sequence(
                source_models[source][source_labels[source, subject]],
                int(lengths_array[source]),
                rng,
            )
            source_data.append(sequence)
        data.append(source_data)

    # Guarantee that no subject is missing from every source.
    for subject in range(n_subjects):
        if all(data[source][subject] is None for source in range(n_sources)):
            source = int(rng.integers(n_sources))
            sequence, _ = generate_hmm_sequence(
                source_models[source][source_labels[source, subject]],
                int(lengths_array[source]),
                rng,
            )
            data[source][subject] = sequence

    return SimulationScenario(
        name=name,
        data=data,
        global_labels=global_labels,
        source_labels=source_labels,
        global_models=global_models,
        source_models=source_models,
        sequence_lengths=lengths_array,
        negative_sources=negative_sources,
    )
