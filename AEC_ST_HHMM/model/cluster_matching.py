"""Independent source initialization and cross-source cluster matching."""

from __future__ import annotations

from itertools import permutations, product
from math import factorial
from typing import Sequence

import numpy as np

from .hmm_update import GaussianHMM
from .negative_transfer import compute_negative_transfer


_EPS = 1e-12


def cell_temporal_features(trials: Sequence[np.ndarray]) -> np.ndarray:
    """Return mean, scale, lag-one product, and difference scale per dimension."""

    if not trials:
        raise ValueError("at least one trial is required")
    arrays = [np.asarray(trial, dtype=float) for trial in trials]
    pooled = np.concatenate(arrays, axis=0)
    mean = pooled.mean(axis=0)
    scale = pooled.std(axis=0)
    lag_products = []
    differences = []
    for array in arrays:
        centered = array - mean
        if array.shape[0] > 1:
            lag_products.append(np.mean(centered[:-1] * centered[1:], axis=0))
            differences.append(np.diff(array, axis=0))
    lag = (
        np.mean(np.vstack(lag_products), axis=0)
        if lag_products
        else np.zeros(pooled.shape[1])
    )
    difference_scale = (
        np.concatenate(differences, axis=0).std(axis=0)
        if differences
        else np.zeros(pooled.shape[1])
    )
    return np.concatenate((mean, scale, lag, difference_scale))


def soft_kmeans_allocations(
    features: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
    max_iter: int = 60,
    n_init: int = 12,
    feature_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Dependency-free k-means++ followed by distance-based soft allocation."""

    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or values.shape[0] < n_clusters:
        raise ValueError("features must contain at least n_clusters rows")
    location = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    values = (values - location) / scale
    if feature_weights is not None:
        feature_weights = np.asarray(feature_weights, dtype=float)
        if feature_weights.shape != (values.shape[1],) or np.any(feature_weights <= 0.0):
            raise ValueError("feature_weights must contain one positive value per column")
        values = values * feature_weights[None, :]

    if n_init < 1:
        raise ValueError("n_init must be positive")
    best_centers = None
    best_loss = np.inf
    for _ in range(n_init):
        first = int(rng.integers(values.shape[0]))
        centers = [values[first]]
        distances = np.sum((values - centers[0]) ** 2, axis=1)
        for _ in range(1, n_clusters):
            if distances.sum() <= _EPS:
                index = int(rng.integers(values.shape[0]))
            else:
                index = int(rng.choice(values.shape[0], p=distances / distances.sum()))
            centers.append(values[index])
            distances = np.minimum(
                distances, np.sum((values - centers[-1]) ** 2, axis=1)
            )
        centers_array = np.asarray(centers, dtype=float)

        for _ in range(max_iter):
            squared = np.sum(
                (values[:, None, :] - centers_array[None, :, :]) ** 2, axis=2
            )
            labels = np.argmin(squared, axis=1)
            previous = centers_array.copy()
            for cluster in range(n_clusters):
                members = values[labels == cluster]
                if members.size:
                    centers_array[cluster] = members.mean(axis=0)
            if np.max(np.abs(previous - centers_array)) < 1e-8:
                break
        squared = np.sum(
            (values[:, None, :] - centers_array[None, :, :]) ** 2, axis=2
        )
        loss = float(np.sum(np.min(squared, axis=1)))
        if loss < best_loss:
            best_loss = loss
            best_centers = centers_array.copy()

    if best_centers is None:
        raise RuntimeError("k-means initialization failed")
    centers_array = best_centers

    squared = np.sum(
        (values[:, None, :] - centers_array[None, :, :]) ** 2, axis=2
    )
    nearest = np.min(squared, axis=1)
    positive_nearest = nearest[nearest > 1e-10]
    if positive_nearest.size:
        temperature = float(np.median(positive_nearest))
    else:
        positive = squared[squared > 1e-10]
        temperature = 0.1 * float(np.median(positive)) if positive.size else 1.0
    logits = -squared / max(temperature, 1e-8)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def soft_diagonal_gmm_allocations(
    features: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
    max_iter: int = 100,
    n_init: int = 16,
    variance_floor: float = 0.15,
    feature_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Fit a regularized diagonal Gaussian mixture to cell summaries.

    The unequal component variances are useful when child-HMM random effects
    make cell summaries heteroscedastic.  A variance floor and weak mixture
    weight smoothing keep the small-source initialization well posed.
    """

    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or values.shape[0] < n_clusters:
        raise ValueError("features must contain at least n_clusters rows")
    if max_iter < 1 or n_init < 1 or variance_floor <= 0.0:
        raise ValueError("GMM iteration counts and variance floor must be positive")
    scale = values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    values = (values - values.mean(axis=0)) / scale
    dimensions = values.shape[1]
    if feature_weights is None:
        dimension_weights = np.ones(dimensions)
    else:
        dimension_weights = np.asarray(feature_weights, dtype=float)
        if dimension_weights.shape != (dimensions,) or np.any(
            dimension_weights <= 0.0
        ):
            raise ValueError(
                "feature_weights must contain one positive value per column"
            )
        dimension_weights = dimension_weights / np.mean(dimension_weights)

    best_score = float("-inf")
    best_responsibilities = None
    for _ in range(n_init):
        responsibilities = soft_kmeans_allocations(
            values,
            n_clusters,
            rng,
            n_init=1,
        )
        for _ in range(max_iter):
            previous = responsibilities.copy()
            counts = responsibilities.sum(axis=0) + 0.5
            mixture = counts / counts.sum()
            means = (responsibilities.T @ values) / np.maximum(
                responsibilities.sum(axis=0)[:, None], _EPS
            )
            centered = values[:, None, :] - means[None, :, :]
            variances = np.sum(
                responsibilities[:, :, None] * centered**2, axis=0
            ) / np.maximum(responsibilities.sum(axis=0)[:, None], _EPS)
            variances = np.maximum(variances, variance_floor)
            log_density = -0.5 * np.sum(
                dimension_weights[None, None, :]
                * (
                    np.log(2.0 * np.pi * variances)[None, :, :]
                    + centered**2 / variances[None, :, :]
                ),
                axis=2,
            )
            logits = np.log(np.maximum(mixture, _EPS))[None, :] + log_density
            logits -= logits.max(axis=1, keepdims=True)
            responsibilities = np.exp(logits)
            responsibilities /= responsibilities.sum(axis=1, keepdims=True)
            if np.max(np.abs(responsibilities - previous)) < 1e-7:
                break
        score = float(
            np.sum(
                np.log(np.maximum(np.sum(np.exp(logits), axis=1), _EPS))
                + np.max(
                    np.log(np.maximum(mixture, _EPS))[None, :] + log_density,
                    axis=1,
                )
            )
        )
        if score > best_score:
            best_score = score
            best_responsibilities = responsibilities.copy()
    if best_responsibilities is None:
        raise RuntimeError("diagonal GMM initialization failed")
    return best_responsibilities


def coassociation_consensus_allocations(
    source_responsibilities: np.ndarray,
    availability: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a label-invariant spectral consensus of source partitions.

    Pairwise soft co-clustering probabilities are averaged over sources. The
    spectral partition is subsequently named in the already aligned source
    coordinate; simulation truth and HMM parameter distances are not used.
    """

    responsibilities = np.asarray(source_responsibilities, dtype=float)
    observed = np.asarray(availability, dtype=bool)
    sources, subjects, clusters = responsibilities.shape
    if clusters != n_clusters or observed.shape != (sources, subjects):
        raise ValueError("source responsibilities and availability are inconsistent")
    affinity = np.zeros((subjects, subjects), dtype=float)
    pair_counts = np.zeros((subjects, subjects), dtype=float)
    for source in range(sources):
        indices = np.flatnonzero(observed[source])
        if indices.size == 0:
            continue
        block = responsibilities[source, indices]
        affinity[np.ix_(indices, indices)] += block @ block.T
        pair_counts[np.ix_(indices, indices)] += 1.0
    affinity = np.divide(
        affinity,
        pair_counts,
        out=np.zeros_like(affinity),
        where=pair_counts > 0.0,
    )
    np.fill_diagonal(affinity, 1.0)
    degree = np.maximum(affinity.sum(axis=1), _EPS)
    normalized = affinity / np.sqrt(degree[:, None] * degree[None, :])
    eigenvalues, eigenvectors = np.linalg.eigh(normalized)
    embedding = eigenvectors[:, np.argsort(eigenvalues)[-n_clusters:]]
    embedding /= np.maximum(
        np.linalg.norm(embedding, axis=1, keepdims=True), _EPS
    )
    spectral = soft_kmeans_allocations(
        embedding,
        n_clusters,
        rng,
        n_init=20,
    )
    mean_source = np.zeros_like(spectral)
    for subject in range(subjects):
        subject_sources = np.flatnonzero(observed[:, subject])
        mean_source[subject] = np.mean(
            responsibilities[subject_sources, subject], axis=0
        )
    order = best_responsibility_permutation(mean_source, spectral)
    return spectral[:, list(order)]


def best_cluster_permutation(
    reference_models: Sequence[GaussianHMM],
    candidate_models: Sequence[GaussianHMM],
) -> tuple[int, ...]:
    """Return candidate cluster indices ordered to match the reference."""

    if len(reference_models) != len(candidate_models) or not reference_models:
        raise ValueError("model collections must have the same positive length")
    clusters = len(reference_models)
    cost = np.empty((clusters, clusters), dtype=float)
    for reference in range(clusters):
        for candidate in range(clusters):
            cost[reference, candidate] = compute_negative_transfer(
                candidate_models[candidate], reference_models[reference]
            )
    if clusters <= 8:
        return min(
            permutations(range(clusters)),
            key=lambda order: sum(cost[index, order[index]] for index in range(clusters)),
        )
    remaining = set(range(clusters))
    order = []
    for reference in range(clusters):
        chosen = min(remaining, key=lambda candidate: cost[reference, candidate])
        order.append(chosen)
        remaining.remove(chosen)
    return tuple(order)


def best_responsibility_permutation(
    reference_responsibilities: np.ndarray,
    candidate_responsibilities: np.ndarray,
) -> tuple[int, ...]:
    """Match source clusters by soft co-membership of shared subjects.

    Rows whose responsibilities sum to zero are missing cells.  Cosine overlap
    is invariant to the number of available subjects and does not assume that
    different sources share the same HMM emission scale.
    """

    reference = np.asarray(reference_responsibilities, dtype=float)
    candidate = np.asarray(candidate_responsibilities, dtype=float)
    if reference.ndim != 2 or reference.shape != candidate.shape:
        raise ValueError("responsibility matrices must have the same 2-D shape")
    clusters = reference.shape[1]
    observed = (reference.sum(axis=1) > _EPS) & (candidate.sum(axis=1) > _EPS)
    if np.count_nonzero(observed) < clusters:
        raise ValueError("too few shared subjects for responsibility matching")
    cost = _responsibility_cost_matrix(reference[observed], candidate[observed])
    if clusters <= 8:
        return min(
            permutations(range(clusters)),
            key=lambda order: sum(cost[index, order[index]] for index in range(clusters)),
        )
    remaining = set(range(clusters))
    order = []
    for first in range(clusters):
        chosen = min(remaining, key=lambda second: cost[first, second])
        order.append(chosen)
        remaining.remove(chosen)
    return tuple(order)


def _responsibility_cost_matrix(
    reference: np.ndarray,
    candidate: np.ndarray,
) -> np.ndarray:
    """Pairwise cosine-mismatch matrix for two fully observed row blocks."""

    clusters = reference.shape[1]
    cost = np.empty((clusters, clusters), dtype=float)
    for first in range(clusters):
        left = reference[:, first]
        left_norm = float(np.linalg.norm(left))
        for second in range(clusters):
            right = candidate[:, second]
            denominator = left_norm * float(np.linalg.norm(right))
            similarity = (
                float(np.dot(left, right)) / denominator
                if denominator > _EPS
                else 0.0
            )
            cost[first, second] = 1.0 - similarity
    return cost


def matched_responsibility_cost(
    reference_responsibilities: np.ndarray,
    candidate_responsibilities: np.ndarray,
) -> float:
    """Optimal soft co-membership mismatch for a pair of sources."""

    order = best_responsibility_permutation(
        reference_responsibilities, candidate_responsibilities
    )
    reference = np.asarray(reference_responsibilities, dtype=float)
    candidate = np.asarray(candidate_responsibilities, dtype=float)
    observed = (reference.sum(axis=1) > _EPS) & (candidate.sum(axis=1) > _EPS)
    value = 0.0
    for first, second in enumerate(order):
        left = reference[observed, first]
        right = candidate[observed, second]
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        similarity = float(np.dot(left, right)) / denominator if denominator > _EPS else 0.0
        value += 1.0 - similarity
    return value


def joint_responsibility_alignment(
    source_responsibilities: np.ndarray,
    *,
    exact_search_limit: int = 100_000,
) -> tuple[int, list[tuple[int, ...]]]:
    """Jointly align all sources by minimizing every pairwise mismatch.

    One medoid source is fixed to the identity because cluster names are
    arbitrary.  Small problems are solved exactly; larger problems use
    deterministic coordinate descent from the medoid alignment.
    """

    responsibilities = np.asarray(source_responsibilities, dtype=float)
    if responsibilities.ndim != 3:
        raise ValueError("source_responsibilities must be a 3-D array")
    sources, _, clusters = responsibilities.shape
    if sources < 1 or clusters < 1:
        raise ValueError("alignment dimensions must be positive")
    if clusters > 8:
        raise ValueError("joint exact matching is limited to at most eight clusters")

    pair_cost: dict[tuple[int, int], np.ndarray] = {}
    pair_minimum = np.zeros((sources, sources))
    all_orders = list(permutations(range(clusters)))
    for first in range(sources):
        for second in range(first + 1, sources):
            left = responsibilities[first]
            right = responsibilities[second]
            observed = (left.sum(axis=1) > _EPS) & (right.sum(axis=1) > _EPS)
            if np.count_nonzero(observed) < clusters:
                raise ValueError("too few shared subjects for joint matching")
            matrix = _responsibility_cost_matrix(left[observed], right[observed])
            pair_cost[first, second] = matrix
            pair_minimum[first, second] = min(
                sum(matrix[index, order[index]] for index in range(clusters))
                for order in all_orders
            )
            pair_minimum[second, first] = pair_minimum[first, second]
    reference = int(np.argmin(pair_minimum.sum(axis=1)))
    identity = tuple(range(clusters))

    def total_cost(orders: Sequence[tuple[int, ...]]) -> float:
        value = 0.0
        for first in range(sources):
            for second in range(first + 1, sources):
                matrix = pair_cost[first, second]
                value += sum(
                    matrix[orders[first][cluster], orders[second][cluster]]
                    for cluster in range(clusters)
                )
        return float(value)

    search_size = factorial(clusters) ** max(0, sources - 1)
    if search_size <= exact_search_limit:
        free_sources = [source for source in range(sources) if source != reference]
        best_orders = None
        best_value = np.inf
        for choices in product(all_orders, repeat=len(free_sources)):
            orders = [identity for _ in range(sources)]
            for source, order in zip(free_sources, choices):
                orders[source] = order
            value = total_cost(orders)
            if value < best_value:
                best_value = value
                best_orders = list(orders)
        if best_orders is None:
            raise RuntimeError("joint cluster alignment failed")
        return reference, best_orders

    orders = [identity for _ in range(sources)]
    for source in range(sources):
        if source != reference:
            orders[source] = best_responsibility_permutation(
                responsibilities[reference], responsibilities[source]
            )
    for _ in range(20):
        changed = False
        for source in range(sources):
            if source == reference:
                continue
            current = orders[source]
            chosen = min(
                all_orders,
                key=lambda order: total_cost(
                    [order if index == source else value for index, value in enumerate(orders)]
                ),
            )
            if chosen != current:
                orders[source] = chosen
                changed = True
        if not changed:
            break
    return reference, orders


def matched_collection_cost(
    reference_models: Sequence[GaussianHMM],
    candidate_models: Sequence[GaussianHMM],
) -> float:
    order = best_cluster_permutation(reference_models, candidate_models)
    return float(
        sum(
            compute_negative_transfer(candidate_models[order[index]], reference)
            for index, reference in enumerate(reference_models)
        )
    )


def select_reference_source(
    source_models: Sequence[Sequence[GaussianHMM]],
) -> int:
    """Choose the HMM-collection medoid under optimal cluster matching."""

    if not source_models:
        raise ValueError("at least one source model collection is required")
    totals = np.zeros(len(source_models))
    for first in range(len(source_models)):
        for second in range(first + 1, len(source_models)):
            forward = matched_collection_cost(source_models[first], source_models[second])
            backward = matched_collection_cost(source_models[second], source_models[first])
            distance = 0.5 * (forward + backward)
            totals[first] += distance
            totals[second] += distance
    return int(np.argmin(totals))


def align_source_collections(
    source_models: list[list[GaussianHMM]],
    source_responsibilities: np.ndarray,
    *,
    method: str = "responsibility",
) -> tuple[list[list[GaussianHMM]], np.ndarray, int, list[tuple[int, ...]]]:
    """Align source-cluster indices using co-membership or HMM prototypes.

    Responsibility alignment assumes approximate same-subject agreement and is
    most suitable near complete consensus. Prototype alignment uses an HMM
    collection medoid and is more robust when genuine source-label deviations
    make same-subject co-membership misleading.
    """

    if len(source_models) != source_responsibilities.shape[0]:
        raise ValueError("one responsibility matrix is required per source")
    if method not in {"responsibility", "prototype"}:
        raise ValueError("method must be 'responsibility' or 'prototype'")
    if method == "prototype":
        reference = select_reference_source(source_models)
        joint_orders = [
            best_cluster_permutation(source_models[reference], models)
            for models in source_models
        ]
        usable = True
    else:
        try:
            reference, joint_orders = joint_responsibility_alignment(
                source_responsibilities
            )
            usable = True
        except ValueError:
            reference = select_reference_source(source_models)
            joint_orders = []
            usable = False
    aligned_models: list[list[GaussianHMM]] = []
    aligned_responsibilities = np.asarray(source_responsibilities, dtype=float).copy()
    orders: list[tuple[int, ...]] = []
    for source, models in enumerate(source_models):
        if usable:
            order = joint_orders[source]
        else:
            order = best_cluster_permutation(source_models[reference], models)
        orders.append(order)
        aligned_models.append([models[index].copy() for index in order])
        aligned_responsibilities[source] = aligned_responsibilities[source][:, order]
    return aligned_models, aligned_responsibilities, reference, orders
