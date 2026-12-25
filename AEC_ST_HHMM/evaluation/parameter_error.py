"""State- and cluster-aligned Gaussian HMM parameter recovery errors."""

from __future__ import annotations

from itertools import permutations
from typing import Sequence

import numpy as np

from ..model.hmm_update import GaussianHMM
from ..model.negative_transfer import best_state_permutation, reorder_hmm


def hmm_parameter_error(estimate: GaussianHMM, truth: GaussianHMM) -> dict[str, float]:
    """Return normalized component errors after hidden-state matching."""

    order = best_state_permutation(truth, estimate)
    aligned = reorder_hmm(estimate, order)
    initial = float(np.linalg.norm(aligned.initial - truth.initial))
    transition = float(
        np.linalg.norm(aligned.transition - truth.transition)
        / max(np.linalg.norm(truth.transition), 1e-12)
    )
    mean = float(
        np.linalg.norm(aligned.means - truth.means)
        / max(np.linalg.norm(truth.means), 1.0)
    )
    covariance = float(
        np.linalg.norm(aligned.covariances - truth.covariances)
        / max(np.linalg.norm(truth.covariances), 1e-12)
    )
    return {
        "initial": initial,
        "transition": transition,
        "mean": mean,
        "covariance": covariance,
        "total": initial + transition + mean + covariance,
    }


def match_hmm_collections(
    estimates: Sequence[GaussianHMM],
    truths: Sequence[GaussianHMM],
) -> dict[str, object]:
    """Match mixture components and report mean parameter errors."""

    if len(estimates) != len(truths) or not estimates:
        raise ValueError("estimate and truth collections must have equal nonzero length")
    count = len(truths)
    cost = np.empty((count, count))
    details: list[list[dict[str, float]]] = []
    for truth in truths:
        row = [hmm_parameter_error(estimate, truth) for estimate in estimates]
        details.append(row)
    for truth_index in range(count):
        for estimate_index in range(count):
            cost[truth_index, estimate_index] = details[truth_index][estimate_index]["total"]
    if count <= 8:
        order = min(
            permutations(range(count)),
            key=lambda candidate: sum(cost[index, candidate[index]] for index in range(count)),
        )
    else:
        remaining = set(range(count))
        selected = []
        for truth_index in range(count):
            choice = min(remaining, key=lambda item: cost[truth_index, item])
            selected.append(choice)
            remaining.remove(choice)
        order = tuple(selected)
    matched = [details[index][order[index]] for index in range(count)]
    means = {
        key: float(np.mean([item[key] for item in matched]))
        for key in ("initial", "transition", "mean", "covariance", "total")
    }
    return {"matching": tuple(order), "mean_error": means, "per_component": matched}
