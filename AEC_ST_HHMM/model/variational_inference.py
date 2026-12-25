"""Structured variational inference for the Version-6 AEC-ST-HHMM.

There is deliberately no cross-source global HMM in the likelihood.  Global
consensus lives in ``G_i`` and is linked to each ``Z_is`` by a learned source
correspondence factor. The default factor is diagonal-gated directional;
Full-C and symmetric factors are retained comparisons. Source-cluster parent HMMs define prototypes, while
subject-source child HMMs are the only models that generate observations.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import permutations, product
from math import factorial
from typing import TYPE_CHECKING

import numpy as np

from .forward_backward import logsumexp
from .diag_gated_correspondence import DiagGatedDirectionalPosterior
from .hmm_update import GaussianHMM
from .negative_transfer import best_state_permutation, compute_negative_transfer, reorder_hmm
from .nested_correspondence import (
    CorrespondenceModel,
    build_nested_correspondence,
)
from .state_agreement import compute_state_agreement
from .variational_hmm import (
    BayesianGaussianHMM,
    LocalChildFit,
    _digamma,
    _dirichlet_kl,
    child_prior_from_parent,
    collect_statistics,
    fit_local_child,
    kl_divergence,
    parent_update,
    posterior_from_model,
    variational_forward_backward,
)
from .variational_correspondence import (
    correspondence_mean,
    correspondence_prior,
    correspondence_variance,
    expected_cell_diagonal,
    expected_log_correspondence,
    fixed_or_posterior_mean,
    initial_joint_responsibilities,
    leave_one_out_expected_log_correspondence,
    update_correspondence_dirichlet,
    update_hierarchical_correspondence_dirichlet,
)

if TYPE_CHECKING:
    from .inference import AECSTHHMMConfig, AECSTHHMMResult


_EPS = 1e-12


def _hash_array_collection(values: object) -> str:
    """Stable SHA-256 over nested numeric state used for fairness audits."""

    digest = hashlib.sha256()

    def visit(value: object) -> None:
        if value is None:
            digest.update(b"none")
            return
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(b"array")
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(array.tobytes())
            return
        if isinstance(value, (list, tuple)):
            digest.update(f"sequence:{len(value)}".encode("ascii"))
            for item in value:
                visit(item)
            return
        if isinstance(value, (int, float, bool, str)):
            digest.update(repr(value).encode("utf-8"))
            return
        for attribute in (
            "initial_alpha",
            "transition_alpha",
            "mean",
            "beta",
            "wishart_scale",
            "degrees",
        ):
            if hasattr(value, attribute):
                digest.update(attribute.encode("ascii"))
                visit(getattr(value, attribute))
        if hasattr(value, "posterior"):
            digest.update(b"posterior")
            visit(getattr(value, "posterior"))

    visit(values)
    return digest.hexdigest()


def _softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values - float(np.max(values))
    probabilities = np.exp(values)
    return probabilities / probabilities.sum()


def _symmetric_adherence_prior(
    n_sources: int, strength: float, mean: float
) -> np.ndarray:
    prior = np.empty((n_sources, 2), dtype=float)
    prior[:, 0] = strength * mean
    prior[:, 1] = strength * (1.0 - mean)
    return prior


def _update_symmetric_adherence(
    prior: np.ndarray, joint: np.ndarray, availability: np.ndarray
) -> np.ndarray:
    counts = np.where(availability[:, :, None, None], joint, 0.0).sum(axis=1)
    posterior = prior.copy()
    for source in range(counts.shape[0]):
        diagonal = float(np.trace(counts[source]))
        posterior[source, 0] += diagonal
        posterior[source, 1] += float(counts[source].sum() - diagonal)
    return posterior


def _symmetric_expected_log_correspondence(
    posterior: np.ndarray, availability: np.ndarray, n_clusters: int
) -> np.ndarray:
    output = np.zeros(
        (*availability.shape, n_clusters, n_clusters), dtype=float
    )
    log_diagonal = _digamma(posterior[:, 0]) - _digamma(
        posterior.sum(axis=1)
    )
    log_off = (
        _digamma(posterior[:, 1])
        - _digamma(posterior.sum(axis=1))
        - np.log(n_clusters - 1.0)
    )
    for source, subject in zip(*np.where(availability)):
        output[source, subject].fill(log_off[source])
        np.fill_diagonal(output[source, subject], log_diagonal[source])
    return output


def _symmetric_correspondence_mean(
    posterior: np.ndarray, n_clusters: int
) -> np.ndarray:
    rho = posterior[:, 0] / posterior.sum(axis=1)
    output = np.empty((posterior.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(posterior.shape[0]):
        output[source].fill((1.0 - rho[source]) / (n_clusters - 1))
        np.fill_diagonal(output[source], rho[source])
    return output


def _symmetric_correspondence_variance(
    posterior: np.ndarray, n_clusters: int
) -> np.ndarray:
    total = posterior.sum(axis=1)
    variance = posterior[:, 0] * posterior[:, 1] / (
        total**2 * (total + 1.0)
    )
    output = np.empty((posterior.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(posterior.shape[0]):
        output[source].fill(variance[source] / (n_clusters - 1) ** 2)
        np.fill_diagonal(output[source], variance[source])
    return output


def _symmetric_as_row_dirichlet(
    beta: np.ndarray, n_clusters: int
) -> np.ndarray:
    """Compatibility representation with the correct posterior mean."""

    output = np.empty((beta.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(beta.shape[0]):
        output[source].fill(beta[source, 1] / (n_clusters - 1))
        np.fill_diagonal(output[source], beta[source, 0])
    return output


def _structured_allocation_update(
    local_evidence: np.ndarray,
    allocation_log_probability: np.ndarray,
    cluster_alpha: np.ndarray,
    availability: np.ndarray,
    global_log_anchor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Update ``q_i(G_i, {Z_is})`` without imposing q(G)q(Z)."""

    n_sources, n_subjects, n_clusters = local_evidence.shape
    expected_log_cluster = _digamma(cluster_alpha) - _digamma(cluster_alpha.sum())
    q_global = np.empty((n_subjects, n_clusters))
    q_source = np.zeros((n_sources, n_subjects, n_clusters))
    joint = np.zeros((n_sources, n_subjects, n_clusters, n_clusters))
    allocation_bound = 0.0
    for subject in range(n_subjects):
        observed_sources = np.flatnonzero(availability[:, subject])
        conditional = {}
        global_logit = expected_log_cluster.copy()
        if global_log_anchor is not None:
            global_logit += global_log_anchor[subject]
        for source in observed_sources:
            cell = (
                allocation_log_probability[source, subject]
                + local_evidence[source, subject][None, :]
            )
            conditional[source] = cell
            global_logit += logsumexp(cell, axis=1)
        normalizer = float(logsumexp(global_logit))
        allocation_bound += normalizer
        q_global[subject] = np.exp(global_logit - normalizer)
        for source in observed_sources:
            cell = conditional[source]
            conditional_source = np.exp(
                cell - logsumexp(cell, axis=1)[:, None]
            )
            joint[source, subject] = q_global[subject, :, None] * conditional_source
            q_source[source, subject] = joint[source, subject].sum(axis=0)
    return q_global, q_source, joint, float(allocation_bound)


def _variational_alignment_search(
    local_evidence: np.ndarray,
    correspondence_alpha: np.ndarray,
    independent_alpha: np.ndarray,
    cluster_alpha: np.ndarray,
    availability: np.ndarray,
    reference_source: int,
    *,
    mode: str,
    exact_search_limit: int,
    coordinate_rounds: int,
    objective_slack: float,
) -> tuple[list[tuple[int, ...]], float]:
    """Choose cross-source cluster permutations by the current VI objective.

    Source ARI is invariant to a separate permutation within every source, but
    the consensus posterior is not.  Initial co-membership matching can be
    uncertain under heterogeneity or missingness, so this block re-evaluates
    the relative source label names after local child evidence is available.
    The reference source is fixed only to remove the arbitrary common global
    permutation.  No truth labels or simulation-only quantities are used.
    """

    evidence = np.asarray(local_evidence, dtype=float)
    n_sources, _, n_clusters = evidence.shape
    identity = tuple(range(n_clusters))
    identities = [identity for _ in range(n_sources)]
    if (
        coordinate_rounds <= 0
        or n_sources <= 1
        or n_clusters <= 1
        or mode == "none"
    ):
        return identities, 0.0
    if not 0 <= reference_source < n_sources:
        raise ValueError("reference_source is outside the source range")

    all_orders = list(permutations(range(n_clusters)))

    def score(orders: list[tuple[int, ...]]) -> float:
        candidate_evidence = evidence.copy()
        for source, order in enumerate(orders):
            candidate_evidence[source] = evidence[source][:, order]
        allocation = expected_log_correspondence(
            correspondence_alpha,
            availability,
            mode=mode,
            independent_alpha=independent_alpha,
        )
        return _structured_allocation_update(
            candidate_evidence,
            allocation,
            cluster_alpha,
            availability,
        )[3]

    base_score = score(identities)
    chosen_orders = list(identities)
    chosen_score = base_score
    free_sources = [
        source for source in range(n_sources) if source != reference_source
    ]
    search_size = factorial(n_clusters) ** len(free_sources)
    if search_size <= exact_search_limit:
        for choices in product(all_orders, repeat=len(free_sources)):
            orders = list(identities)
            for source, order in zip(free_sources, choices):
                orders[source] = order
            value = score(orders)
            if value > chosen_score + objective_slack:
                chosen_orders = orders
                chosen_score = value
        return chosen_orders, float(chosen_score - base_score)

    for _ in range(coordinate_rounds):
        changed = False
        for source in free_sources:
            source_order = chosen_orders[source]
            source_score = chosen_score
            for order in all_orders:
                candidate = list(chosen_orders)
                candidate[source] = order
                value = score(candidate)
                if value > source_score + objective_slack:
                    source_order = order
                    source_score = value
            if source_order != chosen_orders[source]:
                chosen_orders[source] = source_order
                chosen_score = source_score
                changed = True
        if not changed:
            break
    return chosen_orders, float(chosen_score - base_score)


def _apply_cluster_orders(
    orders: list[tuple[int, ...]],
    local_evidence: np.ndarray,
    source_alpha: np.ndarray,
    parents: list[list[BayesianGaussianHMM]],
    base_priors: list[list[BayesianGaussianHMM]],
    candidates: list[list[list[LocalChildFit | None]]],
    cumulative_orders: list[tuple[int, ...]],
) -> bool:
    """Apply a relative source-label permutation to every coupled VI block."""

    changed = False
    for source, order in enumerate(orders):
        identity = tuple(range(len(order)))
        if order == identity:
            continue
        changed = True
        local_evidence[source] = local_evidence[source][:, order]
        source_alpha[source] = source_alpha[source, list(order)]
        parents[source] = [parents[source][index] for index in order]
        base_priors[source] = [base_priors[source][index] for index in order]
        for subject in range(len(candidates[source])):
            candidates[source][subject] = [
                candidates[source][subject][index] for index in order
            ]
        previous = cumulative_orders[source]
        cumulative_orders[source] = tuple(previous[index] for index in order)
    return changed


def _local_child_updates(
    data: list[list[list[np.ndarray]]],
    availability: np.ndarray,
    parents: list[list[BayesianGaussianHMM]],
    config: "AECSTHHMMConfig",
) -> tuple[np.ndarray, list[list[list[LocalChildFit | None]]]]:
    n_sources, n_subjects = availability.shape
    local_evidence = np.zeros((n_sources, n_subjects, config.n_clusters))
    candidates: list[list[list[LocalChildFit | None]]] = [
        [[None for _ in range(config.n_clusters)] for _ in range(n_subjects)]
        for _ in range(n_sources)
    ]
    for source, subject in zip(*np.where(availability)):
        sequences = data[source][subject]
        for cluster in range(config.n_clusters):
            if config.use_child_hmms:
                prior = child_prior_from_parent(
                    parents[source][cluster],
                    config.child_parent_strength,
                    config.min_covar,
                )
                fitted = fit_local_child(
                    sequences,
                    prior,
                    config.local_variational_iterations,
                    config.min_covar,
                )
            else:
                statistics = collect_statistics(sequences, parents[source][cluster])
                fitted = LocalChildFit(
                    posterior=parents[source][cluster].copy(),
                    statistics=statistics,
                    evidence_lower_bound=statistics.weighted_log_likelihood,
                    initial_data_weight=0.0,
                    transition_data_weight=np.zeros(config.n_states),
                    emission_data_weight=np.zeros(config.n_states),
                )
            candidates[source][subject][cluster] = fitted
            local_evidence[source, subject, cluster] = fitted.evidence_lower_bound
    return local_evidence, candidates


def _update_parents(
    data: list[list[list[np.ndarray]]],
    q_source: np.ndarray,
    candidates: list[list[list[LocalChildFit | None]]],
    base_priors: list[list[BayesianGaussianHMM]],
    current_parents: list[list[BayesianGaussianHMM]],
    config: "AECSTHHMMConfig",
) -> list[list[BayesianGaussianHMM]]:
    """Moment-match parents to their variational child-HMM posteriors.

    This is the variational M-step for the hierarchical prior.  In the core
    model it consumes child posteriors rather than adding a second parent
    likelihood for the same observations.  Only the explicit no-child
    ablation updates the parent directly from sequences, because there the
    parent is the sequence generator.
    """

    output: list[list[BayesianGaussianHMM]] = []
    n_sources, n_subjects, _ = q_source.shape
    for source in range(n_sources):
        source_output = []
        for cluster in range(config.n_clusters):
            if not config.use_child_hmms:
                sequences: list[np.ndarray] = []
                sequence_weights: list[float] = []
                for subject in range(n_subjects):
                    for trial in data[source][subject]:
                        sequences.append(trial)
                        sequence_weights.append(
                            float(q_source[source, subject, cluster])
                        )
                source_output.append(
                    parent_update(
                        sequences,
                        sequence_weights,
                        base_priors[source][cluster],
                        current_parents[source][cluster],
                        config.hmm_iterations_per_step,
                        config.min_covar,
                    )
                )
                continue
            base_model = base_priors[source][cluster].posterior_mean_model(
                config.min_covar
            )
            models = [base_model]
            weights = [float(config.parent_prior_strength)]
            for subject in range(n_subjects):
                fitted = candidates[source][subject][cluster]
                weight = float(q_source[source, subject, cluster])
                if fitted is not None and weight > _EPS:
                    models.append(
                        fitted.posterior.posterior_mean_model(config.min_covar)
                    )
                    weights.append(weight)
            weights_array = np.asarray(weights, dtype=float)
            weights_array /= weights_array.sum()
            initial = np.sum(
                [weight * model.initial for weight, model in zip(weights_array, models)],
                axis=0,
            )
            transition = np.sum(
                [weight * model.transition for weight, model in zip(weights_array, models)],
                axis=0,
            )
            means = np.sum(
                [weight * model.means for weight, model in zip(weights_array, models)],
                axis=0,
            )
            covariances = np.zeros_like(base_model.covariances)
            for weight, model in zip(weights_array, models):
                # Parent covariance represents within-state observation noise.
                # Between-child mean variation belongs to the hierarchical
                # random effect controlled by kappa and must not inflate it.
                covariances += weight * model.covariances
            moment_model = GaussianHMM(initial, transition, means, covariances)
            effective_children = config.parent_prior_strength + float(
                np.sum(q_source[source, :, cluster])
            )
            source_output.append(
                posterior_from_model(
                    moment_model,
                    concentration=max(effective_children, 1.0),
                    emission_strength=max(effective_children, 1.0),
                    min_covar=config.min_covar,
                )
            )
        output.append(source_output)
    return output


def _blend_parent_posteriors(
    current: list[list[BayesianGaussianHMM]],
    proposed: list[list[BayesianGaussianHMM]],
    learning_rate: float,
) -> list[list[BayesianGaussianHMM]]:
    """Damp a parent-HMM fixed-point update in posterior-parameter space."""

    rate = float(learning_rate)
    if not 0.0 < rate <= 1.0:
        raise ValueError("parent learning rate must lie in (0, 1]")
    output: list[list[BayesianGaussianHMM]] = []
    for current_source, proposed_source in zip(current, proposed):
        source_output: list[BayesianGaussianHMM] = []
        for old, new in zip(current_source, proposed_source):
            source_output.append(
                BayesianGaussianHMM(
                    initial_alpha=(1.0 - rate) * old.initial_alpha
                    + rate * new.initial_alpha,
                    transition_alpha=(1.0 - rate) * old.transition_alpha
                    + rate * new.transition_alpha,
                    mean=(1.0 - rate) * old.mean + rate * new.mean,
                    beta=(1.0 - rate) * old.beta + rate * new.beta,
                    wishart_scale=(1.0 - rate) * old.wishart_scale
                    + rate * new.wishart_scale,
                    degrees=(1.0 - rate) * old.degrees + rate * new.degrees,
                )
            )
        output.append(source_output)
    return output


def _parent_parameter_delta(
    old: list[list[BayesianGaussianHMM]],
    new: list[list[BayesianGaussianHMM]],
    min_covar: float,
) -> float:
    """Maximum plug-in parameter movement across the parent-HMM collection."""

    maximum = 0.0
    for old_source, new_source in zip(old, new):
        for old_posterior, new_posterior in zip(old_source, new_source):
            old_model = old_posterior.posterior_mean_model(min_covar)
            new_model = new_posterior.posterior_mean_model(min_covar)
            for old_value, new_value in (
                (old_model.initial, new_model.initial),
                (old_model.transition, new_model.transition),
                (old_model.means, new_model.means),
                (old_model.covariances, new_model.covariances),
            ):
                maximum = max(
                    maximum,
                    float(np.max(np.abs(np.asarray(new_value) - np.asarray(old_value)))),
                )
    return maximum


_PARENT_PROPOSAL_BLOCKS = ("initial", "transition", "mean", "covariance")


def _parent_proposal_standardized_changes(
    old: list[list[BayesianGaussianHMM]],
    new: list[list[BayesianGaussianHMM]],
    min_covar: float,
) -> dict[str, np.ndarray]:
    """Return dimensionless undamped parent-proposal changes by parameter block.

    Initial and transition probabilities already share a natural unit.  Mean
    changes are divided by the pooled state standard deviation.  Covariance
    changes are whitened by the pooled state covariance, so a rescaling of an
    observed feature does not change the diagnostic.  Only the upper triangle
    of each symmetric whitened covariance difference is retained.
    """

    collected: dict[str, list[np.ndarray]] = {
        block: [] for block in _PARENT_PROPOSAL_BLOCKS
    }
    for old_source, new_source in zip(old, new):
        for old_posterior, new_posterior in zip(old_source, new_source):
            old_model = old_posterior.posterior_mean_model(min_covar)
            new_model = new_posterior.posterior_mean_model(min_covar)
            collected["initial"].append(
                np.asarray(new_model.initial - old_model.initial, dtype=float).ravel()
            )
            collected["transition"].append(
                np.asarray(
                    new_model.transition - old_model.transition, dtype=float
                ).ravel()
            )

            pooled_variance = 0.5 * (
                np.diagonal(old_model.covariances, axis1=1, axis2=2)
                + np.diagonal(new_model.covariances, axis1=1, axis2=2)
            )
            pooled_variance = np.maximum(pooled_variance, min_covar)
            collected["mean"].append(
                np.asarray(
                    (new_model.means - old_model.means)
                    / np.sqrt(pooled_variance),
                    dtype=float,
                ).ravel()
            )

            for old_covariance, new_covariance in zip(
                old_model.covariances, new_model.covariances
            ):
                pooled_covariance = 0.5 * (old_covariance + new_covariance)
                pooled_covariance = 0.5 * (
                    pooled_covariance + pooled_covariance.T
                )
                eigenvalues, eigenvectors = np.linalg.eigh(pooled_covariance)
                eigenvalues = np.maximum(eigenvalues, min_covar)
                inverse_square_root = (
                    eigenvectors
                    @ np.diag(1.0 / np.sqrt(eigenvalues))
                    @ eigenvectors.T
                )
                covariance_difference = new_covariance - old_covariance
                whitened_difference = (
                    inverse_square_root
                    @ covariance_difference
                    @ inverse_square_root
                )
                whitened_difference = 0.5 * (
                    whitened_difference + whitened_difference.T
                )
                triangle = np.triu_indices_from(whitened_difference)
                collected["covariance"].append(
                    np.asarray(whitened_difference[triangle], dtype=float)
                )

    output: dict[str, np.ndarray] = {}
    for block, values in collected.items():
        output[block] = (
            np.concatenate(values) if values else np.empty(0, dtype=float)
        )
    return output


def _parent_proposal_block_summary(
    old: list[list[BayesianGaussianHMM]],
    new: list[list[BayesianGaussianHMM]],
    min_covar: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Summarize standardized parent-proposal changes using RMS and p99."""

    changes = _parent_proposal_standardized_changes(old, new, min_covar)
    rms: dict[str, float] = {}
    p99: dict[str, float] = {}
    for block in _PARENT_PROPOSAL_BLOCKS:
        values = np.asarray(changes[block], dtype=float)
        if values.size == 0:
            rms[block] = 0.0
            p99[block] = 0.0
            continue
        rms[block] = float(np.sqrt(np.mean(np.square(values))))
        p99[block] = float(np.quantile(np.abs(values), 0.99))
    return rms, p99


def _adapt_parent_step(
    current_step: float,
    delta_history: list[float],
    config: "AECSTHHMMConfig",
) -> float:
    """Adapt parent damping to both abrupt and gradual allocation expansion."""

    if not config.parent_update_adaptive or len(delta_history) < 2:
        return current_step
    delta = delta_history[-1]
    previous = delta_history[-2]
    abrupt_expansion = delta > config.parent_update_instability_ratio * max(
        previous, _EPS
    )
    window = config.parent_update_expansion_window
    gradual_expansion = (
        len(delta_history) >= window
        and all(
            newer > older
            for older, newer in zip(
                delta_history[-window:-1],
                delta_history[-window + 1 :],
            )
        )
    )
    if abrupt_expansion or gradual_expansion:
        return max(
            config.parent_update_min_learning_rate,
            current_step * config.parent_update_shrink,
        )
    if len(delta_history) > 2 and delta < previous < delta_history[-3]:
        return min(
            config.parent_update_learning_rate,
            current_step * config.parent_update_growth,
        )
    return current_step


def _shrink_parents_across_sources(
    parents: list[list[BayesianGaussianHMM]],
    q_source: np.ndarray,
    config: "AECSTHHMMConfig",
) -> list[list[BayesianGaussianHMM]]:
    """Adaptively shrink aligned source parents toward hyperprototypes.

    The pseudo-cell strength is divided by the effective number of cells in
    the source cluster and downweighted again when a source prototype is far
    from the cross-source center.  This borrows parameters without adding a
    second observation likelihood or forcing heterogeneous sources to pool.
    """

    strength = config.cross_source_parent_strength
    if strength <= 0.0 or len(parents) < 2:
        return parents
    sources = len(parents)
    clusters = len(parents[0])
    aligned: list[list[GaussianHMM]] = [
        [None for _ in range(clusters)] for _ in range(sources)  # type: ignore[list-item]
    ]
    hyperprototypes: list[GaussianHMM] = []
    discrepancies = np.zeros((sources, clusters), dtype=float)
    for cluster in range(clusters):
        reference = parents[0][cluster].posterior_mean_model(config.min_covar)
        for source in range(sources):
            candidate = parents[source][cluster].posterior_mean_model(
                config.min_covar
            )
            order = best_state_permutation(reference, candidate)
            aligned[source][cluster] = reorder_hmm(candidate, order)
        models = [aligned[source][cluster] for source in range(sources)]
        hyperprototypes.append(
            GaussianHMM(
                np.mean([model.initial for model in models], axis=0),
                np.mean([model.transition for model in models], axis=0),
                np.mean([model.means for model in models], axis=0),
                np.mean([model.covariances for model in models], axis=0),
            )
        )
        for source in range(sources):
            discrepancies[source, cluster] = compute_negative_transfer(
                aligned[source][cluster], hyperprototypes[cluster]
            )
    positive = discrepancies[discrepancies > _EPS]
    scale = float(np.median(positive)) if positive.size else 1.0
    output: list[list[BayesianGaussianHMM]] = []
    for source in range(sources):
        source_output = []
        for cluster in range(clusters):
            model = aligned[source][cluster]
            center = hyperprototypes[cluster]
            effective_cells = float(np.sum(q_source[source, :, cluster]))
            sample_weight = strength / max(strength + effective_cells, _EPS)
            heterogeneity_weight = 1.0 / (
                1.0 + discrepancies[source, cluster] / max(scale, _EPS)
            )
            weight = float(np.clip(sample_weight * heterogeneity_weight, 0.0, 0.8))
            blended = GaussianHMM(
                (1.0 - weight) * model.initial + weight * center.initial,
                (1.0 - weight) * model.transition + weight * center.transition,
                (1.0 - weight) * model.means + weight * center.means,
                (1.0 - weight) * model.covariances + weight * center.covariances,
            )
            effective_strength = max(
                config.parent_prior_strength + effective_cells, 1.0
            )
            source_output.append(
                posterior_from_model(
                    blended,
                    concentration=effective_strength,
                    emission_strength=effective_strength,
                    min_covar=config.min_covar,
                )
            )
        output.append(source_output)
    return output


def _consensus_models(
    source_models: list[list[GaussianHMM]],
    reference_source: int,
) -> list[GaussianHMM]:
    """Non-generative summaries used only for diagnostics and old APIs."""

    output = []
    n_sources = len(source_models)
    for cluster in range(len(source_models[0])):
        reference = source_models[reference_source][cluster]
        aligned = []
        for source in range(n_sources):
            candidate = source_models[source][cluster]
            order = best_state_permutation(reference, candidate)
            aligned.append(reorder_hmm(candidate, order))
        initial = np.mean([model.initial for model in aligned], axis=0)
        transition = np.mean([model.transition for model in aligned], axis=0)
        means = np.mean([model.means for model in aligned], axis=0)
        covariances = np.mean([model.covariances for model in aligned], axis=0)
        output.append(GaussianHMM(initial, transition, means, covariances))
    return output


def _variational_bound(
    allocation_bound: float,
    cluster_alpha: np.ndarray,
    independent_alpha: np.ndarray,
    correspondence_alpha: np.ndarray,
    correspondence_prior_alpha: np.ndarray,
    parents: list[list[BayesianGaussianHMM]],
    base_priors: list[list[BayesianGaussianHMM]],
    config: "AECSTHHMMConfig",
    adherence_beta: np.ndarray | None = None,
    adherence_beta_prior: np.ndarray | None = None,
    diag_gated_posterior: DiagGatedDirectionalPosterior | None = None,
    nested_correspondence: CorrespondenceModel | None = None,
) -> float:
    cluster_prior = np.full(config.n_clusters, config.cluster_concentration / config.n_clusters)
    source_prior = np.full(config.n_clusters, config.source_concentration)
    value = allocation_bound - _dirichlet_kl(cluster_alpha, cluster_prior)
    for source in range(independent_alpha.shape[0]):
        if (
            config.transfer_mode == "none"
            or config.consensus_inference_mode == "modular"
        ):
            value -= _dirichlet_kl(independent_alpha[source], source_prior)
        if (
            nested_correspondence is None
            and
            config.transfer_mode == "adaptive"
            and config.correspondence_structure == "full"
        ):
            for global_cluster in range(config.n_clusters):
                value -= _dirichlet_kl(
                    correspondence_alpha[source, global_cluster],
                    correspondence_prior_alpha[source, global_cluster],
                )
        for cluster in range(config.n_clusters):
            value -= kl_divergence(parents[source][cluster], base_priors[source][cluster])
    if nested_correspondence is not None:
        value -= nested_correspondence.kl_to_prior()
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "symmetric"
    ):
        if adherence_beta is None or adherence_beta_prior is None:
            raise ValueError("symmetric correspondence requires Beta factors")
        for source in range(adherence_beta.shape[0]):
            value -= _dirichlet_kl(
                adherence_beta[source], adherence_beta_prior[source]
            )
    if (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "diag_gated_directional"
    ):
        if diag_gated_posterior is None:
            raise ValueError(
                "diag_gated_directional correspondence requires its variational factor"
            )
        value -= diag_gated_posterior.kl_to_prior()
    return float(value)


def _allocation_log_correspondence(
    correspondence_alpha: np.ndarray,
    correspondence_prior_alpha: np.ndarray,
    joint: np.ndarray,
    source_alpha: np.ndarray,
    availability: np.ndarray,
    config: "AECSTHHMMConfig",
) -> np.ndarray:
    if (
        config.transfer_mode == "adaptive"
        and config.correspondence_leave_one_out
    ):
        return leave_one_out_expected_log_correspondence(
            correspondence_prior_alpha, joint, availability
        )
    return expected_log_correspondence(
        correspondence_alpha,
        availability,
        mode=config.transfer_mode,
        independent_alpha=source_alpha,
    )


def _independent_source_allocation_update(
    local_evidence: np.ndarray,
    source_alpha: np.ndarray,
    availability: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Update q(Z) from source HMM evidence without consensus feedback."""

    n_sources, n_subjects, n_clusters = local_evidence.shape
    q_source = np.zeros_like(local_evidence)
    bound = 0.0
    expected_log_pi = _digamma(source_alpha) - _digamma(
        source_alpha.sum(axis=1)
    )[:, None]
    for source, subject in zip(*np.where(availability)):
        logits = expected_log_pi[source] + local_evidence[source, subject]
        normalizer = float(logsumexp(logits))
        q_source[source, subject] = np.exp(logits - normalizer)
        bound += normalizer
    return q_source, float(bound)


def _modular_consensus_update(
    q_global: np.ndarray,
    q_source: np.ndarray,
    availability: np.ndarray,
    cluster_prior_alpha: np.ndarray,
    base_correspondence_prior_alpha: np.ndarray,
    config: "AECSTHHMMConfig",
    global_log_anchor: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Infer q(G,C) from a fixed soft source-clustering posterior.

    This is a cut/semi-modular variational update: information flows from the
    source-HMM module into consensus, but a noisy consensus does not overwrite
    heterogeneous source allocations. The correspondence matrices remain
    source-specific and fully non-symmetric.
    """

    q_global = q_global.copy()
    global_bound = float("-inf")
    correspondence_alpha = base_correspondence_prior_alpha.copy()
    effective_prior = base_correspondence_prior_alpha.copy()
    joint = initial_joint_responsibilities(q_global, q_source, availability)
    for _ in range(config.modular_consensus_iterations):
        cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
        joint = initial_joint_responsibilities(q_global, q_source, availability)
        correspondence_alpha, effective_prior = (
            update_hierarchical_correspondence_dirichlet(
                base_correspondence_prior_alpha,
                joint,
                availability,
                config.correspondence_shared_strength,
            )
        )
        expected_log_omega = _digamma(cluster_alpha) - _digamma(
            cluster_alpha.sum()
        )
        expected_log_c = _digamma(correspondence_alpha) - _digamma(
            correspondence_alpha.sum(axis=2)
        )[:, :, None]
        logits = np.repeat(expected_log_omega[None, :], q_global.shape[0], axis=0)
        if global_log_anchor is not None:
            logits += global_log_anchor
        for subject in range(q_global.shape[0]):
            for source in np.flatnonzero(availability[:, subject]):
                logits[subject] += expected_log_c[source] @ q_source[
                    source, subject
                ]
        normalizers = logsumexp(logits, axis=1)
        updated = np.exp(logits - normalizers[:, None])
        global_bound = float(np.sum(normalizers))
        if np.max(np.abs(updated - q_global)) < config.tolerance * 0.1:
            q_global = updated
            break
        q_global = updated
    cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
    joint = initial_joint_responsibilities(q_global, q_source, availability)
    correspondence_alpha, effective_prior = (
        update_hierarchical_correspondence_dirichlet(
            base_correspondence_prior_alpha,
            joint,
            availability,
            config.correspondence_shared_strength,
        )
    )
    return (
        q_global,
        joint,
        cluster_alpha,
        correspondence_alpha,
        effective_prior,
        global_bound,
    )


def _consensus_initialization_search(
    initial_q_global: np.ndarray,
    initial_q_source: np.ndarray,
    availability: np.ndarray,
    cluster_prior_alpha: np.ndarray,
    correspondence_prior_alpha: np.ndarray,
    config: "AECSTHHMMConfig",
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[float],
    int,
]:
    """Refine consensus/correspondence initialization with fixed source evidence.

    The source-HMM initialization is performed once. Its soft allocations are
    converted to proxy log evidence, after which several latent-class starts
    update only q(G), q(Z|G), q(C), and q(omega). All starts therefore share
    the same likelihood and prior and can be compared by the same variational
    objective. No simulation truth is used.
    """

    n_sources, n_subjects, n_clusters = initial_q_source.shape
    proxy_evidence = np.zeros_like(initial_q_source)
    for source, subject in zip(*np.where(availability)):
        proxy_evidence[source, subject] = np.log(
            np.maximum(initial_q_source[source, subject], 1e-8)
        )

    starts: list[np.ndarray] = [initial_q_global.copy()]
    for source in range(n_sources):
        if len(starts) >= config.consensus_initialization_restarts:
            break
        candidate = initial_q_global.copy()
        candidate[availability[source]] = initial_q_source[
            source, availability[source]
        ]
        starts.append(candidate)
    while len(starts) < config.consensus_initialization_restarts:
        starts.append(
            rng.dirichlet(np.ones(n_clusters), size=n_subjects)
        )

    source_prior_alpha = np.full(n_clusters, config.source_concentration)
    objectives: list[float] = []
    states: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for q_global_start in starts:
        q_global = q_global_start.copy()
        q_source = initial_q_source.copy()
        joint = initial_joint_responsibilities(
            q_global, q_source, availability
        )
        cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
        correspondence_alpha = update_correspondence_dirichlet(
            correspondence_prior_alpha, joint, availability
        )
        allocation_bound = float("-inf")
        for _ in range(config.consensus_initialization_iterations):
            if config.correspondence_leave_one_out:
                expected = leave_one_out_expected_log_correspondence(
                    correspondence_prior_alpha, joint, availability
                )
            else:
                expected = expected_log_correspondence(
                    correspondence_alpha, availability, mode="adaptive"
                )
            q_global, q_source, joint, allocation_bound = (
                _structured_allocation_update(
                    proxy_evidence, expected, cluster_alpha, availability
                )
            )
            cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
            correspondence_alpha = update_correspondence_dirichlet(
                correspondence_prior_alpha, joint, availability
            )

        value = allocation_bound - _dirichlet_kl(
            cluster_alpha, cluster_prior_alpha
        )
        for source in range(n_sources):
            for global_cluster in range(n_clusters):
                value -= _dirichlet_kl(
                    correspondence_alpha[source, global_cluster],
                    correspondence_prior_alpha[source, global_cluster],
                )
        # Keep source marginals available for the independent-source boundary,
        # although the search itself is used only for adaptive correspondence.
        independent_alpha = np.vstack(
            [
                source_prior_alpha
                + q_source[source, availability[source]].sum(axis=0)
                for source in range(n_sources)
            ]
        )
        objectives.append(float(value))
        states.append(
            (
                q_global.copy(),
                q_source.copy(),
                joint.copy(),
                cluster_alpha.copy(),
                correspondence_alpha.copy(),
            )
        )

    selected = int(np.argmax(objectives))
    q_global, q_source, joint, cluster_alpha, correspondence_alpha = states[
        selected
    ]
    return (
        q_global,
        q_source,
        joint,
        cluster_alpha,
        correspondence_alpha,
        objectives,
        selected,
    )


def fit_variational_aec_st_hhmm(
    data: list[list[list[np.ndarray]]],
    availability: np.ndarray,
    config: "AECSTHHMMConfig",
) -> "AECSTHHMMResult":
    from .inference import AECSTHHMMResult, _initialize_hierarchy

    n_sources, n_subjects = availability.shape
    rng = np.random.default_rng(config.random_state)
    (
        _,
        initial_source_models,
        initial_q_global,
        initial_q_source,
        _,
        _,
        reference_source,
        cluster_orders,
    ) = _initialize_hierarchy(
        data, availability, config, rng, fit_global_models=False
    )

    base_priors: list[list[BayesianGaussianHMM]] = []
    parents: list[list[BayesianGaussianHMM]] = []
    for source in range(n_sources):
        source_base = []
        source_parent = []
        for model in initial_source_models[source]:
            source_base.append(
                posterior_from_model(
                    model,
                    concentration=config.parent_prior_strength,
                    emission_strength=config.parent_prior_strength,
                    min_covar=config.min_covar,
                )
            )
            source_parent.append(
                posterior_from_model(
                    model,
                    concentration=max(config.parent_prior_strength * 4.0, 2.0),
                    emission_strength=max(config.parent_prior_strength * 2.0, 1.0),
                    min_covar=config.min_covar,
                )
            )
        base_priors.append(source_base)
        parents.append(source_parent)

    cluster_prior_alpha = np.full(
        config.n_clusters, config.cluster_concentration / config.n_clusters
    )
    cluster_alpha = cluster_prior_alpha + initial_q_global.sum(axis=0)
    source_prior_alpha = np.full(
        config.n_clusters, config.source_concentration
    )
    source_alpha = np.vstack(
        [
            source_prior_alpha + initial_q_source[source, availability[source]].sum(axis=0)
            for source in range(n_sources)
        ]
    )
    q_global = initial_q_global.copy()
    q_source = initial_q_source.copy()
    parents = _shrink_parents_across_sources(parents, q_source, config)
    joint = initial_joint_responsibilities(
        q_global, q_source, availability
    )
    nested_factor: CorrespondenceModel | None = None
    if config.correspondence_mode is not None:
        nested_factor = build_nested_correspondence(
            config.correspondence_mode,
            n_sources,
            config.n_clusters,
            prior_diagonal=config.correspondence_prior_diagonal,
            prior_strength=config.correspondence_prior_strength,
        )
    base_correspondence_prior_alpha = correspondence_prior(
        n_sources,
        config.n_clusters,
        config.correspondence_prior_strength,
        config.correspondence_prior_diagonal,
    )
    correspondence_alpha, correspondence_prior_alpha = (
        update_hierarchical_correspondence_dirichlet(
            base_correspondence_prior_alpha,
            joint,
            availability,
            config.correspondence_shared_strength,
        )
    )
    adherence_beta_prior = _symmetric_adherence_prior(
        n_sources,
        config.correspondence_prior_strength,
        config.correspondence_prior_diagonal,
    )
    adherence_beta = _update_symmetric_adherence(
        adherence_beta_prior, joint, availability
    )
    diag_gated_posterior = DiagGatedDirectionalPosterior(
        n_sources=n_sources,
        n_clusters=config.n_clusters,
        reliability_prior_mean=config.reliability_prior_mean,
        reliability_prior_strength=config.reliability_prior_strength,
        offdiagonal_prior_concentration=config.offdiagonal_prior_concentration,
    )
    diag_gated_posterior.update_from_joint_responsibilities(joint, availability)
    if nested_factor is not None:
        correspondence_alpha, correspondence_prior_alpha = (
            nested_factor.row_dirichlet_compatibility()
        )
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "symmetric"
    ):
        correspondence_prior_alpha = _symmetric_as_row_dirichlet(
            adherence_beta_prior, config.n_clusters
        )
        correspondence_alpha = _symmetric_as_row_dirichlet(
            adherence_beta, config.n_clusters
        )
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "diag_gated_directional"
    ):
        correspondence_prior_alpha = (
            diag_gated_posterior.prior_as_row_dirichlet_compatibility()
        )
        correspondence_alpha = diag_gated_posterior.as_row_dirichlet_compatibility()
    consensus_initialization_objectives: list[float] = []
    selected_consensus_initialization = 0
    if (
        nested_factor is None
        and
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "full"
        and config.consensus_initialization_restarts > 1
    ):
        (
            q_global,
            q_source,
            joint,
            cluster_alpha,
            correspondence_alpha,
            consensus_initialization_objectives,
            selected_consensus_initialization,
        ) = _consensus_initialization_search(
            initial_q_global,
            initial_q_source,
            availability,
            cluster_prior_alpha,
            base_correspondence_prior_alpha,
            config,
            rng,
        )
        source_alpha = np.vstack(
            [
                source_prior_alpha
                + q_source[source, availability[source]].sum(axis=0)
                for source in range(n_sources)
            ]
        )
        correspondence_alpha, correspondence_prior_alpha = (
            update_hierarchical_correspondence_dirichlet(
                base_correspondence_prior_alpha,
                joint,
                availability,
                config.correspondence_shared_strength,
            )
        )
    else:
        consensus_initialization_objectives = [float("nan")]
    if nested_factor is None and config.transfer_mode != "adaptive":
        correspondence_prior_alpha = base_correspondence_prior_alpha.copy()
        correspondence_alpha = correspondence_prior_alpha.copy()
    if nested_factor is not None:
        correspondence = nested_factor.expected_C()
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "symmetric"
    ):
        correspondence = _symmetric_correspondence_mean(
            adherence_beta, config.n_clusters
        )
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "diag_gated_directional"
    ):
        correspondence = diag_gated_posterior.mean_matrix()
    else:
        correspondence = fixed_or_posterior_mean(
            correspondence_alpha, config.transfer_mode, source_alpha
        )
    diagonal_mass = expected_cell_diagonal(q_global, correspondence, availability)
    objective_history: list[float] = []
    raw_elbo_history: list[float] = []
    delta_history: list[float] = []
    global_delta_history: list[float] = []
    source_delta_history: list[float] = []
    correspondence_delta_history: list[float] = []
    parent_delta_history: list[float] = []
    parent_proposal_delta_history: list[float] = []
    parent_proposal_block_rms_history: dict[str, list[float]] = {
        block: [] for block in _PARENT_PROPOSAL_BLOCKS
    }
    parent_proposal_block_p99_history: dict[str, list[float]] = {
        block: [] for block in _PARENT_PROPOSAL_BLOCKS
    }
    global_rms_delta_history: list[float] = []
    source_rms_delta_history: list[float] = []
    correspondence_rms_delta_history: list[float] = []
    global_p99_delta_history: list[float] = []
    source_p99_delta_history: list[float] = []
    correspondence_p99_delta_history: list[float] = []
    global_label_changes_history: list[int] = []
    source_label_changes_history: list[int] = []
    relative_objective_delta_history: list[float] = []
    allocation_inner_iterations_history: list[int] = []
    allocation_inner_delta_history: list[float] = []
    parent_step_history: list[float] = []
    accepted_transfer_steps: list[int] = []
    accepted_model_updates: list[bool] = []
    alignment_objective_gain_history: list[float] = []
    alignment_changed_history: list[bool] = []
    diagonal_mass_history: list[list[list[float]]] = [
        [[] for _ in range(n_subjects)] for _ in range(n_sources)
    ]
    candidates = []
    local_evidence = np.zeros((n_sources, n_subjects, config.n_clusters))
    base_global_log_anchor = np.log(np.maximum(initial_q_global, 1e-8))
    converged = False
    stable_iterations = 0
    parent_step = float(config.parent_update_learning_rate)
    initialization_checksums = {
        "data_checksum": _hash_array_collection((data, availability)),
        "parent_hmm_checksum": _hash_array_collection(parents),
        "qG_checksum": _hash_array_collection(initial_q_global),
        "q_source_checksum": _hash_array_collection(initial_q_source),
        "seed": str(config.random_state),
        "initial_expected_C_checksum": _hash_array_collection(correspondence),
    }

    for iteration in range(1, config.max_iter + 1):
        old_global = q_global.copy()
        old_source = q_source.copy()
        old_correspondence = correspondence.copy()

        local_evidence, candidates = _local_child_updates(
            data, availability, parents, config
        )
        if iteration == 1:
            initialization_checksums["local_model_checksum"] = (
                _hash_array_collection((local_evidence, candidates))
            )
        if (
            iteration == 1
            and config.transfer_mode == "adaptive"
            and config.correspondence_structure == "symmetric"
            and config.consensus_initialization_restarts > 1
        ):
            # Resolve the latent-class mode before parent updates.  This is a
            # truth-free multi-start variational block with fixed initial HMM
            # evidence; its selected q(Z) then enters the parent M-step.
            from .source_adherence_consensus import (
                fit_symmetric_adherence_consensus,
            )

            initialized = fit_symmetric_adherence_consensus(
                local_evidence,
                availability,
                q_global,
                q_source,
                cluster_concentration=config.cluster_concentration,
                adherence_strength=config.correspondence_prior_strength,
                adherence_mean=config.correspondence_prior_diagonal,
                initialization_restarts=config.consensus_initialization_restarts,
                random_state=config.random_state + 1009,
                max_iter=config.consensus_initialization_iterations,
                tolerance=config.tolerance * 0.1,
            )
            q_global = initialized.global_responsibilities
            q_source = initialized.source_responsibilities
            joint = initialized.joint_responsibilities
            cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
            source_alpha = np.vstack(
                [
                    source_prior_alpha
                    + q_source[source, availability[source]].sum(axis=0)
                    for source in range(n_sources)
                ]
            )
            adherence_beta = initialized.adherence_beta
            correspondence_alpha = _symmetric_as_row_dirichlet(
                adherence_beta, config.n_clusters
            )
            consensus_initialization_objectives = [initialized.objective]
            selected_consensus_initialization = initialized.selected_restart
        if (
            config.likelihood_annealing_iterations > 0
            and iteration <= config.likelihood_annealing_iterations
        ):
            annealing_fraction = iteration / config.likelihood_annealing_iterations
            inverse_temperature = config.likelihood_annealing_start + (
                1.0 - config.likelihood_annealing_start
            ) * annealing_fraction
        else:
            inverse_temperature = 1.0
        if (
            config.consensus_anchor_strength > 0.0
            and config.transfer_mode == "adaptive"
        ):
            if config.use_anchor_warm_start_only:
                anchor_fraction = float(
                    iteration <= config.anchor_warm_start_iters
                )
            elif config.consensus_anchor_decay_iterations > 0:
                anchor_fraction = max(
                    0.0,
                    1.0
                    - iteration / config.consensus_anchor_decay_iterations,
                )
            else:
                anchor_fraction = 1.0
            global_log_anchor = (
                config.consensus_anchor_strength
                * anchor_fraction
                * base_global_log_anchor
            )
        else:
            global_log_anchor = None
        # Relative cluster names cannot drift after the complete parent/child
        # blocks are permuted together.  Revisit matching only during the
        # configured early alignment rounds; exhaustive search at every VI
        # iteration would repeat an unchanged combinatorial problem.
        if (
            config.variational_dynamic_alignment
            and config.correspondence_structure == "full"
            and iteration <= config.cluster_alignment_rounds
        ):
            alignment_orders, alignment_gain = _variational_alignment_search(
                local_evidence,
                correspondence_alpha,
                source_alpha,
                cluster_alpha,
                availability,
                reference_source,
                mode=config.transfer_mode,
                exact_search_limit=config.cluster_alignment_exact_limit,
                coordinate_rounds=config.cluster_alignment_rounds,
                objective_slack=config.objective_slack,
            )
            alignment_changed = _apply_cluster_orders(
                alignment_orders,
                local_evidence,
                source_alpha,
                parents,
                base_priors,
                candidates,
                cluster_orders,
            )
        else:
            alignment_gain = 0.0
            alignment_changed = False
        alignment_objective_gain_history.append(alignment_gain)
        alignment_changed_history.append(alignment_changed)
        # Alignment may permute the raw evidence after the temperature was
        # computed, so form the allocation view only after that block.
        allocation_evidence = inverse_temperature * local_evidence
        inner_iterations_used = 1
        inner_delta = float("nan")
        if (
            config.consensus_inference_mode == "modular"
            and config.transfer_mode == "adaptive"
        ):
            q_source, source_bound = _independent_source_allocation_update(
                allocation_evidence, source_alpha, availability
            )
            source_alpha = np.vstack(
                [
                    source_prior_alpha
                    + q_source[source, availability[source]].sum(axis=0)
                    for source in range(n_sources)
                ]
            )
            (
                q_global,
                joint,
                cluster_alpha,
                correspondence_alpha,
                correspondence_prior_alpha,
                global_bound,
            ) = _modular_consensus_update(
                q_global,
                q_source,
                availability,
                cluster_prior_alpha,
                base_correspondence_prior_alpha,
                config,
                global_log_anchor,
            )
            allocation_bound = source_bound + global_bound
            accepted_transfer_steps.append(1)
        else:
            # Coordinate-ascent VI for the complete allocation/correspondence
            # block.  Local HMM evidence is fixed throughout these inner
            # sweeps; only after the block contracts do the parent HMMs move.
            for inner_iteration in range(1, config.allocation_inner_iterations + 1):
                inner_old_global = q_global.copy()
                inner_old_source = q_source.copy()
                inner_old_correspondence = correspondence.copy()

                if nested_factor is not None:
                    expected_allocation = nested_factor.expected_log_C(availability)
                elif (
                    config.transfer_mode == "adaptive"
                    and config.correspondence_structure == "symmetric"
                ):
                    expected_allocation = _symmetric_expected_log_correspondence(
                        adherence_beta, availability, config.n_clusters
                    )
                elif (
                    config.transfer_mode == "adaptive"
                    and config.correspondence_structure == "diag_gated_directional"
                ):
                    expected_allocation = (
                        diag_gated_posterior.expected_log_correspondence(availability)
                    )
                else:
                    expected_allocation = _allocation_log_correspondence(
                        correspondence_alpha,
                        correspondence_prior_alpha,
                        joint,
                        source_alpha,
                        availability,
                        config,
                    )
                q_global, q_source, joint, allocation_bound = (
                    _structured_allocation_update(
                        allocation_evidence,
                        expected_allocation,
                        cluster_alpha,
                        availability,
                        global_log_anchor,
                    )
                )
                cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
                source_alpha = np.vstack(
                    [
                        source_prior_alpha
                        + q_source[source, availability[source]].sum(axis=0)
                        for source in range(n_sources)
                    ]
                )

                if nested_factor is not None:
                    nested_factor.update(joint, availability)
                    correspondence_alpha, correspondence_prior_alpha = (
                        nested_factor.row_dirichlet_compatibility()
                    )
                elif config.transfer_mode == "adaptive":
                    if config.correspondence_structure == "symmetric":
                        adherence_beta = _update_symmetric_adherence(
                            adherence_beta_prior, joint, availability
                        )
                        correspondence_alpha = _symmetric_as_row_dirichlet(
                            adherence_beta, config.n_clusters
                        )
                    elif config.correspondence_structure == "diag_gated_directional":
                        diag_gated_posterior.update_from_joint_responsibilities(
                            joint, availability
                        )
                        correspondence_alpha = (
                            diag_gated_posterior.as_row_dirichlet_compatibility()
                        )
                        correspondence_prior_alpha = (
                            diag_gated_posterior.prior_as_row_dirichlet_compatibility()
                        )
                    else:
                        correspondence_alpha, correspondence_prior_alpha = (
                            update_hierarchical_correspondence_dirichlet(
                                base_correspondence_prior_alpha,
                                joint,
                                availability,
                                config.correspondence_shared_strength,
                            )
                        )

                if nested_factor is not None:
                    correspondence = nested_factor.expected_C()
                elif (
                    config.transfer_mode == "adaptive"
                    and config.correspondence_structure == "symmetric"
                ):
                    correspondence = _symmetric_correspondence_mean(
                        adherence_beta, config.n_clusters
                    )
                elif (
                    config.transfer_mode == "adaptive"
                    and config.correspondence_structure == "diag_gated_directional"
                ):
                    correspondence = diag_gated_posterior.mean_matrix()
                else:
                    correspondence = fixed_or_posterior_mean(
                        correspondence_alpha, config.transfer_mode, source_alpha
                    )

                # Recompute q(G,Z) using the just-updated q(C), so the stored
                # allocation is synchronized with the final inner C factor.
                if nested_factor is not None:
                    expected_allocation = nested_factor.expected_log_C(availability)
                elif (
                    config.transfer_mode == "adaptive"
                    and config.correspondence_structure == "symmetric"
                ):
                    expected_allocation = _symmetric_expected_log_correspondence(
                        adherence_beta, availability, config.n_clusters
                    )
                elif (
                    config.transfer_mode == "adaptive"
                    and config.correspondence_structure == "diag_gated_directional"
                ):
                    expected_allocation = (
                        diag_gated_posterior.expected_log_correspondence(availability)
                    )
                else:
                    expected_allocation = _allocation_log_correspondence(
                        correspondence_alpha,
                        correspondence_prior_alpha,
                        joint,
                        source_alpha,
                        availability,
                        config,
                    )
                q_global, q_source, joint, allocation_bound = (
                    _structured_allocation_update(
                        allocation_evidence,
                        expected_allocation,
                        cluster_alpha,
                        availability,
                        global_log_anchor,
                    )
                )
                cluster_alpha = cluster_prior_alpha + q_global.sum(axis=0)
                source_alpha = np.vstack(
                    [
                        source_prior_alpha
                        + q_source[source, availability[source]].sum(axis=0)
                        for source in range(n_sources)
                    ]
                )
                inner_delta = max(
                    float(np.max(np.abs(q_global - inner_old_global))),
                    float(np.max(np.abs(q_source - inner_old_source))),
                    float(np.max(np.abs(correspondence - inner_old_correspondence))),
                )
                inner_iterations_used = inner_iteration
                if inner_delta < config.allocation_inner_tolerance:
                    break
            accepted_transfer_steps.append(
                int(config.transfer_mode == "adaptive")
            )
        allocation_inner_iterations_history.append(inner_iterations_used)
        allocation_inner_delta_history.append(float(inner_delta))
        if nested_factor is not None:
            correspondence = nested_factor.expected_C()
        elif (
            config.transfer_mode == "adaptive"
            and config.correspondence_structure == "symmetric"
        ):
            correspondence = _symmetric_correspondence_mean(
                adherence_beta, config.n_clusters
            )
        elif (
            config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
        ):
            correspondence = diag_gated_posterior.mean_matrix()
        else:
            correspondence = fixed_or_posterior_mean(
                correspondence_alpha, config.transfer_mode, source_alpha
            )

        global_change = np.abs(q_global - old_global)
        source_change = np.abs(q_source - old_source)
        correspondence_change = np.abs(correspondence - old_correspondence)
        global_delta = float(np.max(global_change))
        source_delta = float(np.max(source_change))
        correspondence_delta = float(np.max(correspondence_change))
        global_delta_history.append(global_delta)
        source_delta_history.append(source_delta)
        correspondence_delta_history.append(correspondence_delta)
        global_rms_delta = float(np.sqrt(np.mean(global_change**2)))
        source_observed_change = source_change[availability]
        source_rms_delta = float(np.sqrt(np.mean(source_observed_change**2)))
        correspondence_rms_delta = float(
            np.sqrt(np.mean(correspondence_change**2))
        )
        global_p99_delta = float(np.quantile(global_change, 0.99))
        source_p99_delta = float(np.quantile(source_observed_change, 0.99))
        correspondence_p99_delta = float(
            np.quantile(correspondence_change, 0.99)
        )
        global_rms_delta_history.append(global_rms_delta)
        source_rms_delta_history.append(source_rms_delta)
        correspondence_rms_delta_history.append(correspondence_rms_delta)
        global_p99_delta_history.append(global_p99_delta)
        source_p99_delta_history.append(source_p99_delta)
        correspondence_p99_delta_history.append(correspondence_p99_delta)
        global_label_changes = int(
            np.sum(np.argmax(q_global, axis=1) != np.argmax(old_global, axis=1))
        )
        source_label_changes = int(
            np.sum(
                (
                    np.argmax(q_source, axis=2)
                    != np.argmax(old_source, axis=2)
                )[availability]
            )
        )
        global_label_changes_history.append(global_label_changes)
        source_label_changes_history.append(source_label_changes)

        identifiable_deltas = [source_delta, correspondence_delta]
        if config.transfer_mode != "none":
            identifiable_deltas.append(global_delta)
        delta = max(identifiable_deltas)
        delta_history.append(delta)

        parent_step = _adapt_parent_step(parent_step, delta_history, config)

        proposed_parents = _update_parents(
            data,
            q_source,
            candidates,
            base_priors,
            parents,
            config,
        )
        proposed_parents = _shrink_parents_across_sources(
            proposed_parents, q_source, config
        )
        parent_proposal_delta = _parent_parameter_delta(
            parents, proposed_parents, config.min_covar
        )
        parent_proposal_block_rms, parent_proposal_block_p99 = (
            _parent_proposal_block_summary(
                parents, proposed_parents, config.min_covar
            )
        )
        updated_parents = _blend_parent_posteriors(
            parents, proposed_parents, parent_step
        )
        parent_delta = _parent_parameter_delta(
            parents, updated_parents, config.min_covar
        )
        parents = updated_parents
        parent_delta_history.append(parent_delta)
        parent_proposal_delta_history.append(parent_proposal_delta)
        for block in _PARENT_PROPOSAL_BLOCKS:
            parent_proposal_block_rms_history[block].append(
                parent_proposal_block_rms[block]
            )
            parent_proposal_block_p99_history[block].append(
                parent_proposal_block_p99[block]
            )
        parent_step_history.append(parent_step)
        accepted_model_updates.append(True)

        raw_bound = _variational_bound(
            allocation_bound,
            cluster_alpha,
            source_alpha,
            correspondence_alpha,
            correspondence_prior_alpha,
            parents,
            base_priors,
            config,
            adherence_beta,
            adherence_beta_prior,
            diag_gated_posterior,
            nested_factor,
        )
        raw_elbo_history.append(raw_bound)
        # Coordinate approximations in the parent block can make the raw bound
        # nonmonotone.  The public convergence trace is the accepted lower-bound
        # envelope; the unmodified diagnostic is exposed as raw_elbo_history.
        objective_history.append(
            raw_bound if not objective_history else max(objective_history[-1], raw_bound)
        )
        if len(raw_elbo_history) > 1:
            relative_objective_delta = abs(
                raw_elbo_history[-1] - raw_elbo_history[-2]
            ) / (1.0 + abs(raw_elbo_history[-2]))
        else:
            relative_objective_delta = float("inf")
        relative_objective_delta_history.append(relative_objective_delta)
        diagonal_mass = expected_cell_diagonal(
            q_global, correspondence, availability
        )
        for source, subject in zip(*np.where(availability)):
            diagonal_mass_history[source][subject].append(
                float(diagonal_mass[source, subject])
            )
        if config.verbose:
            print(
                f"VI iter={iteration:03d} bound={raw_bound:.6f} "
                f"delta={delta:.3e} parent={parent_delta:.3e} "
                f"proposal={parent_proposal_delta:.3e} "
                f"proposal-rms={max(parent_proposal_block_rms.values()):.3e} "
                f"proposal-p99={max(parent_proposal_block_p99.values()):.3e} "
                f"inner={inner_iterations_used}:{inner_delta:.3e} "
                f"step={parent_step:.3f} "
                f"diag(C)={np.mean(np.diagonal(correspondence, axis1=1, axis2=2)):.3f}"
            )
        schedule_end = max(
            config.likelihood_annealing_iterations,
            config.consensus_anchor_decay_iterations,
            (
                config.anchor_warm_start_iters
                if config.use_anchor_warm_start_only
                and config.consensus_anchor_strength > 0.0
                and config.transfer_mode == "adaptive"
                else 0
            ),
        )
        objective_converged = (
            config.objective_tolerance is None
            or relative_objective_delta < config.objective_tolerance
        )
        hard_labels_stable = (
            not config.require_hard_label_stability
            or (global_label_changes == 0 and source_label_changes == 0)
        )
        allocation_inner_converged = (
            config.consensus_inference_mode == "modular"
            or inner_delta < config.allocation_inner_tolerance
        )
        if config.convergence_rule == "blockwise":
            identifiable_rms = [
                source_rms_delta,
                correspondence_rms_delta,
            ]
            identifiable_p99 = [
                source_p99_delta,
                correspondence_p99_delta,
            ]
            if config.transfer_mode != "none":
                identifiable_rms.append(global_rms_delta)
                identifiable_p99.append(global_p99_delta)
            allocation_converged = (
                max(identifiable_rms) < config.convergence_rms_tolerance
                and max(identifiable_p99) < config.convergence_p99_tolerance
            )
        else:
            allocation_converged = delta < config.tolerance
        parent_tolerance = (
            config.tolerance
            if config.parent_tolerance is None
            else config.parent_tolerance
        )
        parent_proposal_converged = (
            config.parent_proposal_tolerance is None
            or parent_proposal_delta < config.parent_proposal_tolerance
        )
        parent_proposal_block_converged = (
            config.parent_proposal_rms_tolerance is None
            or (
                max(parent_proposal_block_rms.values())
                < config.parent_proposal_rms_tolerance
                and max(parent_proposal_block_p99.values())
                < config.parent_proposal_p99_tolerance
            )
        )
        if (
            iteration >= max(config.min_iter, schedule_end)
            and allocation_converged
            and parent_delta < parent_tolerance
            and parent_proposal_converged
            and parent_proposal_block_converged
            and objective_converged
            and hard_labels_stable
            and allocation_inner_converged
        ):
            stable_iterations += 1
            if stable_iterations >= config.convergence_patience:
                converged = True
                break
        else:
            stable_iterations = 0

    source_models = [
        [posterior.posterior_mean_model(config.min_covar) for posterior in source]
        for source in parents
    ]
    global_models = _consensus_models(source_models, reference_source)
    child_posteriors: list[list[BayesianGaussianHMM | None]] = [
        [None for _ in range(n_subjects)] for _ in range(n_sources)
    ]
    child_models: list[list[GaussianHMM | None]] = [
        [None for _ in range(n_subjects)] for _ in range(n_sources)
    ]
    negative_transfer = np.full(availability.shape, np.nan)
    state_agreement = np.full(availability.shape, np.nan)
    child_initial_data_weight = np.full(availability.shape, np.nan)
    child_transition_data_weight = np.full(
        availability.shape + (config.n_states,), np.nan
    )
    child_emission_data_weight = np.full(
        availability.shape + (config.n_states,), np.nan
    )
    for source, subject in zip(*np.where(availability)):
        cluster = int(np.argmax(q_source[source, subject]))
        fitted = candidates[source][subject][cluster]
        if fitted is None:
            continue
        child_posteriors[source][subject] = fitted.posterior
        child_models[source][subject] = fitted.posterior.posterior_mean_model(config.min_covar)
        child_initial_data_weight[source, subject] = fitted.initial_data_weight
        child_transition_data_weight[source, subject] = fitted.transition_data_weight
        child_emission_data_weight[source, subject] = fitted.emission_data_weight
        negative_transfer[source, subject] = compute_negative_transfer(
            child_models[source][subject], source_models[source][cluster]
        )
        child_gamma = [
            variational_forward_backward(trial, fitted.posterior).gamma
            for trial in data[source][subject]
        ]
        parent_gamma = [
            variational_forward_backward(
                trial, parents[source][cluster]
            ).gamma
            for trial in data[source][subject]
        ]
        state_agreement[source, subject] = compute_state_agreement(
            parent_gamma, child_gamma
        )

    cluster_prior = cluster_alpha / cluster_alpha.sum()
    source_priors = source_alpha / source_alpha.sum(axis=1, keepdims=True)
    consensus_probability = np.trace(joint, axis1=2, axis2=3)
    consensus_probability = np.where(availability, consensus_probability, np.nan)
    if nested_factor is not None:
        correspondence = nested_factor.expected_C()
        correspondence_alpha, correspondence_prior_alpha = (
            nested_factor.row_dirichlet_compatibility()
        )
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "symmetric"
    ):
        correspondence = _symmetric_correspondence_mean(
            adherence_beta, config.n_clusters
        )
        correspondence_alpha = _symmetric_as_row_dirichlet(
            adherence_beta, config.n_clusters
        )
        correspondence_prior_alpha = _symmetric_as_row_dirichlet(
            adherence_beta_prior, config.n_clusters
        )
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "diag_gated_directional"
    ):
        # Keep reported correspondence parameters synchronized with the final
        # structured allocation update.
        diag_gated_posterior.update_from_joint_responsibilities(joint, availability)
        correspondence = diag_gated_posterior.mean_matrix()
        correspondence_alpha = diag_gated_posterior.as_row_dirichlet_compatibility()
        correspondence_prior_alpha = (
            diag_gated_posterior.prior_as_row_dirichlet_compatibility()
        )
    else:
        correspondence = fixed_or_posterior_mean(
            correspondence_alpha, config.transfer_mode, source_alpha
        )
    diagonal_mass = expected_cell_diagonal(q_global, correspondence, availability)
    if nested_factor is not None and config.correspondence_mode == "M0":
        diagonal_mass = np.where(availability, 1.0, np.nan)
    elif config.transfer_mode == "full":
        diagonal_mass = np.where(availability, 1.0, np.nan)
    elif config.transfer_mode == "none":
        diagonal_mass = np.where(availability, 0.0, np.nan)
    if nested_factor is not None:
        correspondence_entry_variance = nested_factor.entry_variance()
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "symmetric"
    ):
        correspondence_entry_variance = _symmetric_correspondence_variance(
            adherence_beta, config.n_clusters
        )
    elif (
        config.transfer_mode == "adaptive"
        and config.correspondence_structure == "diag_gated_directional"
    ):
        correspondence_entry_variance = diag_gated_posterior.entry_variance()
    else:
        correspondence_entry_variance = (
            correspondence_variance(correspondence_alpha)
            if config.transfer_mode == "adaptive"
            else np.zeros_like(correspondence)
        )
    diagonal_variance = np.diagonal(
        correspondence_entry_variance, axis1=1, axis2=2
    )
    diagonal_mass_variance = np.einsum(
        "ig,sg->si", q_global * q_global, diagonal_variance
    )
    diagonal_mass_variance = np.where(
        availability, diagonal_mass_variance, np.nan
    )
    # Posterior concordance minus structural diagonal mass is a cell-level
    # diagnostic, not a gradient for an individual transfer parameter.
    transfer_scores = np.where(
        availability, consensus_probability - diagonal_mass, np.nan
    )
    emission_evidence = np.full(availability.shape, np.nan)
    evidence_variance = np.full(availability.shape, np.nan)
    for source, subject in zip(*np.where(availability)):
        values = local_evidence[source, subject]
        probabilities = q_source[source, subject]
        mean = float(probabilities @ values)
        emission_evidence[source, subject] = mean
        evidence_variance[source, subject] = float(
            probabilities @ ((values - mean) ** 2)
        )
    adjusted_evidence = np.where(
        availability,
        transfer_scores / np.sqrt(evidence_variance + 1e-6),
        np.nan,
    )

    # Deprecated logistic-normal fields remain present for archived callers.
    # They are deliberately NaN/zero because the new model has no eta_is.
    transfer_intercept = float("nan")
    transfer_intercept_variance = float("nan")
    source_effects = np.zeros(n_sources)
    subject_effects = np.zeros(n_subjects)
    source_variance = np.zeros(n_sources)
    subject_variance = np.zeros(n_subjects)
    transfer_logit_mean = np.full(availability.shape, np.nan)
    transfer_logit_variance = np.full(availability.shape, np.nan)

    return AECSTHHMMResult(
        global_models=global_models,
        source_models=source_models,
        global_responsibilities=q_global,
        source_responsibilities=q_source,
        initial_global_responsibilities=initial_q_global,
        initial_source_responsibilities=initial_q_source,
        local_allocations=initial_q_source.copy(),
        cluster_prior=cluster_prior,
        source_priors=source_priors,
        transfer_weights=diagonal_mass,
        transfer_intercept=transfer_intercept,
        transfer_discrepancy_coefficient=0.0,
        transfer_source_covariate=np.zeros(n_sources),
        transfer_source_effects=source_effects,
        transfer_subject_effects=subject_effects,
        transfer_scores=transfer_scores,
        emission_evidence=emission_evidence,
        state_agreement=state_agreement,
        negative_transfer=negative_transfer,
        evidence_variance=evidence_variance,
        adjusted_evidence=adjusted_evidence,
        availability=availability,
        objective_history=objective_history,
        delta_history=delta_history,
        transfer_history=diagonal_mass_history,
        accepted_transfer_steps=accepted_transfer_steps,
        accepted_model_updates=accepted_model_updates,
        converged=converged,
        n_iter=iteration,
        initialization_reference_source=reference_source,
        initialization_cluster_orders=cluster_orders,
        config=config,
        inference_method="variational",
        consensus_probability=consensus_probability,
        transfer_weight_variance=diagonal_mass_variance,
        transfer_logit_mean=transfer_logit_mean,
        transfer_logit_variance=transfer_logit_variance,
        transfer_intercept_variance=transfer_intercept_variance,
        transfer_source_variance=source_variance,
        transfer_subject_variance=subject_variance,
        cluster_posterior_alpha=cluster_alpha,
        source_posterior_alpha=source_alpha,
        joint_responsibilities=joint,
        parent_posteriors=parents,
        child_posteriors=child_posteriors,
        candidate_child_posteriors=candidates,
        child_models=child_models,
        child_initial_data_weight=child_initial_data_weight,
        child_transition_data_weight=child_transition_data_weight,
        child_emission_data_weight=child_emission_data_weight,
        local_evidence=local_evidence,
        raw_elbo_history=raw_elbo_history,
        global_delta_history=global_delta_history,
        source_delta_history=source_delta_history,
        correspondence_delta_history=correspondence_delta_history,
        parent_delta_history=parent_delta_history,
        parent_proposal_delta_history=parent_proposal_delta_history,
        parent_proposal_block_rms_history=parent_proposal_block_rms_history,
        parent_proposal_block_p99_history=parent_proposal_block_p99_history,
        global_rms_delta_history=global_rms_delta_history,
        source_rms_delta_history=source_rms_delta_history,
        correspondence_rms_delta_history=correspondence_rms_delta_history,
        global_p99_delta_history=global_p99_delta_history,
        source_p99_delta_history=source_p99_delta_history,
        correspondence_p99_delta_history=correspondence_p99_delta_history,
        global_label_changes_history=global_label_changes_history,
        source_label_changes_history=source_label_changes_history,
        relative_objective_delta_history=relative_objective_delta_history,
        allocation_inner_iterations_history=allocation_inner_iterations_history,
        allocation_inner_delta_history=allocation_inner_delta_history,
        parent_step_history=parent_step_history,
        alignment_objective_gain_history=alignment_objective_gain_history,
        alignment_changed_history=alignment_changed_history,
        correspondence_matrix=correspondence,
        correspondence_posterior_alpha=correspondence_alpha,
        correspondence_prior_alpha=correspondence_prior_alpha,
        correspondence_entry_variance=correspondence_entry_variance,
        reliability_mean=(
            diag_gated_posterior.reliability_mean.copy()
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
            else None
        ),
        reliability_posterior_a=(
            diag_gated_posterior.reliability_a.copy()
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
            else None
        ),
        reliability_posterior_b=(
            diag_gated_posterior.reliability_b.copy()
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
            else None
        ),
        directional_mean=(
            diag_gated_posterior.direction_mean.copy()
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
            else None
        ),
        directional_posterior_delta=(
            diag_gated_posterior.directional_delta.copy()
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
            else None
        ),
        correspondence_mode=(
            config.correspondence_mode
            if nested_factor is not None
            else "adaptive_symmetric"
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "symmetric"
            else "adaptive_diag_gated_directional"
            if config.transfer_mode == "adaptive"
            and config.correspondence_structure == "diag_gated_directional"
            else config.transfer_mode
        ),
        consensus_initialization_objectives=consensus_initialization_objectives,
        selected_consensus_initialization=selected_consensus_initialization,
        correspondence_parameter_count=(
            nested_factor.parameter_count() if nested_factor is not None else 0
        ),
        initialization_checksums=initialization_checksums,
    )


def fit_staged_variational_aec_st_hhmm(
    data: list[list[list[np.ndarray]]],
    availability: np.ndarray,
    config: "AECSTHHMMConfig",
) -> "AECSTHHMMResult":
    """Relaxed warm start followed by symmetric-coupling VI refinement.

    Stage one estimates the source parent--child HMM hierarchy with a flexible
    correspondence matrix. Stage two freezes all HMM evidence and optimizes
    the identifiable source-reliability channel with multi-start structured
    VI.  The relaxed correspondence is used only as an optimization device;
    the returned posterior belongs to the symmetric target model.
    """

    from .source_adherence_consensus import fit_symmetric_adherence_consensus

    warm_config = replace(
        config,
        correspondence_structure="full",
        consensus_inference_mode="joint",
        consensus_initialization_restarts=1,
    )
    result = fit_variational_aec_st_hhmm(data, availability, warm_config)
    refined = fit_symmetric_adherence_consensus(
        result.local_evidence,
        availability,
        result.global_responsibilities,
        result.source_responsibilities,
        cluster_concentration=config.cluster_concentration,
        adherence_strength=config.correspondence_prior_strength,
        adherence_mean=config.correspondence_prior_diagonal,
        initialization_restarts=config.consensus_initialization_restarts,
        random_state=config.random_state + 1009,
        max_iter=max(config.consensus_initialization_iterations, 20),
        tolerance=config.tolerance * 0.1,
    )

    q_global = refined.global_responsibilities
    q_source = refined.source_responsibilities
    joint = refined.joint_responsibilities
    correspondence = refined.correspondence_matrix
    cluster_alpha = (
        np.full(
            config.n_clusters,
            config.cluster_concentration / config.n_clusters,
        )
        + q_global.sum(axis=0)
    )
    source_alpha = np.vstack(
        [
            np.full(config.n_clusters, config.source_concentration)
            + q_source[source, availability[source]].sum(axis=0)
            for source in range(availability.shape[0])
        ]
    )
    consensus_probability = np.trace(joint, axis1=2, axis2=3)
    consensus_probability = np.where(
        availability, consensus_probability, np.nan
    )
    diagonal_mass = expected_cell_diagonal(
        q_global, correspondence, availability
    )
    correspondence_entry_variance = _symmetric_correspondence_variance(
        refined.adherence_beta, config.n_clusters
    )
    diagonal_variance = np.diagonal(
        correspondence_entry_variance, axis1=1, axis2=2
    )
    diagonal_mass_variance = np.einsum(
        "ig,sg->si", q_global * q_global, diagonal_variance
    )
    diagonal_mass_variance = np.where(
        availability, diagonal_mass_variance, np.nan
    )
    transfer_scores = np.where(
        availability, consensus_probability - diagonal_mass, np.nan
    )
    emission_evidence = np.full(availability.shape, np.nan)
    evidence_variance = np.full(availability.shape, np.nan)
    for source, subject in zip(*np.where(availability)):
        values = result.local_evidence[source, subject]
        probabilities = q_source[source, subject]
        mean = float(probabilities @ values)
        emission_evidence[source, subject] = mean
        evidence_variance[source, subject] = float(
            probabilities @ ((values - mean) ** 2)
        )

    result.global_responsibilities = q_global
    result.source_responsibilities = q_source
    result.joint_responsibilities = joint
    result.cluster_posterior_alpha = cluster_alpha
    result.source_posterior_alpha = source_alpha
    result.cluster_prior = cluster_alpha / cluster_alpha.sum()
    result.source_priors = source_alpha / source_alpha.sum(axis=1, keepdims=True)
    result.consensus_probability = consensus_probability
    result.correspondence_matrix = correspondence
    result.correspondence_posterior_alpha = _symmetric_as_row_dirichlet(
        refined.adherence_beta, config.n_clusters
    )
    beta_prior = _symmetric_adherence_prior(
        availability.shape[0],
        config.correspondence_prior_strength,
        config.correspondence_prior_diagonal,
    )
    result.correspondence_prior_alpha = _symmetric_as_row_dirichlet(
        beta_prior, config.n_clusters
    )
    result.correspondence_entry_variance = correspondence_entry_variance
    result.correspondence_mode = "adaptive_symmetric_staged"
    result.transfer_weights = diagonal_mass
    result.transfer_weight_variance = diagonal_mass_variance
    result.transfer_scores = transfer_scores
    result.emission_evidence = emission_evidence
    result.evidence_variance = evidence_variance
    result.adjusted_evidence = np.where(
        availability,
        transfer_scores / np.sqrt(evidence_variance + 1e-6),
        np.nan,
    )
    result.converged = result.converged and refined.converged
    result.config = config
    result.consensus_initialization_objectives = [refined.objective]
    result.selected_consensus_initialization = refined.selected_restart
    result.staged_consensus_iterations = refined.iterations
    result.staged_consensus_objective = refined.objective
    return result
