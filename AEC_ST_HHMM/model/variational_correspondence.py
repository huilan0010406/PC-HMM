"""Conjugate variational updates for source-to-consensus correspondence.

The core coupling is a source-specific row-stochastic matrix

    C[s, g, k] = P(Z_is = k | G_i = g),

with an identity-centred Dirichlet prior for every source and global-cluster
row.  This replaces the weakly identified cell-specific logistic-normal
transfer weight used by earlier versions of AEC-ST-HHMM.
"""

from __future__ import annotations

import numpy as np

from .variational_hmm import _digamma


_EPS = 1e-12


def correspondence_prior(
    n_sources: int,
    n_clusters: int,
    strength: float,
    diagonal_probability: float,
) -> np.ndarray:
    """Return an identity-centred Dirichlet prior with fixed row mass.

    ``diagonal_probability`` is the prior mean of ``C[s, g, g]``.  The
    remaining mass is spread uniformly across the off-diagonal entries.
    Label alignment is therefore anchored without forbidding asymmetric,
    source- and cluster-specific deviations.
    """

    if n_sources < 1 or n_clusters < 1:
        raise ValueError("n_sources and n_clusters must be positive")
    if strength <= 0.0:
        raise ValueError("correspondence prior strength must be positive")
    if n_clusters == 1:
        return np.full((n_sources, 1, 1), float(strength))
    if not 0.0 < diagonal_probability < 1.0:
        raise ValueError("diagonal_probability must lie inside (0, 1)")
    off_diagonal = (1.0 - diagonal_probability) / (n_clusters - 1)
    probabilities = np.full(
        (n_sources, n_clusters, n_clusters), off_diagonal, dtype=float
    )
    for source in range(n_sources):
        np.fill_diagonal(probabilities[source], diagonal_probability)
    return strength * probabilities


def initial_joint_responsibilities(
    q_global: np.ndarray,
    q_source: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    """Construct a valid soft joint allocation from aligned marginals."""

    n_sources, n_subjects, n_clusters = q_source.shape
    if q_global.shape != (n_subjects, n_clusters):
        raise ValueError("q_global and q_source dimensions are inconsistent")
    joint = np.zeros((n_sources, n_subjects, n_clusters, n_clusters))
    for source, subject in zip(*np.where(availability)):
        cell = q_global[subject, :, None] * q_source[source, subject, None, :]
        total = float(cell.sum())
        if total <= _EPS:
            cell.fill(1.0 / (n_clusters * n_clusters))
        else:
            cell /= total
        joint[source, subject] = cell
    return joint


def update_correspondence_dirichlet(
    prior_alpha: np.ndarray,
    joint: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    """Coordinate update for ``q(C_s)`` from joint allocation soft counts."""

    if joint.shape[0] != prior_alpha.shape[0] or joint.shape[2:] != prior_alpha.shape[1:]:
        raise ValueError("prior and joint correspondence dimensions are inconsistent")
    observed_joint = np.where(availability[:, :, None, None], joint, 0.0)
    return np.asarray(prior_alpha, dtype=float) + observed_joint.sum(axis=1)


def update_hierarchical_correspondence_dirichlet(
    base_prior_alpha: np.ndarray,
    joint: np.ndarray,
    availability: np.ndarray,
    shared_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shrink each source C toward leave-one-source-out pooled correspondence.

    The source's own counts are excluded from the shared row mean, preventing
    a poorly estimated source from reinforcing its own correspondence error.
    Strength zero exactly recovers the ordinary Dirichlet update.
    """

    if shared_strength < 0.0:
        raise ValueError("shared_strength must be nonnegative")
    base = np.asarray(base_prior_alpha, dtype=float)
    observed_joint = np.where(availability[:, :, None, None], joint, 0.0)
    counts = observed_joint.sum(axis=1)
    if counts.shape != base.shape:
        raise ValueError("prior and joint correspondence dimensions are inconsistent")
    if shared_strength == 0.0 or base.shape[0] == 1:
        return base + counts, base.copy()
    total_counts = counts.sum(axis=0)
    base_template = base.mean(axis=0)
    effective = base.copy()
    for source in range(base.shape[0]):
        pooled = base_template + total_counts - counts[source]
        pooled_mean = pooled / np.maximum(
            pooled.sum(axis=1, keepdims=True), _EPS
        )
        effective[source] += shared_strength * pooled_mean
    return effective + counts, effective


def correspondence_mean(alpha: np.ndarray) -> np.ndarray:
    """Posterior mean of every correspondence row."""

    alpha = np.asarray(alpha, dtype=float)
    return alpha / np.maximum(alpha.sum(axis=2, keepdims=True), _EPS)


def correspondence_variance(alpha: np.ndarray) -> np.ndarray:
    """Marginal posterior variance of every correspondence entry."""

    alpha = np.asarray(alpha, dtype=float)
    total = alpha.sum(axis=2, keepdims=True)
    return alpha * (total - alpha) / np.maximum(total * total * (total + 1.0), _EPS)


def expected_log_correspondence(
    posterior_alpha: np.ndarray,
    availability: np.ndarray,
    *,
    mode: str = "adaptive",
    independent_alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``E log p(Z_is=k | G_i=g, C_s)`` for all observed cells.

    Modes retain the old experiment boundary names while changing their
    interpretation:

    - ``adaptive``: learn a full source-specific correspondence matrix;
    - ``full``: fix ``C_s`` to the identity (complete label consensus);
    - ``none``: make every row identical to a source-specific marginal,
      rendering ``G`` unidentified from that source.
    """

    n_sources, n_clusters, second_clusters = posterior_alpha.shape
    if n_clusters != second_clusters:
        raise ValueError("correspondence matrices must be square in this implementation")
    n_subjects = availability.shape[1]
    output = np.zeros((n_sources, n_subjects, n_clusters, n_clusters))
    if mode == "adaptive":
        expected = _digamma(posterior_alpha) - _digamma(
            posterior_alpha.sum(axis=2)
        )[:, :, None]
        for source, subject in zip(*np.where(availability)):
            output[source, subject] = expected[source]
        return output
    if mode == "full":
        output.fill(-np.inf)
        for source, subject in zip(*np.where(availability)):
            np.fill_diagonal(output[source, subject], 0.0)
        return output
    if mode == "none":
        if independent_alpha is None:
            raise ValueError("independent mode requires source marginal alpha")
        expected_pi = _digamma(independent_alpha) - _digamma(
            independent_alpha.sum(axis=1)
        )[:, None]
        for source, subject in zip(*np.where(availability)):
            output[source, subject] = np.repeat(
                expected_pi[source][None, :], n_clusters, axis=0
            )
        return output
    raise ValueError("mode must be 'adaptive', 'full', or 'none'")


def leave_one_out_expected_log_correspondence(
    prior_alpha: np.ndarray,
    joint: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    """Collapsed-VI expected log C excluding the current subject-cell count.

    For the allocation update of cell ``(s,i)``, the Dirichlet parameter is
    ``prior + sum_{j != i} r[s,j]``. This prevents a subject from first
    determining a correspondence row and then using that same contribution as
    evidence for its own global label. Missing cells contribute no count.
    """

    prior_alpha = np.asarray(prior_alpha, dtype=float)
    if joint.shape[0] != prior_alpha.shape[0] or joint.shape[2:] != prior_alpha.shape[1:]:
        raise ValueError("prior and joint correspondence dimensions are inconsistent")
    observed_joint = np.where(availability[:, :, None, None], joint, 0.0)
    total_counts = observed_joint.sum(axis=1)
    output = np.zeros_like(joint)
    for source, subject in zip(*np.where(availability)):
        alpha_minus_cell = (
            prior_alpha[source]
            + total_counts[source]
            - observed_joint[source, subject]
        )
        alpha_minus_cell = np.maximum(alpha_minus_cell, _EPS)
        output[source, subject] = _digamma(alpha_minus_cell) - _digamma(
            alpha_minus_cell.sum(axis=1)
        )[:, None]
    return output


def fixed_or_posterior_mean(
    posterior_alpha: np.ndarray,
    mode: str,
    independent_alpha: np.ndarray,
) -> np.ndarray:
    """Return the effective correspondence matrix under an experiment mode."""

    n_sources, n_clusters, _ = posterior_alpha.shape
    if mode == "adaptive":
        return correspondence_mean(posterior_alpha)
    if mode == "full":
        return np.repeat(np.eye(n_clusters)[None, :, :], n_sources, axis=0)
    if mode == "none":
        pi = independent_alpha / independent_alpha.sum(axis=1, keepdims=True)
        return np.repeat(pi[:, None, :], n_clusters, axis=1)
    raise ValueError("mode must be 'adaptive', 'full', or 'none'")


def expected_cell_diagonal(
    q_global: np.ndarray,
    correspondence: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    """Legacy-compatible cell summary of structural diagonal mass.

    This is *not* an individual transfer parameter.  It is the posterior mean
    diagonal probability of the source correspondence matrix, averaged over
    the subject's global-cluster posterior.
    """

    diagonal = np.diagonal(correspondence, axis1=1, axis2=2)
    values = np.einsum("ig,sg->si", q_global, diagonal)
    return np.where(availability, values, np.nan)
