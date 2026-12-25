"""Diagonal-gated directional source-correspondence variational factor.

The factor represents a source correspondence row by

C[s, g, g] = rho[s] and C[s, g, k] = (1 - rho[s]) D[s, g, k] for k != g.

It separates source reliability (the diagonal gate) from the direction of a
source-specific deviation.  The array conventions follow the main
AEC-ST-HHMM implementation: joint allocation responsibilities have shape
(source, subject, global_cluster, source_cluster).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .variational_hmm import _digamma, _dirichlet_kl


_EPS = 1e-12


@dataclass
class DiagGatedDirectionalPosterior:
    """Conjugate variational factor for diagonal-gated correspondence.

    rho_s has a Beta posterior, and every off-diagonal directional row
    D[s, g, -g] has a Dirichlet posterior.  For two clusters the
    off-diagonal direction is deterministic, so no redundant Dirichlet
    parameter is introduced.
    """

    n_sources: int
    n_clusters: int
    reliability_prior_mean: float = 0.8
    reliability_prior_strength: float = 10.0
    offdiagonal_prior_concentration: float = 0.3
    reliability_prior_a: np.ndarray = field(init=False)
    reliability_prior_b: np.ndarray = field(init=False)
    directional_prior_delta: np.ndarray = field(init=False)
    reliability_a: np.ndarray = field(init=False)
    reliability_b: np.ndarray = field(init=False)
    directional_delta: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.n_sources < 1 or self.n_clusters < 2:
            raise ValueError("n_sources must be positive and n_clusters must be at least 2")
        if not 0.0 < self.reliability_prior_mean < 1.0:
            raise ValueError("reliability_prior_mean must lie strictly inside (0, 1)")
        if self.reliability_prior_strength <= 0.0:
            raise ValueError("reliability_prior_strength must be positive")
        if self.offdiagonal_prior_concentration <= 0.0:
            raise ValueError("offdiagonal_prior_concentration must be positive")

        self.reliability_prior_a = np.full(
            self.n_sources,
            self.reliability_prior_strength * self.reliability_prior_mean,
            dtype=float,
        )
        self.reliability_prior_b = np.full(
            self.n_sources,
            self.reliability_prior_strength * (1.0 - self.reliability_prior_mean),
            dtype=float,
        )
        self.directional_prior_delta = np.zeros(
            (self.n_sources, self.n_clusters, self.n_clusters), dtype=float
        )
        if self.n_clusters > 2:
            for global_cluster in range(self.n_clusters):
                off_diagonal = np.arange(self.n_clusters) != global_cluster
                self.directional_prior_delta[:, global_cluster, off_diagonal] = (
                    self.offdiagonal_prior_concentration
                )
        self.reset_to_prior()

    def reset_to_prior(self) -> None:
        """Reset posterior parameters to their prior values."""

        self.reliability_a = self.reliability_prior_a.copy()
        self.reliability_b = self.reliability_prior_b.copy()
        self.directional_delta = self.directional_prior_delta.copy()

    @property
    def reliability_mean(self) -> np.ndarray:
        return self.reliability_a / (self.reliability_a + self.reliability_b)

    @property
    def direction_mean(self) -> np.ndarray:
        """Posterior means of D, with zero diagonal by construction."""

        direction = np.zeros_like(self.directional_delta)
        for global_cluster in range(self.n_clusters):
            off_diagonal = np.arange(self.n_clusters) != global_cluster
            if self.n_clusters == 2:
                direction[:, global_cluster, off_diagonal] = 1.0
            else:
                values = self.directional_delta[:, global_cluster, off_diagonal]
                direction[:, global_cluster, off_diagonal] = values / values.sum(
                    axis=1, keepdims=True
                )
        return direction

    def _expected_log_direction(self) -> np.ndarray:
        output = np.full(
            (self.n_sources, self.n_clusters, self.n_clusters), -np.inf, dtype=float
        )
        for global_cluster in range(self.n_clusters):
            off_diagonal = np.arange(self.n_clusters) != global_cluster
            if self.n_clusters == 2:
                output[:, global_cluster, off_diagonal] = 0.0
            else:
                values = self.directional_delta[:, global_cluster, off_diagonal]
                output[:, global_cluster, off_diagonal] = _digamma(values) - _digamma(
                    values.sum(axis=1, keepdims=True)
                )
        return output

    def expected_log_matrix(self) -> np.ndarray:
        """Return E_q[log C[s,g,k]] with shape (S,K,K)."""

        total = self.reliability_a + self.reliability_b
        log_rho = _digamma(self.reliability_a) - _digamma(total)
        log_one_minus_rho = _digamma(self.reliability_b) - _digamma(total)
        output = self._expected_log_direction()
        output += log_one_minus_rho[:, None, None]
        for source in range(self.n_sources):
            np.fill_diagonal(output[source], log_rho[source])
        return output

    def expected_log_correspondence(self, availability: np.ndarray) -> np.ndarray:
        """Broadcast expected log C to observed subject-source cells."""

        availability = np.asarray(availability, dtype=bool)
        if availability.shape[0] != self.n_sources:
            raise ValueError("availability has an incompatible source dimension")
        output = np.zeros(
            (*availability.shape, self.n_clusters, self.n_clusters), dtype=float
        )
        matrix = self.expected_log_matrix()
        for source, subject in zip(*np.where(availability)):
            output[source, subject] = matrix[source]
        return output

    def update_from_joint_responsibilities(
        self, joint: np.ndarray, availability: np.ndarray
    ) -> None:
        """Perform the closed-form coordinate update from joint allocations."""

        joint = np.asarray(joint, dtype=float)
        availability = np.asarray(availability, dtype=bool)
        expected_shape = (
            self.n_sources,
            availability.shape[1],
            self.n_clusters,
            self.n_clusters,
        )
        if joint.shape != expected_shape or availability.shape[0] != self.n_sources:
            raise ValueError(
                "joint must have shape (source, subject, global_cluster, source_cluster)"
            )

        counts = np.where(availability[:, :, None, None], joint, 0.0).sum(axis=1)
        diagonal_counts = np.einsum("sgg->s", counts)
        total_counts = counts.sum(axis=(1, 2))
        self.reliability_a = self.reliability_prior_a + diagonal_counts
        self.reliability_b = self.reliability_prior_b + total_counts - diagonal_counts

        self.directional_delta = self.directional_prior_delta.copy()
        if self.n_clusters > 2:
            for global_cluster in range(self.n_clusters):
                off_diagonal = np.arange(self.n_clusters) != global_cluster
                self.directional_delta[:, global_cluster, off_diagonal] += counts[
                    :, global_cluster, off_diagonal
                ]

    def mean_matrix(self) -> np.ndarray:
        """Return posterior mean correspondence matrices E[C_s]."""

        rho = self.reliability_mean
        direction = self.direction_mean
        output = (1.0 - rho[:, None, None]) * direction
        for source in range(self.n_sources):
            np.fill_diagonal(output[source], rho[source])
        return output

    def prior_mean_matrix(self) -> np.ndarray:
        """Return the correspondence matrix induced by the prior."""

        saved = (
            self.reliability_a,
            self.reliability_b,
            self.directional_delta,
        )
        try:
            self.reliability_a = self.reliability_prior_a
            self.reliability_b = self.reliability_prior_b
            self.directional_delta = self.directional_prior_delta
            return self.mean_matrix()
        finally:
            (
                self.reliability_a,
                self.reliability_b,
                self.directional_delta,
            ) = saved

    def entry_variance(self) -> np.ndarray:
        """Return marginal posterior variances of entries in C."""

        total = self.reliability_a + self.reliability_b
        one_minus_mean = self.reliability_b / total
        rho_variance = self.reliability_a * self.reliability_b / (
            total**2 * (total + 1.0)
        )
        one_minus_second_moment = self.reliability_b * (self.reliability_b + 1.0) / (
            total * (total + 1.0)
        )
        direction = self.direction_mean
        output = np.zeros_like(direction)
        for source in range(self.n_sources):
            np.fill_diagonal(output[source], rho_variance[source])
        for global_cluster in range(self.n_clusters):
            off_diagonal = np.arange(self.n_clusters) != global_cluster
            if self.n_clusters == 2:
                output[:, global_cluster, off_diagonal] = rho_variance[:, None]
                continue
            values = self.directional_delta[:, global_cluster, off_diagonal]
            value_total = values.sum(axis=1, keepdims=True)
            direction_second_moment = values * (values + 1.0) / (
                value_total * (value_total + 1.0)
            )
            entry_mean = one_minus_mean[:, None] * direction[
                :, global_cluster, off_diagonal
            ]
            output[:, global_cluster, off_diagonal] = np.maximum(
                0.0,
                one_minus_second_moment[:, None] * direction_second_moment
                - entry_mean**2,
            )
        return output

    def as_row_dirichlet_compatibility(self, strength: float = 1.0) -> np.ndarray:
        """Return positive pseudo-Dirichlet rows with the same mean C."""

        return np.maximum(strength * self.mean_matrix(), _EPS)

    def prior_as_row_dirichlet_compatibility(
        self, strength: float = 1.0
    ) -> np.ndarray:
        return np.maximum(strength * self.prior_mean_matrix(), _EPS)

    def kl_to_prior(self) -> float:
        """KL(q(rho,D) || p(rho,D))."""

        kl = 0.0
        for source in range(self.n_sources):
            kl += _dirichlet_kl(
                np.array([self.reliability_a[source], self.reliability_b[source]]),
                np.array(
                    [
                        self.reliability_prior_a[source],
                        self.reliability_prior_b[source],
                    ]
                ),
            )
        if self.n_clusters > 2:
            for source in range(self.n_sources):
                for global_cluster in range(self.n_clusters):
                    off_diagonal = np.arange(self.n_clusters) != global_cluster
                    kl += _dirichlet_kl(
                        self.directional_delta[source, global_cluster, off_diagonal],
                        self.directional_prior_delta[
                            source, global_cluster, off_diagonal
                        ],
                    )
        return float(kl)
