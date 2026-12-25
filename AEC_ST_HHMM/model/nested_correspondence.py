"""Nested correspondence factors for controlled APC-HMM ablations.

The four factors in this module share one small interface so the surrounding
parent--child HMM and structured allocation code does not branch by model.
Only ``p(Z_is | G_i)`` differs:

``M0`` identity, ``M1`` source adherence, ``M2`` source-by-cluster
adherence, and ``M3`` unrestricted row-Dirichlet correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from .variational_correspondence import correspondence_prior
from .variational_hmm import _digamma, _dirichlet_kl


NestedCorrespondenceMode = Literal["M0", "M1", "M2", "M3"]
_EPS = 1e-12


class CorrespondenceModel(Protocol):
    """Interface consumed by the common APC-HMM structured-VI path."""

    mode: NestedCorrespondenceMode
    n_sources: int
    n_clusters: int

    def update(self, joint: np.ndarray, availability: np.ndarray) -> None: ...

    def expected_log_C(self, availability: np.ndarray) -> np.ndarray: ...

    def expected_C(self) -> np.ndarray: ...

    def entry_variance(self) -> np.ndarray: ...

    def kl_to_prior(self) -> float: ...

    def parameter_count(self) -> int: ...

    def row_dirichlet_compatibility(self) -> tuple[np.ndarray, np.ndarray]: ...


def _validate_dimensions(n_sources: int, n_clusters: int) -> None:
    if n_sources < 1 or n_clusters < 2:
        raise ValueError("nested correspondence requires S >= 1 and K >= 2")


def _validate_joint(
    joint: np.ndarray,
    availability: np.ndarray,
    n_sources: int,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(availability, dtype=bool)
    responsibilities = np.asarray(joint, dtype=float)
    expected_shape = (
        n_sources,
        observed.shape[1],
        n_clusters,
        n_clusters,
    )
    if observed.ndim != 2 or observed.shape[0] != n_sources:
        raise ValueError("availability has incompatible dimensions")
    if responsibilities.shape != expected_shape:
        raise ValueError(
            "joint must have shape (source, subject, global cluster, source cluster)"
        )
    return responsibilities, observed


def _broadcast(matrix: np.ndarray, availability: np.ndarray) -> np.ndarray:
    observed = np.asarray(availability, dtype=bool)
    sources, clusters, _ = matrix.shape
    if observed.ndim != 2 or observed.shape[0] != sources:
        raise ValueError("availability has incompatible dimensions")
    output = np.zeros((*observed.shape, clusters, clusters), dtype=float)
    for source, subject in zip(*np.where(observed)):
        output[source, subject] = matrix[source]
    return output


def _beta_entry_variance(beta: np.ndarray, n_clusters: int) -> np.ndarray:
    total = beta[..., 0] + beta[..., 1]
    variance = beta[..., 0] * beta[..., 1] / (
        total * total * (total + 1.0)
    )
    if beta.ndim == 2:
        variance = np.repeat(variance[:, None], n_clusters, axis=1)
    output = np.empty((beta.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(beta.shape[0]):
        for global_cluster in range(n_clusters):
            output[source, global_cluster].fill(
                variance[source, global_cluster] / (n_clusters - 1) ** 2
            )
            output[source, global_cluster, global_cluster] = variance[
                source, global_cluster
            ]
    return output


def _beta_mean_matrix(beta: np.ndarray, n_clusters: int) -> np.ndarray:
    rho = beta[..., 0] / beta.sum(axis=-1)
    if beta.ndim == 2:
        rho = np.repeat(rho[:, None], n_clusters, axis=1)
    output = np.empty((beta.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(beta.shape[0]):
        for global_cluster in range(n_clusters):
            output[source, global_cluster].fill(
                (1.0 - rho[source, global_cluster]) / (n_clusters - 1)
            )
            output[source, global_cluster, global_cluster] = rho[
                source, global_cluster
            ]
    return output


def _beta_expected_log_matrix(beta: np.ndarray, n_clusters: int) -> np.ndarray:
    total = beta.sum(axis=-1)
    log_diagonal = _digamma(beta[..., 0]) - _digamma(total)
    log_off = (
        _digamma(beta[..., 1])
        - _digamma(total)
        - np.log(n_clusters - 1.0)
    )
    if beta.ndim == 2:
        log_diagonal = np.repeat(log_diagonal[:, None], n_clusters, axis=1)
        log_off = np.repeat(log_off[:, None], n_clusters, axis=1)
    output = np.empty((beta.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(beta.shape[0]):
        for global_cluster in range(n_clusters):
            output[source, global_cluster].fill(log_off[source, global_cluster])
            output[source, global_cluster, global_cluster] = log_diagonal[
                source, global_cluster
            ]
    return output


def _beta_row_compatibility(beta: np.ndarray, n_clusters: int) -> np.ndarray:
    if beta.ndim == 2:
        beta = np.repeat(beta[:, None, :], n_clusters, axis=1)
    output = np.empty((beta.shape[0], n_clusters, n_clusters), dtype=float)
    for source in range(beta.shape[0]):
        for global_cluster in range(n_clusters):
            output[source, global_cluster].fill(
                beta[source, global_cluster, 1] / (n_clusters - 1)
            )
            output[source, global_cluster, global_cluster] = beta[
                source, global_cluster, 0
            ]
    return output


@dataclass
class IdentityCorrespondence:
    """M0: fixed complete consensus, C_s = I_K."""

    n_sources: int
    n_clusters: int
    mode: NestedCorrespondenceMode = field(default="M0", init=False)

    def __post_init__(self) -> None:
        _validate_dimensions(self.n_sources, self.n_clusters)

    def update(self, joint: np.ndarray, availability: np.ndarray) -> None:
        _validate_joint(joint, availability, self.n_sources, self.n_clusters)

    def expected_log_C(self, availability: np.ndarray) -> np.ndarray:
        matrix = np.full(
            (self.n_sources, self.n_clusters, self.n_clusters),
            -np.inf,
            dtype=float,
        )
        for source in range(self.n_sources):
            np.fill_diagonal(matrix[source], 0.0)
        return _broadcast(matrix, availability)

    def expected_C(self) -> np.ndarray:
        return np.repeat(
            np.eye(self.n_clusters, dtype=float)[None, :, :],
            self.n_sources,
            axis=0,
        )

    def entry_variance(self) -> np.ndarray:
        return np.zeros_like(self.expected_C())

    def kl_to_prior(self) -> float:
        return 0.0

    def parameter_count(self) -> int:
        return 0

    def row_dirichlet_compatibility(self) -> tuple[np.ndarray, np.ndarray]:
        matrix = np.maximum(self.expected_C(), _EPS)
        return matrix.copy(), matrix.copy()


@dataclass
class SourceAdherence:
    """M1: one Beta adherence parameter per source."""

    n_sources: int
    n_clusters: int
    prior_diagonal: float = 0.75
    prior_strength: float = 4.0
    mode: NestedCorrespondenceMode = field(default="M1", init=False)
    prior_beta: np.ndarray = field(init=False)
    posterior_beta: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        _validate_dimensions(self.n_sources, self.n_clusters)
        if self.prior_strength <= 0.0 or not 0.0 < self.prior_diagonal < 1.0:
            raise ValueError("invalid adherence prior")
        self.prior_beta = np.empty((self.n_sources, 2), dtype=float)
        self.prior_beta[:, 0] = self.prior_strength * self.prior_diagonal
        self.prior_beta[:, 1] = self.prior_strength * (1.0 - self.prior_diagonal)
        self.posterior_beta = self.prior_beta.copy()

    def update(self, joint: np.ndarray, availability: np.ndarray) -> None:
        joint, observed = _validate_joint(
            joint, availability, self.n_sources, self.n_clusters
        )
        counts = np.where(observed[:, :, None, None], joint, 0.0).sum(axis=1)
        diagonal = np.trace(counts, axis1=1, axis2=2)
        total = counts.sum(axis=(1, 2))
        self.posterior_beta = self.prior_beta.copy()
        self.posterior_beta[:, 0] += diagonal
        self.posterior_beta[:, 1] += total - diagonal

    def expected_log_C(self, availability: np.ndarray) -> np.ndarray:
        return _broadcast(
            _beta_expected_log_matrix(self.posterior_beta, self.n_clusters),
            availability,
        )

    def expected_C(self) -> np.ndarray:
        return _beta_mean_matrix(self.posterior_beta, self.n_clusters)

    def entry_variance(self) -> np.ndarray:
        return _beta_entry_variance(self.posterior_beta, self.n_clusters)

    def kl_to_prior(self) -> float:
        return float(
            sum(
                _dirichlet_kl(self.posterior_beta[source], self.prior_beta[source])
                for source in range(self.n_sources)
            )
        )

    def parameter_count(self) -> int:
        return self.n_sources

    def row_dirichlet_compatibility(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            _beta_row_compatibility(self.posterior_beta, self.n_clusters),
            _beta_row_compatibility(self.prior_beta, self.n_clusters),
        )


@dataclass
class ClusterAdherence:
    """M2: one Beta adherence parameter per source and consensus row."""

    n_sources: int
    n_clusters: int
    prior_diagonal: float = 0.75
    prior_strength: float = 4.0
    mode: NestedCorrespondenceMode = field(default="M2", init=False)
    prior_beta: np.ndarray = field(init=False)
    posterior_beta: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        _validate_dimensions(self.n_sources, self.n_clusters)
        if self.prior_strength <= 0.0 or not 0.0 < self.prior_diagonal < 1.0:
            raise ValueError("invalid adherence prior")
        self.prior_beta = np.empty(
            (self.n_sources, self.n_clusters, 2), dtype=float
        )
        self.prior_beta[:, :, 0] = self.prior_strength * self.prior_diagonal
        self.prior_beta[:, :, 1] = self.prior_strength * (
            1.0 - self.prior_diagonal
        )
        self.posterior_beta = self.prior_beta.copy()

    def update(self, joint: np.ndarray, availability: np.ndarray) -> None:
        joint, observed = _validate_joint(
            joint, availability, self.n_sources, self.n_clusters
        )
        counts = np.where(observed[:, :, None, None], joint, 0.0).sum(axis=1)
        diagonal = np.diagonal(counts, axis1=1, axis2=2)
        row_total = counts.sum(axis=2)
        self.posterior_beta = self.prior_beta.copy()
        self.posterior_beta[:, :, 0] += diagonal
        self.posterior_beta[:, :, 1] += row_total - diagonal

    def expected_log_C(self, availability: np.ndarray) -> np.ndarray:
        return _broadcast(
            _beta_expected_log_matrix(self.posterior_beta, self.n_clusters),
            availability,
        )

    def expected_C(self) -> np.ndarray:
        return _beta_mean_matrix(self.posterior_beta, self.n_clusters)

    def entry_variance(self) -> np.ndarray:
        return _beta_entry_variance(self.posterior_beta, self.n_clusters)

    def kl_to_prior(self) -> float:
        return float(
            sum(
                _dirichlet_kl(
                    self.posterior_beta[source, global_cluster],
                    self.prior_beta[source, global_cluster],
                )
                for source in range(self.n_sources)
                for global_cluster in range(self.n_clusters)
            )
        )

    def parameter_count(self) -> int:
        return self.n_sources * self.n_clusters

    def row_dirichlet_compatibility(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            _beta_row_compatibility(self.posterior_beta, self.n_clusters),
            _beta_row_compatibility(self.prior_beta, self.n_clusters),
        )


@dataclass
class FullCorrespondence:
    """M3: the released APC-HMM unrestricted row-Dirichlet factor."""

    n_sources: int
    n_clusters: int
    prior_diagonal: float = 0.75
    prior_strength: float = 4.0
    mode: NestedCorrespondenceMode = field(default="M3", init=False)
    prior_alpha: np.ndarray = field(init=False)
    posterior_alpha: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        _validate_dimensions(self.n_sources, self.n_clusters)
        self.prior_alpha = correspondence_prior(
            self.n_sources,
            self.n_clusters,
            self.prior_strength,
            self.prior_diagonal,
        )
        self.posterior_alpha = self.prior_alpha.copy()

    def update(self, joint: np.ndarray, availability: np.ndarray) -> None:
        joint, observed = _validate_joint(
            joint, availability, self.n_sources, self.n_clusters
        )
        counts = np.where(observed[:, :, None, None], joint, 0.0).sum(axis=1)
        self.posterior_alpha = self.prior_alpha + counts

    def expected_log_C(self, availability: np.ndarray) -> np.ndarray:
        matrix = _digamma(self.posterior_alpha) - _digamma(
            self.posterior_alpha.sum(axis=2)
        )[:, :, None]
        return _broadcast(matrix, availability)

    def expected_C(self) -> np.ndarray:
        return self.posterior_alpha / self.posterior_alpha.sum(
            axis=2, keepdims=True
        )

    def entry_variance(self) -> np.ndarray:
        total = self.posterior_alpha.sum(axis=2, keepdims=True)
        return self.posterior_alpha * (total - self.posterior_alpha) / (
            total * total * (total + 1.0)
        )

    def kl_to_prior(self) -> float:
        return float(
            sum(
                _dirichlet_kl(
                    self.posterior_alpha[source, global_cluster],
                    self.prior_alpha[source, global_cluster],
                )
                for source in range(self.n_sources)
                for global_cluster in range(self.n_clusters)
            )
        )

    def parameter_count(self) -> int:
        return self.n_sources * self.n_clusters * (self.n_clusters - 1)

    def row_dirichlet_compatibility(self) -> tuple[np.ndarray, np.ndarray]:
        return self.posterior_alpha.copy(), self.prior_alpha.copy()


def build_nested_correspondence(
    mode: NestedCorrespondenceMode,
    n_sources: int,
    n_clusters: int,
    *,
    prior_diagonal: float = 0.75,
    prior_strength: float = 4.0,
) -> CorrespondenceModel:
    """Construct one member of the pre-specified nested family."""

    common = {
        "n_sources": n_sources,
        "n_clusters": n_clusters,
    }
    if mode == "M0":
        return IdentityCorrespondence(**common)
    if mode == "M1":
        return SourceAdherence(
            **common,
            prior_diagonal=prior_diagonal,
            prior_strength=prior_strength,
        )
    if mode == "M2":
        return ClusterAdherence(
            **common,
            prior_diagonal=prior_diagonal,
            prior_strength=prior_strength,
        )
    if mode == "M3":
        return FullCorrespondence(
            **common,
            prior_diagonal=prior_diagonal,
            prior_strength=prior_strength,
        )
    raise ValueError("correspondence mode must be one of M0, M1, M2, M3")
